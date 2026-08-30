use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    mem::{size_of, transmute_copy},
    num::NonZeroUsize,
    ptr::null_mut,
    sync::OnceLock,
};

use crate::{check_table::HASH_TABLE_LEN, search::SearchInput};

const CUDA_SUCCESS: CudaResult = 0;
const NO_KEY: u64 = 0;
const THREADS_PER_BLOCK: u32 = 256;
const CANDIDATES_PER_LAUNCH: u64 = 1 << 23;
const PTX_BYTES: &[u8] = concat!(include_str!("../assets/search.ptx"), "\0").as_bytes();
const PTX: &CStr = match CStr::from_bytes_with_nul(PTX_BYTES) {
    Ok(ptx) => ptx,
    Err(_) => panic!("embedded CUDA PTX contains a NUL byte"),
};

type CudaResult = c_int;
type CudaDevice = c_int;
type CudaDevicePtr = u64;
type CudaContextRaw = *mut c_void;
type CudaModuleRaw = *mut c_void;
type CudaFunction = *mut c_void;
type CudaStream = *mut c_void;

type CuInit = unsafe extern "system" fn(c_uint) -> CudaResult;
type CuDeviceGet = unsafe extern "system" fn(*mut CudaDevice, c_int) -> CudaResult;
type CuDevicePrimaryCtxRetain =
    unsafe extern "system" fn(*mut CudaContextRaw, CudaDevice) -> CudaResult;
type CuDevicePrimaryCtxRelease = unsafe extern "system" fn(CudaDevice) -> CudaResult;
type CuCtxSetCurrent = unsafe extern "system" fn(CudaContextRaw) -> CudaResult;
type CuModuleLoadData = unsafe extern "system" fn(*mut CudaModuleRaw, *const c_void) -> CudaResult;
type CuModuleGetFunction =
    unsafe extern "system" fn(*mut CudaFunction, CudaModuleRaw, *const c_char) -> CudaResult;
type CuModuleUnload = unsafe extern "system" fn(CudaModuleRaw) -> CudaResult;
type CuMemAlloc = unsafe extern "system" fn(*mut CudaDevicePtr, usize) -> CudaResult;
type CuMemFree = unsafe extern "system" fn(CudaDevicePtr) -> CudaResult;
type CuMemcpyHtoD = unsafe extern "system" fn(CudaDevicePtr, *const c_void, usize) -> CudaResult;
type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CudaDevicePtr, usize) -> CudaResult;
type CuLaunchKernel = unsafe extern "system" fn(
    CudaFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CudaStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CudaResult;

#[derive(Clone, Copy)]
pub(crate) struct CudaUnavailable;

struct CudaApi {
    init: CuInit,
    device_get: CuDeviceGet,
    primary_context_retain: CuDevicePrimaryCtxRetain,
    primary_context_release: CuDevicePrimaryCtxRelease,
    context_set_current: CuCtxSetCurrent,
    module_load_data: CuModuleLoadData,
    module_get_function: CuModuleGetFunction,
    module_unload: CuModuleUnload,
    memory_allocate: CuMemAlloc,
    memory_free: CuMemFree,
    copy_host_to_device: CuMemcpyHtoD,
    copy_device_to_host: CuMemcpyDtoH,
    launch_kernel: CuLaunchKernel,
    _library: Library,
}

impl CudaApi {
    fn load() -> Result<&'static Self, CudaUnavailable> {
        static API: OnceLock<Result<CudaApi, CudaUnavailable>> = OnceLock::new();

        API.get_or_init(Self::open).as_ref().map_err(|error| *error)
    }

    fn open() -> Result<Self, CudaUnavailable> {
        let library = Library::open_driver()?;
        Ok(Self {
            init: library.symbol(c"cuInit")?,
            device_get: library.symbol(c"cuDeviceGet")?,
            primary_context_retain: library.symbol(c"cuDevicePrimaryCtxRetain")?,
            primary_context_release: library.symbol(c"cuDevicePrimaryCtxRelease")?,
            context_set_current: library.symbol(c"cuCtxSetCurrent")?,
            module_load_data: library.symbol(c"cuModuleLoadData")?,
            module_get_function: library.symbol(c"cuModuleGetFunction")?,
            module_unload: library.symbol(c"cuModuleUnload")?,
            memory_allocate: library.symbol(c"cuMemAlloc_v2")?,
            memory_free: library.symbol(c"cuMemFree_v2")?,
            copy_host_to_device: library.symbol(c"cuMemcpyHtoD_v2")?,
            copy_device_to_host: library.symbol(c"cuMemcpyDtoH_v2")?,
            launch_kernel: library.symbol(c"cuLaunchKernel")?,
            _library: library,
        })
    }

    fn check(&self, result: CudaResult) -> Result<(), CudaUnavailable> {
        if result == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaUnavailable)
        }
    }
}

pub(crate) fn search(
    input: &SearchInput,
    start: u64,
    hash_table: &[u64; HASH_TABLE_LEN],
) -> Result<u64, CudaUnavailable> {
    let api = CudaApi::load()?;
    let _context = Context::new(api)?;
    let module = Module::load(api)?;
    let function = module.function(c"search")?;
    let device_table = DeviceBuffer::new(api, size_of_val(hash_table))?;
    let device_block = DeviceBuffer::new(api, size_of::<[u8; 64]>())?;
    let device_result = DeviceBuffer::new(api, size_of::<u64>())?;
    device_block.copy_from(&input.block)?;

    let seats = input.seats.map_or(-1, i32::from);
    let key_offset = input.key_offset as i32;
    let kernel = Kernel {
        function,
        hash_table: &device_table,
        base_block: &device_block,
        result: &device_result,
        seats,
        key_offset,
    };
    device_table.copy_from(hash_table)?;
    device_result.copy_from(&NO_KEY)?;

    let mut batch_start = start;
    loop {
        kernel.launch(batch_start, CANDIDATES_PER_LAUNCH)?;
        let mut result = NO_KEY;
        device_result.copy_to(&mut result)?;
        if result != NO_KEY {
            return Ok(result);
        }
        batch_start = batch_start.wrapping_add(CANDIDATES_PER_LAUNCH);
    }
}

struct Kernel<'buffers, 'api> {
    function: CudaFunction,
    hash_table: &'buffers DeviceBuffer<'api>,
    base_block: &'buffers DeviceBuffer<'api>,
    result: &'buffers DeviceBuffer<'api>,
    seats: i32,
    key_offset: i32,
}

impl Kernel<'_, '_> {
    fn launch(&self, start: u64, count: u64) -> Result<(), CudaUnavailable> {
        let mut hash_table = self.hash_table.pointer;
        let mut base_block = self.base_block.pointer;
        let mut start = start;
        let mut count = count;
        let mut seats = self.seats;
        let mut key_offset = self.key_offset;
        let mut result = self.result.pointer;
        let mut parameters = [
            (&mut hash_table as *mut CudaDevicePtr).cast::<c_void>(),
            (&mut base_block as *mut CudaDevicePtr).cast::<c_void>(),
            (&mut start as *mut u64).cast::<c_void>(),
            (&mut count as *mut u64).cast::<c_void>(),
            (&mut seats as *mut i32).cast::<c_void>(),
            (&mut key_offset as *mut i32).cast::<c_void>(),
            (&mut result as *mut CudaDevicePtr).cast::<c_void>(),
        ];
        let blocks = count.div_ceil(u64::from(THREADS_PER_BLOCK)) as u32;

        // SAFETY: the function comes from the loaded module, all parameter storage remains
        // alive for the call, and each device pointer references a live allocation.
        self.result.api.check(unsafe {
            (self.result.api.launch_kernel)(
                self.function,
                blocks,
                1,
                1,
                THREADS_PER_BLOCK,
                1,
                1,
                0,
                null_mut(),
                parameters.as_mut_ptr(),
                null_mut(),
            )
        })
    }
}

struct Context<'api> {
    api: &'api CudaApi,
    device: CudaDevice,
    raw: CudaContextRaw,
}

impl<'api> Context<'api> {
    fn new(api: &'api CudaApi) -> Result<Self, CudaUnavailable> {
        // SAFETY: CUDA initialization has no caller-owned memory requirements.
        api.check(unsafe { (api.init)(0) })?;
        let mut device = 0;
        // SAFETY: `device` is writable storage and ordinal zero is intentional.
        api.check(unsafe { (api.device_get)(&mut device, 0) })?;
        let mut raw = null_mut();
        // SAFETY: `raw` is writable storage and `device` was returned by CUDA.
        api.check(unsafe { (api.primary_context_retain)(&mut raw, device) })?;
        let context = Self { api, device, raw };
        // SAFETY: `raw` is retained until `context` is dropped.
        api.check(unsafe { (api.context_set_current)(context.raw) })?;
        Ok(context)
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        // SAFETY: this balances the successful retain in `Context::new`.
        let _ = unsafe { (self.api.primary_context_release)(self.device) };
    }
}

struct Module<'api> {
    api: &'api CudaApi,
    raw: CudaModuleRaw,
}

impl<'api> Module<'api> {
    fn load(api: &'api CudaApi) -> Result<Self, CudaUnavailable> {
        let mut raw = null_mut();
        // SAFETY: the PTX buffer is NUL terminated and remains alive for the load call.
        api.check(unsafe { (api.module_load_data)(&mut raw, PTX.as_ptr().cast()) })?;
        Ok(Self { api, raw })
    }

    fn function(&self, name: &CStr) -> Result<CudaFunction, CudaUnavailable> {
        let mut function = null_mut();
        // SAFETY: the module is live and the function name is NUL terminated.
        self.api.check(unsafe {
            (self.api.module_get_function)(&mut function, self.raw, name.as_ptr())
        })?;
        Ok(function)
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        // SAFETY: this module was returned by a successful load call.
        let _ = unsafe { (self.api.module_unload)(self.raw) };
    }
}

struct DeviceBuffer<'api> {
    api: &'api CudaApi,
    pointer: CudaDevicePtr,
    bytes: usize,
}

impl<'api> DeviceBuffer<'api> {
    fn new(api: &'api CudaApi, bytes: usize) -> Result<Self, CudaUnavailable> {
        let mut pointer = 0;
        // SAFETY: `pointer` is writable storage and `bytes` is the requested size.
        api.check(unsafe { (api.memory_allocate)(&mut pointer, bytes) })?;
        Ok(Self {
            api,
            pointer,
            bytes,
        })
    }

    fn copy_from<T>(&self, source: &T) -> Result<(), CudaUnavailable> {
        let bytes = size_of_val(source);
        if bytes != self.bytes {
            return Err(CudaUnavailable);
        }
        // SAFETY: source covers exactly `bytes` bytes and the allocation has the same size.
        self.api.check(unsafe {
            (self.api.copy_host_to_device)(self.pointer, std::ptr::from_ref(source).cast(), bytes)
        })
    }

    fn copy_to<T>(&self, destination: &mut T) -> Result<(), CudaUnavailable> {
        let bytes = size_of_val(destination);
        if bytes != self.bytes {
            return Err(CudaUnavailable);
        }
        // SAFETY: destination covers exactly `bytes` bytes and the allocation has the same size.
        self.api.check(unsafe {
            (self.api.copy_device_to_host)(
                std::ptr::from_mut(destination).cast(),
                self.pointer,
                bytes,
            )
        })
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: this pointer was returned by a successful allocation call.
        let _ = unsafe { (self.api.memory_free)(self.pointer) };
    }
}

struct Library(NonZeroUsize);

impl Library {
    fn from_raw(handle: *mut c_void) -> Result<Self, CudaUnavailable> {
        NonZeroUsize::new(handle as usize)
            .map(Self)
            .ok_or(CudaUnavailable)
    }

    fn handle(&self) -> *mut c_void {
        self.0.get() as *mut c_void
    }

    fn symbol<T: Copy>(&self, name: &'static CStr) -> Result<T, CudaUnavailable> {
        let address = self.symbol_address(name);
        if address.is_null() {
            return Err(CudaUnavailable);
        }
        // SAFETY: every call site supplies the exact CUDA Driver API signature for `name`.
        Ok(unsafe { transmute_copy(&address) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(windows)]
impl Library {
    fn open_driver() -> Result<Self, CudaUnavailable> {
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        let name: Vec<u16> = "nvcuda.dll".encode_utf16().chain([0]).collect();
        // SAFETY: `name` is NUL terminated; the flag restricts the search to System32.
        let handle =
            unsafe { LoadLibraryExW(name.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        Self::from_raw(handle)
    }

    fn symbol_address(&self, name: &CStr) -> *mut c_void {
        // SAFETY: the library handle is live and `name` is NUL terminated.
        unsafe { GetProcAddress(self.handle(), name.as_ptr().cast()) }
    }

    fn close(&self) {
        // SAFETY: this balances the successful `LoadLibraryExW` call.
        let _ = unsafe { FreeLibrary(self.handle()) };
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> c_int;
}

#[cfg(target_os = "linux")]
impl Library {
    fn open_driver() -> Result<Self, CudaUnavailable> {
        // SAFETY: the library name is NUL terminated and the flags request immediate resolution.
        let handle = unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        Self::from_raw(handle)
    }

    fn symbol_address(&self, name: &CStr) -> *mut c_void {
        // SAFETY: the library handle is live and `name` is NUL terminated.
        unsafe { dlsym(self.handle(), name.as_ptr()) }
    }

    fn close(&self) {
        // SAFETY: this balances the successful `dlopen` call.
        let _ = unsafe { dlclose(self.handle()) };
    }
}

#[cfg(target_os = "linux")]
const RTLD_LOCAL: c_int = 0;
#[cfg(target_os = "linux")]
const RTLD_NOW: c_int = 2;

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(module: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(module: *mut c_void) -> c_int;
}
