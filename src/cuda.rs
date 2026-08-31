use std::sync::OnceLock;

use cudarc::{
    driver::{CudaContext, DriverError, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};

use crate::{check_table::HASH_TABLE_LEN, search::SearchInput};

const THREADS_PER_BLOCK: u32 = 256;
const CANDIDATES_PER_LAUNCH: u64 = 1 << 23;
const NO_KEY: u64 = 0;
const PTX: &str = include_str!("../assets/search.ptx");

#[derive(Clone, Copy)]
pub(crate) struct CudaUnavailable;

impl From<DriverError> for CudaUnavailable {
    fn from(_: DriverError) -> Self {
        Self
    }
}

pub(crate) fn search(
    input: &SearchInput,
    start: u64,
    hash_table: &[u64; HASH_TABLE_LEN],
) -> Result<u64, CudaUnavailable> {
    // `CudaContext::new` reports a driver error, but the dynamic loader itself would
    // panic when no driver is installed. Probe first so the caller can use the CPU path.
    static DRIVER_PRESENT: OnceLock<bool> = OnceLock::new();
    if !DRIVER_PRESENT.get_or_init(|| {
        // SAFETY: this only probes the driver library and does not create CUDA state.
        unsafe { cudarc::driver::sys::is_culib_present() }
    }) {
        return Err(CudaUnavailable);
    }

    let context = CudaContext::new(0)?;
    // Only the default stream is used, so per-allocation synchronization events are unnecessary.
    // SAFETY: every device allocation and operation below stays on this single stream.
    unsafe { context.disable_event_tracking() };
    let stream = context.default_stream();
    let module = context.load_module(Ptx::from_src(PTX))?;
    let function = module.load_function("search")?;

    let device_table = stream.clone_htod(hash_table)?;
    let device_block = stream.clone_htod(&input.block)?;
    let mut device_result = stream.alloc_zeros::<u64>(1)?;

    let seats = input.seats.map_or(-1, i32::from);
    let key_offset = i32::try_from(input.key_offset).map_err(|_| CudaUnavailable)?;
    let config = LaunchConfig {
        grid_dim: (
            (CANDIDATES_PER_LAUNCH / u64::from(THREADS_PER_BLOCK)) as u32,
            1,
            1,
        ),
        block_dim: (THREADS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };

    let mut batch_start = start;
    loop {
        // The kernel ABI is defined by `src/search.cu`; the launch remains unsafe because
        // the wrapper cannot verify argument order or device-side mutability.
        unsafe {
            stream
                .launch_builder(&function)
                .arg(&device_table)
                .arg(&device_block)
                .arg(&batch_start)
                .arg(&CANDIDATES_PER_LAUNCH)
                .arg(&seats)
                .arg(&key_offset)
                .arg(&mut device_result)
                .launch(config)
        }?;

        let mut result = [NO_KEY];
        stream.memcpy_dtoh(&device_result, &mut result)?;
        if result[0] != NO_KEY {
            return Ok(result[0]);
        }

        batch_start = batch_start.wrapping_add(CANDIDATES_PER_LAUNCH);
    }
}
