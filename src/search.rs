use std::sync::atomic::{AtomicU64, Ordering};

use crate::{
    HEX_DIGITS, KEY_HEX_LEN, REGISTRATION_PREFIX,
    check_table::{self, HASH_TABLE_LEN},
};

const P: u32 = 0xF513_E783;
const Q: u32 = 0xAE81_8F1B;
const DP: u32 = 0x58C5_D3F7;
const DQ: u32 = 0xAC3A_102B;
const Q_INVERSE_MOD_P: u32 = 0x8764_AA17;
const P_N_PRIME: u32 = 0x4880_20D5;
const Q_N_PRIME: u32 = 0xDB5F_CCED;
const P_R_SQUARED: u32 = 0x4070_DFF3;
const Q_R_SQUARED: u32 = 0x7323_12AD;
const HEX_PAIRS: [[u8; 2]; 256] = build_hex_pairs();

const fn build_hex_pairs() -> [[u8; 2]; 256] {
    let mut pairs = [[0_u8; 2]; 256];
    let mut byte = 0;
    while byte < pairs.len() {
        pairs[byte] = [HEX_DIGITS[byte >> 4], HEX_DIGITS[byte & 0xF]];
        byte += 1;
    }
    pairs
}

pub(crate) struct SearchInput {
    pub(crate) block: [u8; 64],
    pub(crate) key_offset: usize,
    pub(crate) seats: Option<u16>,
}

impl SearchInput {
    pub(crate) fn new(name: &[u8], seats: Option<u16>) -> Self {
        let key_offset = REGISTRATION_PREFIX.len() + name.len();
        let message_len = key_offset + KEY_HEX_LEN;
        let mut bytes = [0_u8; 64];
        bytes[..REGISTRATION_PREFIX.len()].copy_from_slice(REGISTRATION_PREFIX);
        bytes[REGISTRATION_PREFIX.len()..key_offset].copy_from_slice(name);
        bytes[message_len] = 0x80;
        bytes[56..64].copy_from_slice(&((message_len as u64) * 8).to_le_bytes());

        Self {
            block: bytes,
            key_offset,
            seats,
        }
    }
}

pub(crate) fn find_key(input: &SearchInput, start: u64) -> u64 {
    let hash_table = check_table::hash_table();

    #[cfg(any(windows, target_os = "linux"))]
    if let Ok(key) = crate::cuda::search(input, start, hash_table) {
        return key;
    }

    cpu_search(input, start, hash_table)
}

fn cpu_search(input: &SearchInput, start: u64, hash_table: &[u64; HASH_TABLE_LEN]) -> u64 {
    let thread_count = std::thread::available_parallelism().map_or(1, usize::from);
    let result = AtomicU64::new(0);

    std::thread::scope(|scope| {
        for worker in 0..thread_count {
            let result = &result;
            scope.spawn(move || {
                let mut counter = start.wrapping_add(worker as u64);
                let mut block = input.block;
                let stride = thread_count as u64;

                while result.load(Ordering::Relaxed) == 0 {
                    for _ in 0..4096 {
                        let key = candidate_key(counter, input.seats);
                        if let Some(key) =
                            matching_key(&mut block, input.key_offset, hash_table, key)
                            && result
                                .compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed)
                                .is_ok()
                        {
                            return;
                        }
                        counter = counter.wrapping_add(stride);
                    }
                }
            });
        }
    });

    result.load(Ordering::Relaxed)
}

fn matching_key(
    block: &mut [u8; 64],
    key_offset: usize,
    hash_table: &[u64; HASH_TABLE_LEN],
    key: u64,
) -> Option<u64> {
    if check_table::hash_contains(hash_table, md5_prefix(block, key_offset, key)) {
        return Some(key);
    }

    key.checked_add(crate::MODULUS).filter(|alternate| {
        check_table::hash_contains(hash_table, md5_prefix(block, key_offset, *alternate))
    })
}

pub(crate) fn candidate_plaintext(counter: u64, seats: Option<u16>) -> u64 {
    match seats {
        None => {
            let free = counter & 0xFF_FFFF_FFFF;
            let mut variant = ((counter >> 40) % 24) as u8;
            let first = if variant & 1 == 0 { 4_u64 } else { 5_u64 };
            variant >>= 1;
            let second = if variant & 1 == 0 { 5_u64 } else { 6_u64 };
            variant >>= 1;
            let suffix_high = if variant & 1 == 0 { 2_u64 } else { 13_u64 };
            variant >>= 1;
            let suffix_low = 10 + variant;

            (first << 60)
                | (second << 56)
                | (((free >> 24) & 0xFFFF) << 40)
                | (suffix_high << 36)
                | (u64::from(suffix_low) << 32)
                | (0x53 << 24)
                | (free & 0xFF_FFFF)
        }
        Some(seats) => {
            let free = counter & 0xFFFF_FFFF;
            let mut variant = ((counter >> 32) % 90) as u8;
            let mut second = variant % 15;
            if second >= 7 {
                second += 1;
            }
            variant /= 15;
            let suffix_high = if variant < 3 { 2_u64 } else { 13_u64 };
            let suffix_low = 10 + variant % 3;
            let seat_low = u64::from((seats & 0x3F) + 32);
            let seat_high = u64::from((seats >> 6) + 32);

            0x6000_0000_0000_0000
                | (u64::from(second) << 56)
                | (((free >> 16) & 0xFFFF) << 40)
                | (suffix_high << 36)
                | (u64::from(suffix_low) << 32)
                | (seat_low << 24)
                | ((free & 0xFFFF) << 8)
                | seat_high
        }
    }
}

pub(crate) fn candidate_key(counter: u64, seats: Option<u16>) -> u64 {
    private_key(candidate_plaintext(counter, seats))
}

pub(crate) fn private_key(plaintext: u64) -> u64 {
    let modulo_p = montgomery_pow(reduce_u64(plaintext, P), DP, P, P_N_PRIME, P_R_SQUARED);
    let modulo_q = montgomery_pow(reduce_u64(plaintext, Q), DQ, Q, Q_N_PRIME, Q_R_SQUARED);
    let difference = if modulo_p >= modulo_q {
        modulo_p - modulo_q
    } else {
        P - (modulo_q - modulo_p)
    };
    let correction = (u64::from(difference) * u64::from(Q_INVERSE_MOD_P)) % u64::from(P);

    u64::from(modulo_q) + u64::from(Q) * correction
}

fn reduce_u64(value: u64, modulus: u32) -> u32 {
    (u128::from(value) % u128::from(modulus)) as u32
}

fn montgomery_pow(base: u32, exponent: u32, modulus: u32, n_prime: u32, r_squared: u32) -> u32 {
    let montgomery_base = montgomery_mul(base, r_squared, modulus, n_prime);
    let mut result = montgomery_base;
    let mut bit = 1_u32 << (31 - exponent.leading_zeros());
    bit >>= 1;

    while bit != 0 {
        result = montgomery_mul(result, result, modulus, n_prime);
        if exponent & bit != 0 {
            result = montgomery_mul(result, montgomery_base, modulus, n_prime);
        }
        bit >>= 1;
    }

    montgomery_mul(result, 1, modulus, n_prime)
}

fn montgomery_mul(left: u32, right: u32, modulus: u32, n_prime: u32) -> u32 {
    let product = u64::from(left) * u64::from(right);
    let multiplier = (product as u32).wrapping_mul(n_prime);
    let multiple = u64::from(multiplier) * u64::from(modulus);
    let carry = u64::from((product as u32).wrapping_add(multiple as u32) < product as u32);
    let mut reduced = (product >> 32) + (multiple >> 32) + carry;
    if reduced >= u64::from(modulus) {
        reduced -= u64::from(modulus);
    }
    reduced as u32
}

pub(crate) fn md5_prefix(block: &mut [u8; 64], key_offset: usize, key: u64) -> u64 {
    let (destination, remainder) = block[key_offset..key_offset + KEY_HEX_LEN].as_chunks_mut::<2>();
    debug_assert!(remainder.is_empty());
    for (pair, byte) in destination.iter_mut().zip(key.to_be_bytes()) {
        *pair = HEX_PAIRS[usize::from(byte)];
    }

    let mut state = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476];
    md5::block_api::compress(&mut state, std::slice::from_ref(&*block));
    u64::from(state[0]) | (u64::from(state[1] & 0xFFFF) << 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MODULUS, composite_md5, pow_mod};

    const PRIVATE_EXPONENT: u64 = 0x0A7C_AD91_77AE_95A9;

    #[test]
    fn crt_private_operation_matches_direct_modular_exponentiation() {
        let name = b"Vector Lark";
        let input = SearchInput::new(name, None);
        let mut block = input.block;
        for plaintext in [
            0x4500_002A_53AB_CDEF,
            0x56FF_FFDB_5312_3456,
            0x6001_232A_20AB_CD20,
            0x6FFF_FFDC_5FFF_FFFF,
        ] {
            let key = private_key(plaintext);
            assert_eq!(key, pow_mod(plaintext, PRIVATE_EXPONENT, MODULUS));

            let key = format!("{key:016X}");
            let expected = composite_md5(name, key.as_bytes());
            let expected_prefix = [
                expected[0],
                expected[1],
                expected[2],
                expected[3],
                expected[4],
                expected[5],
            ];
            assert_eq!(
                md5_prefix(&mut block, input.key_offset, private_key(plaintext)),
                check_table::prefix_value(&expected_prefix)
            );
        }
    }
}
