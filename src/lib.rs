use std::{error::Error, fmt};

use md5::{Digest, Md5};

mod check_table;
#[cfg(any(windows, target_os = "linux"))]
mod cuda;
mod search;

pub(crate) const MODULUS: u64 = 0xA70F_8F62_AA6E_97D1;
pub(crate) const PUBLIC_EXPONENT: u64 = 0x1_0001;

pub(crate) const REGISTRATION_PREFIX: &[u8; 6] = b"UTRISO";
pub(crate) const HEX_DIGITS: &[u8; 16] = b"0123456789ABCDEF";
pub(crate) const KEY_HEX_LEN: usize = 16;

const CHECK_MARKERS: &[u8; 6] = b"55776B";
const MAX_NAME_BYTES: usize = 31;
const MAX_SEAT_COUNT: u16 = 14_335;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeygenError {
    EmptyKey,
    InvalidKeyCharacter(char),
    NameEncodingFailed,
    NameTooLong { actual: usize, maximum: usize },
    RandomnessUnavailable,
    SeatCountOutOfRange(u16),
    GeneratedKeyRejected,
}

impl fmt::Display for KeygenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyKey => f.write_str("registration key is empty"),
            Self::InvalidKeyCharacter(character) => {
                write!(
                    f,
                    "registration key contains invalid character {character:?}"
                )
            }
            Self::NameEncodingFailed => {
                f.write_str("failed to encode registration name with the local system code page")
            }
            Self::NameTooLong { actual, maximum } => write!(
                f,
                "encoded registration name is {actual} bytes; maximum is {maximum}"
            ),
            Self::RandomnessUnavailable => {
                f.write_str("failed to obtain randomness from the operating system")
            }
            Self::SeatCountOutOfRange(actual) => write!(
                f,
                "seat count is {actual}; supported range is 1..={MAX_SEAT_COUNT}"
            ),
            Self::GeneratedKeyRejected => f.write_str("the generated key failed final validation"),
        }
    }
}

impl Error for KeygenError {}

pub fn validate(name: &str, key: &str) -> Result<bool, KeygenError> {
    let name = encode_local_name(name)?;
    let key = normalize_key(key)?;
    Ok(validate_normalized(&name, &key).valid)
}

pub fn generate(name: &str, seats: Option<u16>) -> Result<String, KeygenError> {
    let name = encode_local_name(name)?;
    if let Some(seats) = seats
        && !(1..=MAX_SEAT_COUNT).contains(&seats)
    {
        return Err(KeygenError::SeatCountOutOfRange(seats));
    }

    let start = getrandom::u64().map_err(|_| KeygenError::RandomnessUnavailable)?;
    let input = search::SearchInput::new(&name, seats);
    let key = format!("{:016X}", search::find_key(&input, start));
    let validation = validate_normalized(&name, &key);
    if !validation.valid
        || seats.is_some_and(|expected| validation.seat_count != i32::from(expected))
    {
        return Err(KeygenError::GeneratedKeyRejected);
    }

    Ok(key)
}

#[must_use]
pub fn hyphenate_key(key: &str) -> String {
    if key.len() != KEY_HEX_LEN || !key.is_ascii() {
        return key.to_owned();
    }

    format!(
        "{}-{}-{}-{}",
        &key[..4],
        &key[4..8],
        &key[8..12],
        &key[12..]
    )
}

struct Validation {
    valid: bool,
    seat_count: i32,
}

fn validate_normalized(name: &[u8], normalized_key: &str) -> Validation {
    let registration_number = parse_hex_mod(normalized_key, MODULUS);
    let rsa_plaintext = pow_mod(registration_number, PUBLIC_EXPONENT, MODULUS);

    // zhswrite emits an unpadded lowercase hexadecimal string into a pre-zeroed buffer.
    let operated = format!("{rsa_plaintext:x}");
    let mut operated_regcode = [0_u8; 56];
    operated_regcode[..operated.len()].copy_from_slice(operated.as_bytes());

    let mut flag = 0_i32;
    let mut seat_count = 0_i32;

    if operated_regcode[0] != CHECK_MARKERS[0] && operated_regcode[0] != b'4' {
        if operated_regcode[0] != CHECK_MARKERS[2] && operated_regcode[1] != CHECK_MARKERS[3] {
            if operated_regcode[0] == CHECK_MARKERS[4] || operated_regcode[1] == CHECK_MARKERS[5] {
                flag += 4;
                let seat_c = decode_official_hex_pair(operated_regcode[14], operated_regcode[15]);
                seat_count = decode_official_hex_pair(operated_regcode[8], operated_regcode[9]);
                seat_count += seat_c << 6;
            }
        } else {
            flag += 4;
            seat_count = decode_official_hex_pair(operated_regcode[8], operated_regcode[9]);
        }
    } else {
        flag += 1;
        if operated_regcode[1] == CHECK_MARKERS[1] || operated_regcode[1] == b'6' {
            flag += 1;
        }
        if operated_regcode[8] == b'5' {
            flag += 1;
        }
        if operated_regcode[9] == b'3' {
            flag += 1;
        }
    }

    if operated_regcode[6] != b'2' && operated_regcode[6] != b'd' {
        flag -= 1;
    }
    if !matches!(operated_regcode[7], b'a' | b'b' | b'c') {
        flag -= 1;
    }
    flag -= 2;

    let md5 = composite_md5(name, normalized_key.as_bytes());
    let table_match = check_table::contains(&md5[..check_table::PREFIX_LEN]);
    if table_match {
        flag -= 2;
    }

    Validation {
        valid: flag == 0 && table_match,
        seat_count,
    }
}

#[cfg(windows)]
fn encode_local_name(name: &str) -> Result<Vec<u8>, KeygenError> {
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Globalization::{CP_ACP, WideCharToMultiByte};

    let name = truncate_at_nul(name);
    if name.is_empty() {
        return Ok(Vec::new());
    }

    let wide: Vec<u16> = name.encode_utf16().collect();
    let wide_len = i32::try_from(wide.len()).map_err(|_| KeygenError::NameTooLong {
        actual: name.len(),
        maximum: MAX_NAME_BYTES,
    })?;

    // SAFETY: `wide` is valid for `wide_len` elements and all output pointers are null
    // during this size query.
    let required = unsafe {
        WideCharToMultiByte(
            CP_ACP,
            0,
            wide.as_ptr(),
            wide_len,
            null_mut(),
            0,
            null(),
            null_mut(),
        )
    };
    if required <= 0 {
        return Err(KeygenError::NameEncodingFailed);
    }

    let required = required as usize;
    ensure_name_length(required)?;

    let mut encoded = vec![0_u8; required];
    // SAFETY: both buffers are valid for the lengths supplied, and the output buffer
    // was allocated from the size returned by the preceding call.
    let written = unsafe {
        WideCharToMultiByte(
            CP_ACP,
            0,
            wide.as_ptr(),
            wide_len,
            encoded.as_mut_ptr(),
            required as i32,
            null(),
            null_mut(),
        )
    };
    if written != required as i32 {
        return Err(KeygenError::NameEncodingFailed);
    }

    Ok(encoded)
}

#[cfg(not(windows))]
fn encode_local_name(name: &str) -> Result<Vec<u8>, KeygenError> {
    let encoded = truncate_at_nul(name).as_bytes().to_vec();
    ensure_name_length(encoded.len())?;

    Ok(encoded)
}

fn truncate_at_nul(name: &str) -> &str {
    name.split_once('\0').map_or(name, |(prefix, _)| prefix)
}

fn ensure_name_length(actual: usize) -> Result<(), KeygenError> {
    if actual > MAX_NAME_BYTES {
        Err(KeygenError::NameTooLong {
            actual,
            maximum: MAX_NAME_BYTES,
        })
    } else {
        Ok(())
    }
}

fn normalize_key(key: &str) -> Result<String, KeygenError> {
    let mut normalized = String::with_capacity(key.len());
    for character in key.chars() {
        if character == '-' {
            continue;
        }
        if !character.is_ascii_hexdigit() {
            return Err(KeygenError::InvalidKeyCharacter(character));
        }
        normalized.push(character.to_ascii_uppercase());
    }

    if normalized.is_empty() {
        return Err(KeygenError::EmptyKey);
    }

    Ok(normalized)
}

fn parse_hex_mod(input: &str, modulus: u64) -> u64 {
    if input.len() <= 16 {
        return u64::from_str_radix(input, 16).expect("input was validated as hexadecimal")
            % modulus;
    }

    input.bytes().fold(0_u64, |value, byte| {
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'A'..=b'F' => byte - b'A' + 10,
            _ => unreachable!("input was validated as hexadecimal"),
        };
        ((u128::from(value) * 16 + u128::from(digit)) % u128::from(modulus)) as u64
    })
}

fn pow_mod(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut result = 1_u64;
    base %= modulus;

    while exponent != 0 {
        if exponent & 1 == 1 {
            result = mul_mod(result, base, modulus);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = mul_mod(base, base, modulus);
        }
    }

    result
}

fn mul_mod(left: u64, right: u64, modulus: u64) -> u64 {
    (u128::from(left) * u128::from(right) % u128::from(modulus)) as u64
}

fn decode_official_hex(byte: u8) -> i32 {
    if byte < b'a' {
        i32::from(byte) - i32::from(b'0')
    } else {
        i32::from(byte) - i32::from(b'W')
    }
}

fn decode_official_hex_pair(high: u8, low: u8) -> i32 {
    decode_official_hex(high) * 16 + decode_official_hex(low) - 32
}

fn composite_md5(name: &[u8], key: &[u8]) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(REGISTRATION_PREFIX);
    hasher.update(name);
    hasher.update(key);
    hasher.finalize().into()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn seat_candidates_preserve_the_requested_count() {
        for (counter, seats) in [
            (0_u64, 1_u16),
            (0x1234_5678_9ABC_DEF0, 399),
            (u64::MAX, 14_335),
        ] {
            let key = format!("{:016X}", search::candidate_key(counter, Some(seats)));
            let validation = validate_normalized(b"Aster Vale", &key);

            assert_eq!(validation.seat_count, i32::from(seats));
        }
    }

    #[test]
    fn rejects_seat_count_outside_the_supported_range() {
        for seats in [0, 14_336] {
            assert_eq!(
                generate("Aster Vale", Some(seats)).unwrap_err(),
                KeygenError::SeatCountOutOfRange(seats)
            );
        }
    }

    #[test]
    fn encoded_name_length_is_limited_to_the_official_buffer() {
        assert_eq!(
            generate("12345678901234567890123456789012", None).unwrap_err(),
            KeygenError::NameTooLong {
                actual: 32,
                maximum: 31,
            }
        );
    }
}
