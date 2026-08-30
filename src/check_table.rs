use std::sync::OnceLock;

pub(crate) const PREFIX_LEN: usize = 6;
pub(crate) const HASH_TABLE_LEN: usize = 1 << 18;
pub(crate) const EMPTY_HASH_SLOT: u64 = u64::MAX;

const HASH_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_MASK: usize = HASH_TABLE_LEN - 1;
const DATA: &[u8; 411_324] = include_bytes!("../assets/keycheck.bin");

static HASH_TABLE: OnceLock<Box<[u64; HASH_TABLE_LEN]>> = OnceLock::new();

pub(crate) fn contains(prefix: &[u8]) -> bool {
    DATA.as_chunks::<PREFIX_LEN>()
        .0
        .binary_search_by(|row| row.as_slice().cmp(prefix))
        .is_ok()
}

pub(crate) fn hash_table() -> &'static [u64; HASH_TABLE_LEN] {
    HASH_TABLE.get_or_init(build_hash_table)
}

#[inline]
pub(crate) fn hash_contains(table: &[u64; HASH_TABLE_LEN], value: u64) -> bool {
    let mut index = hash_index(value);
    loop {
        match table[index] {
            current if current == value => return true,
            EMPTY_HASH_SLOT => return false,
            _ => index = (index + 1) & HASH_MASK,
        }
    }
}

pub(crate) fn prefix_value(prefix: &[u8; PREFIX_LEN]) -> u64 {
    u64::from_le_bytes([
        prefix[0], prefix[1], prefix[2], prefix[3], prefix[4], prefix[5], 0, 0,
    ])
}

fn build_hash_table() -> Box<[u64; HASH_TABLE_LEN]> {
    let mut table = vec![EMPTY_HASH_SLOT; HASH_TABLE_LEN];
    for prefix in DATA.as_chunks::<PREFIX_LEN>().0 {
        let value = prefix_value(prefix);
        let mut index = hash_index(value);
        loop {
            match table[index] {
                EMPTY_HASH_SLOT => {
                    table[index] = value;
                    break;
                }
                current if current == value => break,
                _ => index = (index + 1) & HASH_MASK,
            }
        }
    }

    match table.into_boxed_slice().try_into() {
        Ok(table) => table,
        Err(_) => unreachable!("hash table was created with the configured length"),
    }
}

fn hash_index(value: u64) -> usize {
    (value.wrapping_mul(HASH_MULTIPLIER) >> 46) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_prefixes_are_sorted_and_searchable() {
        let (rows, remainder) = DATA.as_chunks::<PREFIX_LEN>();
        assert!(remainder.is_empty());
        assert!(rows.windows(2).all(|pair| pair[0] <= pair[1]));

        for row in [rows[0], rows[rows.len() / 2], rows[rows.len() - 1]] {
            assert!(contains(&row));
        }
    }
}
