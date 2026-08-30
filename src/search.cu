using u8 = unsigned char;
using u32 = unsigned int;
using u64 = unsigned long long;

constexpr u32 P = 0xF513E783U;
constexpr u32 Q = 0xAE818F1BU;
constexpr u32 DP = 0x58C5D3F7U;
constexpr u32 DQ = 0xAC3A102BU;
constexpr u32 Q_INVERSE_MOD_P = 0x8764AA17U;
constexpr u32 P_N_PRIME = 0x488020D5U;
constexpr u32 Q_N_PRIME = 0xDB5FCCEDU;
constexpr u32 P_R_SQUARED = 0x4070DFF3U;
constexpr u32 Q_R_SQUARED = 0x732312ADU;
constexpr u64 P_RECIPROCAL = 0x000000010B68B52FULL;
constexpr u64 Q_RECIPROCAL = 0x00000001778D2629ULL;
constexpr u64 HASH_MULTIPLIER = 0x9E3779B97F4A7C15ULL;
constexpr u32 HASH_MASK = (1U << 18) - 1;
constexpr u64 EMPTY_HASH_SLOT = ~0ULL;
constexpr u64 RSA_MODULUS = 0xA70F8F62AA6E97D1ULL;

__device__ __forceinline__ u32 reduce_u64(u64 value, u32 modulus, u64 reciprocal) {
    const u64 quotient = __umul64hi(value, reciprocal);
    u64 remainder = value - quotient * modulus;
    if (remainder >= modulus) {
        remainder -= modulus;
    }
    return static_cast<u32>(remainder);
}

__device__ __forceinline__ u32 montgomery_mul(u32 left, u32 right, u32 modulus,
                                              u32 n_prime) {
    const u64 product = static_cast<u64>(left) * right;
    const u32 multiplier = static_cast<u32>(product) * n_prime;
    const u64 multiple = static_cast<u64>(multiplier) * modulus;
    const u32 product_low = static_cast<u32>(product);
    const u32 multiple_low = static_cast<u32>(multiple);
    const u64 carry = static_cast<u32>(product_low + multiple_low) < product_low;
    u64 reduced = (product >> 32) + (multiple >> 32) + carry;
    if (reduced >= modulus) {
        reduced -= modulus;
    }
    return static_cast<u32>(reduced);
}

template <u32 EXPONENT, int BITS, u32 MODULUS, u32 N_PRIME, u32 R_SQUARED>
__device__ __forceinline__ u32 montgomery_pow(u32 base) {
    const u32 montgomery_base = montgomery_mul(base, R_SQUARED, MODULUS, N_PRIME);
    u32 result = montgomery_base;
#pragma unroll 1
    for (int bit = BITS - 2; bit >= 0; --bit) {
        result = montgomery_mul(result, result, MODULUS, N_PRIME);
        if ((EXPONENT >> bit) & 1U) {
            result = montgomery_mul(result, montgomery_base, MODULUS, N_PRIME);
        }
    }
    return montgomery_mul(result, 1, MODULUS, N_PRIME);
}

__device__ __forceinline__ u64 private_key(u64 plaintext) {
    const u32 modulo_p = montgomery_pow<DP, 31, P, P_N_PRIME, P_R_SQUARED>(
        reduce_u64(plaintext, P, P_RECIPROCAL));
    const u32 modulo_q = montgomery_pow<DQ, 32, Q, Q_N_PRIME, Q_R_SQUARED>(
        reduce_u64(plaintext, Q, Q_RECIPROCAL));
    const u32 difference = modulo_p >= modulo_q ? modulo_p - modulo_q
                                                 : P - (modulo_q - modulo_p);
    const u32 correction = reduce_u64(static_cast<u64>(difference) * Q_INVERSE_MOD_P,
                                      P, P_RECIPROCAL);
    return static_cast<u64>(modulo_q) + static_cast<u64>(Q) * correction;
}

__device__ __forceinline__ u64 candidate_plaintext(u64 counter, int seats) {
    if (seats < 0) {
        const u64 free = counter & 0xFFFFFFFFFFULL;
        u32 variant = static_cast<u32>((counter >> 40) % 24);
        const u64 first = (variant & 1U) == 0 ? 4 : 5;
        variant >>= 1;
        const u64 second = (variant & 1U) == 0 ? 5 : 6;
        variant >>= 1;
        const u64 suffix_high = (variant & 1U) == 0 ? 2 : 13;
        variant >>= 1;
        const u64 suffix_low = 10 + variant;

        return (first << 60) | (second << 56) | (((free >> 24) & 0xFFFF) << 40) |
               (suffix_high << 36) | (suffix_low << 32) | (0x53ULL << 24) |
               (free & 0xFFFFFF);
    }

    const u64 free = counter & 0xFFFFFFFFULL;
    u32 variant = static_cast<u32>((counter >> 32) % 90);
    u64 second = variant % 15;
    if (second >= 7) {
        ++second;
    }
    variant /= 15;
    const u64 suffix_high = variant < 3 ? 2 : 13;
    const u64 suffix_low = 10 + variant % 3;
    const u64 seat_low = (static_cast<u32>(seats) & 0x3F) + 32;
    const u64 seat_high = (static_cast<u32>(seats) >> 6) + 32;

    return 0x6000000000000000ULL | (second << 56) |
           (((free >> 16) & 0xFFFF) << 40) | (suffix_high << 36) |
           (suffix_low << 32) | (seat_low << 24) | ((free & 0xFFFF) << 8) |
           seat_high;
}

__device__ __forceinline__ u8 hex_digit(u64 nibble) {
    return static_cast<u8>(nibble < 10 ? '0' + nibble : 'A' + nibble - 10);
}

__device__ __forceinline__ u32 pack_hex_word(u64 key, int high_shift) {
    return static_cast<u32>(hex_digit((key >> high_shift) & 0xF)) |
           (static_cast<u32>(hex_digit((key >> (high_shift - 4)) & 0xF)) << 8) |
           (static_cast<u32>(hex_digit((key >> (high_shift - 8)) & 0xF)) << 16) |
           (static_cast<u32>(hex_digit((key >> (high_shift - 12)) & 0xF)) << 24);
}

template <int WORD>
__device__ __forceinline__ u32 message_word(const u32 *base_block, int key_offset,
                                            u32 key0, u32 key1, u32 key2, u32 key3) {
    const int relative = WORD - (key_offset >> 2);
    const u32 shift = static_cast<u32>((key_offset & 3) * 8);
    u32 inserted = 0;

    if (shift == 0) {
        switch (relative) {
            case 0: inserted = key0; break;
            case 1: inserted = key1; break;
            case 2: inserted = key2; break;
            case 3: inserted = key3; break;
        }
    } else {
        switch (relative) {
            case 0: inserted = key0 << shift; break;
            case 1: inserted = (key0 >> (32 - shift)) | (key1 << shift); break;
            case 2: inserted = (key1 >> (32 - shift)) | (key2 << shift); break;
            case 3: inserted = (key2 >> (32 - shift)) | (key3 << shift); break;
            case 4: inserted = key3 >> (32 - shift); break;
        }
    }

    return base_block[WORD] | inserted;
}

#define ROTATE_LEFT(value, shift) (((value) << (shift)) | ((value) >> (32 - (shift))))
#define F(x, y, z) (((x) & (y)) | (~(x) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & ~(z)))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | ~(z)))
#define STEP(function, a, b, c, d, word, shift, constant) \
    (a) = (b) + ROTATE_LEFT((a) + function((b), (c), (d)) + (word) + (constant), (shift))

__device__ __forceinline__ u64 md5_prefix(
    u32 m0, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, u32 m6, u32 m7,
    u32 m8, u32 m9, u32 m10, u32 m11, u32 m12, u32 m13, u32 m14, u32 m15) {
    u32 a = 0x67452301U;
    u32 b = 0xEFCDAB89U;
    u32 c = 0x98BADCFEU;
    u32 d = 0x10325476U;

    STEP(F, a, b, c, d, m0, 7, 0xD76AA478U);
    STEP(F, d, a, b, c, m1, 12, 0xE8C7B756U);
    STEP(F, c, d, a, b, m2, 17, 0x242070DBU);
    STEP(F, b, c, d, a, m3, 22, 0xC1BDCEEEU);
    STEP(F, a, b, c, d, m4, 7, 0xF57C0FAFU);
    STEP(F, d, a, b, c, m5, 12, 0x4787C62AU);
    STEP(F, c, d, a, b, m6, 17, 0xA8304613U);
    STEP(F, b, c, d, a, m7, 22, 0xFD469501U);
    STEP(F, a, b, c, d, m8, 7, 0x698098D8U);
    STEP(F, d, a, b, c, m9, 12, 0x8B44F7AFU);
    STEP(F, c, d, a, b, m10, 17, 0xFFFF5BB1U);
    STEP(F, b, c, d, a, m11, 22, 0x895CD7BEU);
    STEP(F, a, b, c, d, m12, 7, 0x6B901122U);
    STEP(F, d, a, b, c, m13, 12, 0xFD987193U);
    STEP(F, c, d, a, b, m14, 17, 0xA679438EU);
    STEP(F, b, c, d, a, m15, 22, 0x49B40821U);

    STEP(G, a, b, c, d, m1, 5, 0xF61E2562U);
    STEP(G, d, a, b, c, m6, 9, 0xC040B340U);
    STEP(G, c, d, a, b, m11, 14, 0x265E5A51U);
    STEP(G, b, c, d, a, m0, 20, 0xE9B6C7AAU);
    STEP(G, a, b, c, d, m5, 5, 0xD62F105DU);
    STEP(G, d, a, b, c, m10, 9, 0x02441453U);
    STEP(G, c, d, a, b, m15, 14, 0xD8A1E681U);
    STEP(G, b, c, d, a, m4, 20, 0xE7D3FBC8U);
    STEP(G, a, b, c, d, m9, 5, 0x21E1CDE6U);
    STEP(G, d, a, b, c, m14, 9, 0xC33707D6U);
    STEP(G, c, d, a, b, m3, 14, 0xF4D50D87U);
    STEP(G, b, c, d, a, m8, 20, 0x455A14EDU);
    STEP(G, a, b, c, d, m13, 5, 0xA9E3E905U);
    STEP(G, d, a, b, c, m2, 9, 0xFCEFA3F8U);
    STEP(G, c, d, a, b, m7, 14, 0x676F02D9U);
    STEP(G, b, c, d, a, m12, 20, 0x8D2A4C8AU);

    STEP(H, a, b, c, d, m5, 4, 0xFFFA3942U);
    STEP(H, d, a, b, c, m8, 11, 0x8771F681U);
    STEP(H, c, d, a, b, m11, 16, 0x6D9D6122U);
    STEP(H, b, c, d, a, m14, 23, 0xFDE5380CU);
    STEP(H, a, b, c, d, m1, 4, 0xA4BEEA44U);
    STEP(H, d, a, b, c, m4, 11, 0x4BDECFA9U);
    STEP(H, c, d, a, b, m7, 16, 0xF6BB4B60U);
    STEP(H, b, c, d, a, m10, 23, 0xBEBFBC70U);
    STEP(H, a, b, c, d, m13, 4, 0x289B7EC6U);
    STEP(H, d, a, b, c, m0, 11, 0xEAA127FAU);
    STEP(H, c, d, a, b, m3, 16, 0xD4EF3085U);
    STEP(H, b, c, d, a, m6, 23, 0x04881D05U);
    STEP(H, a, b, c, d, m9, 4, 0xD9D4D039U);
    STEP(H, d, a, b, c, m12, 11, 0xE6DB99E5U);
    STEP(H, c, d, a, b, m15, 16, 0x1FA27CF8U);
    STEP(H, b, c, d, a, m2, 23, 0xC4AC5665U);

    STEP(I, a, b, c, d, m0, 6, 0xF4292244U);
    STEP(I, d, a, b, c, m7, 10, 0x432AFF97U);
    STEP(I, c, d, a, b, m14, 15, 0xAB9423A7U);
    STEP(I, b, c, d, a, m5, 21, 0xFC93A039U);
    STEP(I, a, b, c, d, m12, 6, 0x655B59C3U);
    STEP(I, d, a, b, c, m3, 10, 0x8F0CCC92U);
    STEP(I, c, d, a, b, m10, 15, 0xFFEFF47DU);
    STEP(I, b, c, d, a, m1, 21, 0x85845DD1U);
    STEP(I, a, b, c, d, m8, 6, 0x6FA87E4FU);
    STEP(I, d, a, b, c, m15, 10, 0xFE2CE6E0U);
    STEP(I, c, d, a, b, m6, 15, 0xA3014314U);
    STEP(I, b, c, d, a, m13, 21, 0x4E0811A1U);
    STEP(I, a, b, c, d, m4, 6, 0xF7537E82U);
    STEP(I, d, a, b, c, m11, 10, 0xBD3AF235U);
    STEP(I, c, d, a, b, m2, 15, 0x2AD7D2BBU);
    STEP(I, b, c, d, a, m9, 21, 0xEB86D391U);

    a += 0x67452301U;
    b += 0xEFCDAB89U;
    return static_cast<u64>(a) | (static_cast<u64>(b & 0xFFFFU) << 32);
}

__device__ __forceinline__ bool hash_contains(const u64 *table, u64 value) {
    u32 index = static_cast<u32>((value * HASH_MULTIPLIER) >> 46);
    for (;;) {
        const u64 current = table[index];
        if (current == value) {
            return true;
        }
        if (current == EMPTY_HASH_SLOT) {
            return false;
        }
        index = (index + 1) & HASH_MASK;
    }
}

// Out-of-line MD5 keeps register pressure low when both equivalent keys are checked.
__device__ __noinline__ bool key_matches(const u64 *hash_table, const u32 *base_block,
                                         int key_offset, u64 key) {
    const u32 key0 = pack_hex_word(key, 60);
    const u32 key1 = pack_hex_word(key, 44);
    const u32 key2 = pack_hex_word(key, 28);
    const u32 key3 = pack_hex_word(key, 12);
#define MESSAGE_WORD(index) message_word<index>(base_block, key_offset, key0, key1, key2, key3)
    const bool matched = hash_contains(hash_table, md5_prefix(
        MESSAGE_WORD(0), MESSAGE_WORD(1), MESSAGE_WORD(2), MESSAGE_WORD(3),
        MESSAGE_WORD(4), MESSAGE_WORD(5), MESSAGE_WORD(6), MESSAGE_WORD(7),
        MESSAGE_WORD(8), MESSAGE_WORD(9), MESSAGE_WORD(10), MESSAGE_WORD(11),
        MESSAGE_WORD(12), MESSAGE_WORD(13), MESSAGE_WORD(14), MESSAGE_WORD(15)));
#undef MESSAGE_WORD
    return matched;
}

extern "C" __global__ void search(const u64 *hash_table, const u32 *base_block, u64 start,
                                  u64 count, int seats, int key_offset, u64 *result) {
    const u64 index = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }

    const u64 counter = start + index;
    const u64 key = private_key(candidate_plaintext(counter, seats));
    u64 matched_key = key;
    if (!key_matches(hash_table, base_block, key_offset, key)) {
        if (key > ~RSA_MODULUS ||
            !key_matches(hash_table, base_block, key_offset, key + RSA_MODULUS)) {
            return;
        }
        matched_key += RSA_MODULUS;
    }
    atomicCAS(reinterpret_cast<unsigned long long *>(result), 0ULL, matched_key);
}
