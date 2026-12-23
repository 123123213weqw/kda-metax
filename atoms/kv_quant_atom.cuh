// SPDX-License-Identifier: Apache-2.0
// Register-level bit-packing and byte_perm unpack atoms for MetaX C550.
#pragma once

#include <cstdint>

namespace kda_metax {

#if defined(__MACACC__) || defined(__CUDACC__)

__device__ __forceinline__ short float_to_bf16_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<short>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float(short raw) {
  return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(raw)) << 16);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2_fast(float a, float b) {
  const uint32_t ua = __float_as_uint(a) + 0x8000u;
  const uint32_t ub = __float_as_uint(b) + 0x8000u;
#if defined(__MACA_ARCH__)
  return __builtin_mxc_byte_perm(ub, ua, 0x07060302);
#else
  return (ua >> 16) | (ub & 0xFFFF0000u);
#endif
}

// SWAR 4-bit two's-complement [-7..7] -> packed int8x4 in 4 integer ops.
__device__ __forceinline__ int32_t unpack_int4x4_to_i8x4(uint16_t packed4) {
  const uint32_t w = static_cast<uint32_t>(packed4);
  const uint32_t t = (w & 0x000Fu) | ((w & 0x00F0u) << 4) |
                     ((w & 0x0F00u) << 8) | ((w & 0xF000u) << 12);
  return static_cast<int32_t>(t | ((t & 0x08080808u) * 0x1Eu));
}

// Exact int8 -> BF16 pair conversion (every int8 in [-128,127] has <= 7 mantissa bits).
__device__ __forceinline__ uint32_t i8x2_to_bf16x2_exact(int8_t a, int8_t b) {
  const uint32_t ua = __float_as_uint(static_cast<float>(a));
  const uint32_t ub = __float_as_uint(static_cast<float>(b));
#if defined(__MACA_ARCH__)
  return __builtin_mxc_byte_perm(ub, ua, 0x07060302);
#else
  return (ua >> 16) | (ub & 0xFFFF0000u);
#endif
}

#endif

}  // namespace kda_metax
