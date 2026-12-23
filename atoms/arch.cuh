// SPDX-License-Identifier: Apache-2.0
// MetaX C550 (Wave64 / MACA) architecture & safety primitives.
#pragma once

#include <cstdint>

#if defined(__MACACC__)
  #include <mcr/mc_runtime.h>
  #define KDA_WAVE_SIZE 64
  #define KDA_FULL_WAVE_MASK 0xffffffffffffffffULL
  static inline int kda_clear_and_check_last_error() {
    return static_cast<int>(mcGetLastError());
  }
  static inline void kda_clear_stale_error() { (void)mcGetLastError(); }
#else
  #define KDA_WAVE_SIZE 32
  #define KDA_FULL_WAVE_MASK 0xffffffffU
  static inline int kda_clear_and_check_last_error() {
    return static_cast<int>(cudaGetLastError());
  }
  static inline void kda_clear_stale_error() { (void)cudaGetLastError(); }
#endif

namespace kda_metax {

#if defined(__MACACC__) || defined(__CUDACC__)

__device__ __forceinline__ float halfwave32_sum(float v) {
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 16);
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 8);
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 4);
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 2);
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 1);
  return v;
}

__device__ __forceinline__ float wave_max_4grp(float v) {
  v = fmaxf(v, __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 16));
#if KDA_WAVE_SIZE == 64
  v = fmaxf(v, __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 32));
#endif
  return v;
}

__device__ __forceinline__ float wave_sum_4grp(float v) {
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 16);
#if KDA_WAVE_SIZE == 64
  v += __shfl_xor_sync(KDA_FULL_WAVE_MASK, v, 32);
#endif
  return v;
}

// Bounded watchdog for any device-side polling loop (never spin unboundedly).
struct DeviceWatchdog {
  int64_t t0;
  int64_t max_cycles;
  int iters;
  int max_iters;

  __device__ __forceinline__ explicit DeviceWatchdog(
      int max_iter_limit = 1 << 20, int64_t max_clock_cycles = 500000000LL)
      : t0(clock64()),
        max_cycles(max_clock_cycles),
        iters(0),
        max_iters(max_iter_limit) {}

  __device__ __forceinline__ bool expired() {
    if (++iters >= max_iters) return true;
    if ((iters & 1023) == 0 && (clock64() - t0) >= max_cycles) return true;
    return false;
  }
};

#endif

}  // namespace kda_metax
