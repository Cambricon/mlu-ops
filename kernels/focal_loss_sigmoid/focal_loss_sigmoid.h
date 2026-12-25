/*************************************************************************
 * Copyright (C) [2022] by Cambricon, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************/
#ifndef KERNELS_FOCAL_LOSS_SIGMOID_FOCAL_LOSS_SIGMOID_H
#define KERNELS_FOCAL_LOSS_SIGMOID_FOCAL_LOSS_SIGMOID_H

#include "mlu_op.h"

typedef enum {
  COMPUTATION_FAST = 0,           /* fastest algorithm. */
  COMPUTATION_HIGH_PRECISION = 1, /* high-precision algorithm. */
} focalLossSigmoidPreference_t;

mluOpStatus_t MLUOP_WIN_API mluOpBlockKernelFocalLossSigmoidForwardHalf(
    cnrtDim3_t k_dim, cnrtFunctionType_t k_type, cnrtQueue_t queue,
    const focalLossSigmoidPreference_t prefer, const void *input,
    const void *target, const void *weight, const int32_t N, const int32_t C,
    const float alpha, const float gamma, void *output);

mluOpStatus_t MLUOP_WIN_API mluOpBlockKernelFocalLossSigmoidForwardFloat(
    cnrtDim3_t k_dim, cnrtFunctionType_t k_type, cnrtQueue_t queue,
    const focalLossSigmoidPreference_t prefer, const void *input,
    const void *target, const void *weight, const int32_t N, const int32_t C,
    const float alpha, const float gamma, void *output);

mluOpStatus_t MLUOP_WIN_API mluOpBlockKernelFocalLossSigmoidBackwardHalf(
    cnrtDim3_t k_dim, cnrtFunctionType_t k_type, cnrtQueue_t queue,
    const void *input, const void *target, const void *weight,
    const float gamma, const float alpha, const int32_t dim_n,
    const int32_t deal_n, const int32_t dim_c, void *output);

mluOpStatus_t MLUOP_WIN_API mluOpBlockKernelFocalLossSigmoidBackwardFloat(
    cnrtDim3_t k_dim, cnrtFunctionType_t k_type, cnrtQueue_t queue,
    const void *input, const void *target, const void *weight,
    const float gamma, const float alpha, const int32_t dim_n,
    const int32_t deal_n, const int32_t dim_c, void *output);

#if __BANG_ARCH__ == 592 || (__BANG_ARCH__ >= 613 && __MLU_SRAM_SIZE__ != 0)
// The packed compare operates on groups of 16 lanes. With 256 classes,
// out-of-range labels need a ninth bit, so use the 16-bit path at the limit.
constexpr int kFocalGroupWidth = 16;
constexpr int kFocalMaxClasses = 256;

// Fold sigmoid's negation into the base-2 exponent conversion.
static __mlu_func__ void focalSigmoid(float *dst, const float *src, int count) {
#if __BANG_ARCH__ == 617
  __asm__ volatile(
      "fuse.nram.f32 [%[d]], %[n], [%[s]], .mul(0xBFB8AA3B), .pow2(), "
      ".add(0x3F800000);" ::
          [d] "r"(dst),
      [n] "r"(count), [s] "r"(src)
      : "memory");
#else
  __bang_mul_scalar(dst, src, -1.4426950408889634f, count);
  __bang_pow2(dst, dst, count);
  __bang_add_scalar(dst, dst, 1.0f, count);
#endif
  __bang_recip(dst, dst, count);
}

#if __BANG_ARCH__ == 592
// A single pair of scalar stores per valid label replaces read-modify-write
// on the sigmoid result. Forward negates the target, backward the other lanes.
static __mlu_func__ void focalSignInput(float *input, float *scale,
                                        float *scratch, const int32_t *target,
                                        int rows, int cols, int count,
                                        float alpha, bool backward) {
  constexpr uint32_t sign = 0x80000000u;
  uint32_t *mask = (uint32_t *)scratch;
  __bang_write_value(mask, count, backward ? sign : 0u);
  for (int i = 0; i < rows; ++i) {
    const uint32_t t = __load_nram(target + i);
    if (t < (uint32_t)cols) {
      const int idx = i * cols + t;
      __store_nram(mask + idx, backward ? 0u : sign);
      __store_nram(scale + idx, -alpha);
    }
  }
  __bang_bxor((uint32_t *)input, (uint32_t *)input, mask, count);
}
#else
// Keep small forward tiles and ping-pong backward tiles within 30 KiB per
// float buffer. Larger forward slices benefit from the full NRAM capacity.
constexpr int kFocalTileElements = 7680;

// Each row compares [0, ..., cols - 1] with one label. Out-of-range
// labels therefore produce an all-negative row without scalar branches.
// Both buffers have rows * cols elements, with cols a multiple of 16.
template <bool Forward>
static __mlu_func__ void focalLossTargetMask(float *bits, float *scratch,
                                             const int32_t *target, int rows,
                                             int cols) {
  int32_t *indices = (int32_t *)bits;
  int32_t *labels = (int32_t *)scratch;
  // Clamp as unsigned before narrowing. Invalid labels (including negative
  // values) map to the first index just outside their row.
  __bang_mineq_scalar((uint32_t *)indices, (const uint32_t *)target,
                      (uint32_t)cols, rows);
  __bang_incseq(labels, rows);
  __asm__ volatile(
      "fuse.nram.s32 [%[dst]], %[n], [%[dst]], .mul(%[c]), .add([%[t]]);" ::
          [dst] "r"(labels),
      [n] "r"(rows), [c] "r"(cols), [t] "r"(indices)
      : "memory");
  // Group comparisons are row-local. For cols < 256, wrapping both
  // flattened indices and labels modulo 256 keeps the sentinel distinct.
  if ((Forward || __BANG_ARCH__ == 613) && cols < kFocalMaxClasses) {
    // Word i packs four consecutive indices 4i + {0,1,2,3}.
    __bang_int322int8((int8_t *)labels, labels, rows, 0, 0);
    const int words = rows * cols / 4;
    __bang_incseq(indices, words);
    // Each packed word advances four byte indices modulo 256.
    constexpr int kWordMask = kFocalMaxClasses / sizeof(int32_t) - 1;
    __bang_band_scalar(indices, indices, kWordMask, words);
    __asm__ volatile(
        "fuse.nram.s32 [%[i]], %[n], [%[i]], .mul(0x04040404), "
        ".add(0x03020100);" ::[i] "r"(indices),
        [n] "r"(words)
        : "memory");
    int8_t *lane = (int8_t *)bits;
    __bang_expand_eq(lane, lane, (int8_t *)labels, rows, cols);
    __bang_eq_bitindex(lane, lane, (int8_t)1, rows * cols);
    return;
  }
  // Pack 2i and 2i+1 in one word. Tile sizes fit in 16 bits.
  __bang_int322int16((int16_t *)labels, labels, rows, 0, 0);
  const int pairs = rows * cols / 2;
  __bang_incseq(indices, pairs);
  __asm__ volatile(
      "fuse.nram.s32 [%[i]], %[n], [%[i]], .mul(0x00020002), "
      ".add(0x00010000);" ::[i] "r"(indices),
      [n] "r"(pairs)
      : "memory");
  int16_t *lane = (int16_t *)bits;
  __bang_expand_eq(lane, lane, (int16_t *)labels, rows, cols);
  __bang_eq_bitindex(lane, lane, (int16_t)1, rows * cols);
}
#endif
#endif

#endif  // KERNELS_FOCAL_LOSS_SIGMOID_FOCAL_LOSS_SIGMOID_H
