/*************************************************************************
 * Copyright (C) [2026] by Cambricon, Inc.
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

#pragma once

#include <cstdint>

// A tile contains whole short rows or a slice of one long row. Keep the
// product order j * (scalar * k) identical for both layouts.
constexpr int kTwiddleTile = 2048;

__mlu_func__ void computeFFTTwiddlePhase(float *phase, float *outer_index,
                                         float *row_start, int inner,
                                         int first_row, int first_col,
                                         int count, bool column, float scalar) {
  auto *indices = reinterpret_cast<int32_t *>(phase);
  __bang_incseq(indices, count);
  __bang_int322float(phase, indices, count, 0);
  if (count <= inner) {
    __bang_add_scalar(phase, phase,
                      static_cast<float>(first_col + (column ? 1 : 0)), count);
    const int k = first_row + (column ? 0 : 1);
    __bang_mul_scalar(phase, phase, scalar * k, count);
    return;
  }

  // Recover local row and column from a tile-local index. Adding half a
  // unit avoids rounding down at row boundaries for indices below 2048.
  __bang_add_scalar(outer_index, phase, 0.5f, count);
  __bang_mul_scalar(outer_index, outer_index, 1.0f / inner, count);
  __bang_floor(outer_index, outer_index, count);
  __bang_mul_scalar(row_start, outer_index, static_cast<float>(inner), count);
  __bang_sub(phase, phase, row_start, count);
  if (column) __bang_add_scalar(phase, phase, 1.0f, count);
  __bang_add_scalar(outer_index, outer_index,
                    static_cast<float>(first_row + (column ? 0 : 1)), count);
  __bang_mul_scalar(outer_index, outer_index, scalar, count);
  __bang_mul(phase, phase, outer_index, count);
}

// Each stage stores a cosine plane followed by a sine plane. Overlap stores
// of the previous tile with both trigonometric operations on the current one.
__mlu_func__ int64_t generateFFTTwiddleStage(float *buffer, float *output,
                                             float *inverse, int radix,
                                             int butterflies, int sections,
                                             int nfft, bool column,
                                             float sign) {
  const int inner = column ? radix - 1 : butterflies;
  const int outer = column ? butterflies : radix - 1;
  const int64_t plane = static_cast<int64_t>(inner) * outer;

  const float scalar =
      sign * 2.0f * static_cast<float>(FFT_PI) * sections / nfft;
  const int rows = inner > kTwiddleTile ? 1 : kTwiddleTile / inner;
  const int rows_per_task = (outer - 1) / taskDim + 1;
  const int tile_rows = rows < rows_per_task ? rows : rows_per_task;
  const int slices = (inner - 1) / kTwiddleTile + 1;
  const int64_t tiles =
      static_cast<int64_t>((outer - 1) / tile_rows + 1) * slices;
  float *phase = buffer;
  float *outer_index = phase + kTwiddleTile;
  float *outputs = outer_index + kTwiddleTile;
  const int slot_stride = (inverse ? 3 : 2) * kTwiddleTile;
  if (taskId >= tiles) return 2 * plane;
  int64_t prev_offset = 0;
  int prev_bytes = 0;
  int ping = 0;
  for (int64_t i = taskId; i < tiles + taskDim; i += taskDim) {
    const int pong = ping ^ 1;
    // Step 1: store the previous tile with its own offset and tail size.
    if (i >= taskDim) {
      float *real = outputs + pong * slot_stride;
      float *imag = real + kTwiddleTile;
      __memcpy_async(output + prev_offset, real, prev_bytes, NRAM2GDRAM);
      __memcpy_async(output + plane + prev_offset, imag, prev_bytes,
                     NRAM2GDRAM);
      if (inverse) {
        __memcpy_async(inverse + prev_offset, real, prev_bytes, NRAM2GDRAM);
        __memcpy_async(inverse + plane + prev_offset, imag + kTwiddleTile,
                       prev_bytes, NRAM2GDRAM);
      }
    }
    // Step 0: compute the current tile.
    if (i < tiles) {
      const int row = (i / slices) * tile_rows;
      const int col = (i % slices) * kTwiddleTile;
      const int height = outer - row < tile_rows ? outer - row : tile_rows;
      const int width = inner - col < kTwiddleTile ? inner - col : kTwiddleTile;
      const int count = height * width;
      float *real = outputs + ping * slot_stride;
      float *imag = real + kTwiddleTile;
      computeFFTTwiddlePhase(phase, outer_index, real, inner, row, col, count,
                             column, scalar);
      __bang_cos(real, phase, count);
      __bang_sin(imag, phase, count);
      if (inverse) __bang_mul_scalar(imag + kTwiddleTile, imag, -1.0f, count);
      prev_offset = static_cast<int64_t>(row) * inner + col;
      prev_bytes = count * sizeof(float);
    }
    __sync();
    ping = pong;
  }
  return 2 * plane;
}
