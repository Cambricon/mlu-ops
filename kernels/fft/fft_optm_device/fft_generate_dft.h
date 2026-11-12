/*************************************************************************
 * Copyright (C) [2024] by Cambricon, Inc.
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

// Plan creation validates the radix range and number of distinct entries.
// Bit zero represents radix 1, so radix 64 fits in the same mask.
__mlu_func__ int buildFFTDftTable(const FFTKernelFactors &args,
                                  dft_table_entry *table) {
  static_assert(FFT_MAX_SMALL_RADIX <= 64, "DFT radix mask too small");
  uint64_t seen = 0;
  int count = 0;
  int offset =
      (MAX_DFT_MATRIX_NR + 1) * sizeof(dft_table_entry) / (2 * sizeof(float));
  for (int large = 1; large <= args.factors[0]; ++large) {
    const int start = args.factors[5 * large + 4];
    for (int small = 1; small <= args.factors[start]; ++small) {
      const int radix = args.factors[start + 4 * small];
      const uint64_t bit = uint64_t{1} << (radix - 1);
      if (seen & bit) continue;
      seen |= bit;
      table[count].radix = radix;
      table[count].offset = offset;
      ++count;
      offset += radix * PAD_UP(radix, 64 / sizeof(float));
    }
  }
  return count;
}

// Only positive frequencies with a distinct conjugate contribute twice.
// DC and the even-length Nyquist bin have no imaginary contribution.
__mlu_func__ void prepareFFTC2RWeights(int radix, int columns, float *indices,
                                       float *real, float *imag) {
  __bang_gt_scalar(real, indices, 0.0f, columns);
  __bang_lt_scalar(imag, indices, static_cast<float>((radix + 1) / 2), columns);
  __bang_mul(real, real, imag, columns);
  __bang_mul_scalar(imag, real, -2.0f, columns);
  __bang_add_scalar(real, real, 1.0f, columns);
}

// For uint32_t p = row * column and m = UINT32_MAX / radix,
// mulhi(p, m) underestimates floor(p / radix) by at most one.
// Reduce row * column before converting to float. The real and imaginary
// output rows double as integer scratch until the phase is ready.
__mlu_func__ void generateFFTDftRow(uint32_t radix, uint32_t reciprocal,
                                     uint32_t row, int columns, float scale,
                                     const int32_t *indices, float *real,
                                     float *imag) {
  auto *quotient = reinterpret_cast<uint32_t *>(real);
  auto *product = reinterpret_cast<uint32_t *>(imag);
  __bang_mul_scalar(product, reinterpret_cast<const uint32_t *>(indices), row,
                    columns);
  __bang_mulh_scalar(quotient, product, reciprocal, columns);
  __bang_mul_scalar(quotient, quotient, radix, columns);
  __bang_sub(product, product, quotient, columns);
  __bang_ge_scalar(quotient, product, radix, columns);
  __bang_mul_scalar(quotient, quotient, radix, columns);
  __bang_sub(product, product, quotient, columns);
  __bang_int322float(imag, reinterpret_cast<int32_t *>(product), columns, 0);
  __bang_mul_scalar(imag, imag, scale, columns);
  __bang_cos(real, imag, columns);
  __bang_sin(imag, imag, columns);
}
