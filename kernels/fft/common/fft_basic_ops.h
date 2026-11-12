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

#ifndef KERNELS_FFT_COMMON_FFT_BASIC_OPS_H_
#define KERNELS_FFT_COMMON_FFT_BASIC_OPS_H_

#include <algorithm>
#include <string>

#include "core/cnnl_helper.h"
#include "core/context.h"
#include "core/tensor.h"
#include "core/tool.h"
#include "kernels/fft/common/fft_resource.h"
#include "kernels/kernel.h"
#include "mlu_op.h"

#ifndef FFT_L_LIMIT
#define FFT_L_LIMIT 4096
#endif

bool fftIsFloatDtype(const mluOpDataType_t dtype);

mluOpStatus_t fftGetMatMulWorkspaceSize(mluOpHandle_t handle,
                                        size_t &workspace_size, int m, int k,
                                        int n, bool is_trans_a, bool is_trans_b,
                                        mluOpDataType_t a_compute_type,
                                        mluOpDataType_t b_compute_type,
                                        mluOpDataType_t data_type,
                                        const std::string api);

mluOpStatus_t fftMatMul(mluOpHandle_t handle, int m, int k, int n, void *a_ptr,
                        void *b_ptr, void *c_ptr, bool is_trans_a,
                        bool is_trans_b, float alpha, float beta,
                        mluOpDataType_t a_compute_type,
                        mluOpDataType_t b_compute_type,
                        mluOpDataType_t data_type, void *workspace,
                        size_t workspace_size, const std::string api);

mluOpStatus_t fftGetBatchMatMulBcastWorkspaceSize(
    mluOpHandle_t handle, size_t &workspace_size, int m, int k, int n,
    int batch, bool is_trans_a, bool is_trans_b, mluOpDataType_t a_compute_type,
    mluOpDataType_t b_compute_type, mluOpDataType_t data_type,
    const std::string api);

mluOpStatus_t fftGet2dMatMulWorkspaceSize(mluOpHandle_t handle,
                                          size_t &workspace_size, int m, int k,
                                          int n, int batch,
                                          mluOpDataType_t dtype,
                                          const std::string api);
mluOpStatus_t fft2dMatMul(mluOpHandle_t handle, int m, int k, int n, int batch,
                          mluOpDataType_t dtype, void *a, void *b, void *c,
                          void *workspace, size_t workspace_size,
                          const std::string api);

mluOpStatus_t fftBatchMatMulBcast(mluOpHandle_t handle, int m, int k, int n,
                                  int batch, void *a_ptr, void *b_ptr,
                                  void *c_ptr, bool is_trans_a, bool is_trans_b,
                                  float alpha, float beta,
                                  mluOpDataType_t a_compute_type,
                                  mluOpDataType_t b_compute_type,
                                  mluOpDataType_t data_type, void *workspace,
                                  size_t workspace_size, const std::string api);

mluOpStatus_t fftGetTransposeWorkspaceSize(mluOpHandle_t handle,
                                           size_t &workspace_size, int dim_num,
                                           int64_t ori_dims[], int permute[],
                                           mluOpDataType_t data_type,
                                           const std::string api);

mluOpStatus_t fftTranspose(mluOpHandle_t handle, int dim_num,
                           int64_t ori_dims[], int64_t transed_dims[],
                           int permute[], void *ori_ptr, void *transed_ptr,
                           mluOpDataType_t data_type, void *workspace,
                           size_t workspace_size, const std::string api);

mluOpStatus_t fftGetOptensorWorkspaceSize(mluOpHandle_t handle,
                                          size_t &workspace_size,
                                          int64_t elem_num,
                                          mluOpDataType_t data_type,
                                          const std::string api);

mluOpStatus_t fftOptensor(mluOpHandle_t handle, int64_t elem_num, void *in1_ptr,
                          void *in2_ptr, void *out_ptr, float alpha1,
                          float alpha2, float beta, mluOpDataType_t data_type,
                          cnnlOpTensorDesc_t op_type, void *workspace,
                          size_t workspace_size, const std::string api);

// Returns 0 for Stockham, 1 for Cooley-Tukey, or -1 if neither is usable.
int findFFTOptLimit(mluOpHandle_t handle, const int n, const int batch, int &m,
                    int &L, int &s, int &L_sub, bool &find_stockham);
#endif  // KERNELS_FFT_COMMON_FFT_BASIC_OPS_H_
