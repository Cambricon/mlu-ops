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

#include <limits>

#include <algorithm>
#include <string>
#include "kernels/fft/irfft/irfft.h"
#include "kernels/fft/common/fft_common_kernels.h"

/*
 * Compute reserve-space and workspace sizes for matmul-based C2R1D.
 */
mluOpStatus_t computeC2R1DMatmulResourceSize(mluOpHandle_t handle,
                                             mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpMakeFFTPlanMany]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  // getFFTStrategy has finalized the strategy and optimization parameters.

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);
  size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];
  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Input  : [batch, (n / 2 + 1) * 2]
      // Matmul Matrix : [n, (n / 2 + 1) * 2]
      // Matmul Result : [batch, n * 2]
      int dim0 = n;
      int dim1 = FFT_HALF(n);
      int dft_mat_num = dim0 * dim1;

      // reservespace size allocation
      fft_plan->reservespace_size = 0;
      fft_plan->reservespace_size +=
          dft_mat_num * mluOpDataTypeBytes(in_c_dtype);

      /* CNFFT_FUNC_MATMUL :
         -------------------------
         |        input          |
         -------------------------
                    |
                    | input contiguous
                   \|/
         -------------------------
         |    input_contiguous   |
         -------------------------
                    |
                    | input pad
                   \|/
         -------------------------
         |      input_pad        |
         -------------------------
                    |
                    |
                   \|/
         -------------------------
         |        input          |
         -------------------------
                    |
                    | matmul
                   \|/
         -------------------------
         |   output_contiguous   |
         -------------------------
                    |
                    | output contiguous
                   \|/
         -------------------------
         |        output         |
         -------------------------
      */
      // worksapce size allocation
      fft_plan->matmul_addrs.internal_workspace_size = 0;
      fft_plan->workspace_size = 0;

      // input contiguous
      size_t input_size = in_c_dtype_size * fft_plan->inum;
      fft_plan->workspace_size +=
          fft_plan->is_input_contiguous ? 0 : input_size;

      // input pad
      bool need_pad = (fft_plan->inembed[0] != FFT_HALF(n));
      int64_t padded_input_num = int64_t(batch) * FFT_HALF(n);
      size_t padded_input_size = in_c_dtype_size * padded_input_num;
      fft_plan->workspace_size += need_pad ? padded_input_size : 0;

      // matmul workspace
      size_t matmul_workspace_size = 0;
      status = fftGetMatMulWorkspaceSize(
          handle, matmul_workspace_size, batch, dim1 * 2, dim0, false, true,
          in_e_dtype, in_e_dtype, in_r_dtype, api);
      CHECK_RETURN(api, status);
      fft_plan->matmul_addrs.internal_workspace_size =
          std::max(fft_plan->matmul_addrs.internal_workspace_size,
                   matmul_workspace_size);

      // output contiguous
      size_t output_size =
          mluOpDataTypeBytes(fft_plan->output_dtype) * fft_plan->onum;
      fft_plan->workspace_size +=
          fft_plan->is_output_contiguous ? 0 : output_size;

      VLOG(5) << "internal workspace size: "
              << fft_plan->matmul_addrs.internal_workspace_size;
      VLOG(5) << "total workspace size: " << fft_plan->workspace_size;
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY:
    case CNFFT_FUNC_STOCKHAM: {
      int L = fft_plan->L;
      int m = (1 << fft_plan->m);
      // Matmul Input  : 2 * [batch, 2^m, L]
      // Matmul Matrix : 2 * [L, L]
      // Matmul Result : 4 * [batch, 2^m, L]
      int dft_mat_times = COMPLEX;
      int dim0 = L;
      int dim1 = L;
      int dft_mat_num = dft_mat_times * dim0 * dim1;

      // reservespace size allocation
      fft_plan->reservespace_size = 0;
      fft_plan->reservespace_size += dft_mat_num * in_r_dtype_size;

      /* CNFFT_FUNC_COOLEY_TUKEY :
         -------------------------
         |        input          |
         -------------------------
                    |
                    | input contiguous
                   \|/
         -------------------------
         |    input_contiguous   |
         -------------------------
                    |
                    | input pad
                   \|/
         -------------------------
         |      input_pad        |
         -------------------------
                    |
                    | input trans: batch * (n / 2 + 1) * 2 --> 2 * batch * (n /
         2 + 1)
                   \|/
         -------------------------
         |    input_transed_re   |
         |    input_transed_im   |
         -------------------------
                    |
                    | stridedslice
                    | optensor(im mul -1)
                   \|/
         -------------------------
         |    input_reversed_re   |
         |    input_reversed_im   |
         -------------------------
                    |
                    | concat
                   \|/
         -------------------------
         |    input_merged_re    |
         |    input_merged_im    |
         -------------------------
                    |
                    | input trans: 2 * batch * L * 2^m --> 2 * batch * 2^m * L
                   \|/
         -------------------------
         |       input_re        |
         |       input_im        |
         -------------------------
                    |
                    | matmul
                    | optensor(re_mul_re - im_mul_im, re_mul_im + im_mul_re)
                   \|/
         -------------------------
         |     matmul_re_mul_re   | (matmul_re)
         |     matmul_re_mul_im   | (matmul_im)
         |     matmul_im_mul_re   |
         |     matmul_im_mul_im   |
         -------------------------
                    |
                    | output merge
                   \|/
         -------------------------
         |   output_contiguous   |
         -------------------------
                    |
                    | output contiguous
                   \|/
         -------------------------
         |        output         |
         -------------------------
      */
      // worksapce size allocation
      fft_plan->matmul_addrs.internal_workspace_size = 0;
      fft_plan->workspace_size = 0;

      // input contiguous
      size_t input_size = in_c_dtype_size * fft_plan->inum;
      fft_plan->workspace_size +=
          fft_plan->is_input_contiguous ? 0 : input_size;

      // input pad
      bool need_pad = (fft_plan->inembed[0] != FFT_HALF(n));
      int64_t padded_input_num = int64_t(batch) * FFT_HALF(n);
      size_t padded_input_size = in_c_dtype_size * padded_input_num;
      fft_plan->workspace_size += need_pad ? padded_input_size : 0;

      // input merge (transed_input and reversed_input reuse input_re)
      int64_t merged_input_num = int64_t(batch) * n;
      size_t merged_input_size = in_c_dtype_size * merged_input_num;
      fft_plan->workspace_size += merged_input_size;
      // input merge workspace:
      // transpose workspace: batch * (n / 2 + 1) * 2 --> 2 * batch * (n / 2 +
      // 1) concat workspace: concat do not need workspace now
      const int trans_1st_dim_num = 2;
      int64_t trans_1st_input_dims[trans_1st_dim_num] = {padded_input_num,
                                                         COMPLEX};
      int trans_1st_permute[trans_1st_dim_num] = {1, 0};
      size_t trans_1st_workspace_size = 0;
      status = fftGetTransposeWorkspaceSize(
          handle, trans_1st_workspace_size, trans_1st_dim_num,
          trans_1st_input_dims, trans_1st_permute, in_r_dtype, api);
      CHECK_RETURN(api, status);
      fft_plan->matmul_addrs.internal_workspace_size =
          std::max(fft_plan->matmul_addrs.internal_workspace_size,
                   trans_1st_workspace_size);

      // input trans
      int64_t transed_input_num = int64_t(batch) * n;
      size_t transed_input_size = in_c_dtype_size * transed_input_num;
      fft_plan->workspace_size += transed_input_size;
      // input trans workspace:  2 * batch * L * 2^m --> 2 * batch * 2^m * L
      const int trans_2nd_dim_num = 3;
      int64_t trans_2nd_input_dims[trans_2nd_dim_num] = {
          int64_t(COMPLEX) * batch, L, m};
      int trans_2nd_permute[trans_2nd_dim_num] = {0, 2, 1};
      size_t trans_2nd_workspace_size = 0;
      status = fftGetTransposeWorkspaceSize(
          handle, trans_2nd_workspace_size, trans_2nd_dim_num,
          trans_2nd_input_dims, trans_2nd_permute, in_r_dtype, api);
      CHECK_RETURN(api, status);
      fft_plan->matmul_addrs.internal_workspace_size =
          std::max(fft_plan->matmul_addrs.internal_workspace_size,
                   trans_2nd_workspace_size);

      // matmul output
      const int matmul_times =
          4;  // real mul real, real mul imag, imag mul real, imag mul imag
      int64_t per_matmul_output_num = int64_t(batch) * n;
      size_t per_matmul_output_size = in_r_dtype_size * per_matmul_output_num;
      size_t matmul_output_size = matmul_times * per_matmul_output_size;
      fft_plan->workspace_size += matmul_output_size;
      // matmul workspace
      size_t matmul_workspace_size = 0;
      if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
        status = fftGetMatMulWorkspaceSize(
            handle, matmul_workspace_size, batch * m, L, L, false, true,
            in_e_dtype, in_e_dtype, in_r_dtype, api);
        CHECK_RETURN(api, status);
        fft_plan->matmul_addrs.internal_workspace_size =
            std::max(fft_plan->matmul_addrs.internal_workspace_size,
                     matmul_workspace_size);
      } else {
        if (batch > std::numeric_limits<int>::max() / 2) {
          return MLUOP_STATUS_NOT_SUPPORTED;
        }
        status = fftGetBatchMatMulBcastWorkspaceSize(
            handle, matmul_workspace_size, 2 * L, L, m, batch * 2, false, false,
            in_e_dtype, in_e_dtype, in_r_dtype, api);
        CHECK_RETURN(api, status);
        fft_plan->matmul_addrs.internal_workspace_size =
            std::max(fft_plan->matmul_addrs.internal_workspace_size,
                     matmul_workspace_size);
      }
      // optensor workspace
      size_t optensor_workspace_size = 0;
      status =
          fftGetOptensorWorkspaceSize(handle, optensor_workspace_size,
                                      per_matmul_output_num, in_r_dtype, api);
      CHECK_RETURN(api, status);
      fft_plan->matmul_addrs.internal_workspace_size =
          std::max(fft_plan->matmul_addrs.internal_workspace_size,
                   optensor_workspace_size);

      // output merge workspace
      size_t merge_workspace_size =
          COMPLEX * in_r_dtype_size * per_matmul_output_num;
      fft_plan->matmul_addrs.internal_workspace_size = std::max(
          fft_plan->matmul_addrs.internal_workspace_size, merge_workspace_size);

      // output contiguous
      size_t output_size =
          mluOpDataTypeBytes(fft_plan->output_dtype) * fft_plan->onum;
      fft_plan->workspace_size +=
          fft_plan->is_output_contiguous ? 0 : output_size;

      VLOG(5) << "internal workspace size: "
              << fft_plan->matmul_addrs.internal_workspace_size;
      VLOG(5) << "total workspace size: " << fft_plan->workspace_size;
    }; break;
    default:
      break;
  }
  return status;
}

static void configureIRFFT1dMatmulReserveAddrs(mluOpHandle_t handle,
                                               mluOpFFTPlan_t fft_plan) {
  size_t dft_mat_size = 0;
  const int dft_mat_times = COMPLEX;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
  int n = fft_plan->n[0];

  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Matrix : [n, (n / 2 + 1)*2]
      int dim0 = n;
      int dim1 = FFT_HALF(n);
      size_t per_dft_mat_size = dim0 * dim1 * mluOpDataTypeBytes(in_c_dtype);
      dft_mat_size = dft_mat_times * per_dft_mat_size;
      fft_plan->matmul_addrs.dft_matrix_addr = fft_plan->reservespace_addr;
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY:
    case CNFFT_FUNC_STOCKHAM: {
      // Matmul Matrix : 2 * [L, L]
      int L = fft_plan->L;
      int dim0 = L;
      int dim1 = L;
      size_t per_dft_mat_size = dim0 * dim1 * in_r_dtype_size;
      dft_mat_size = dft_mat_times * per_dft_mat_size;
      fft_plan->matmul_addrs.dft_matrix_addr = fft_plan->reservespace_addr;
      fft_plan->matmul_addrs.dft_re_matrix_addr = fft_plan->reservespace_addr;
      fft_plan->matmul_addrs.dft_im_matrix_addr =
          (uint8_t *)fft_plan->reservespace_addr + per_dft_mat_size;
    }; break;
    default: {
      break;
    }
  }
}

mluOpStatus_t setIRFFT1dReserveArea(mluOpHandle_t handle,
                                    mluOpFFTPlan_t fft_plan,
                                    const std::string api) {
  if (fft_plan->prime) {
    configureIRFFT1dMatmulReserveAddrs(handle, fft_plan);

    // Preserve reserve-area validation; matrix generation runs during ExecFFT.
    if (fft_plan->fft_strategy != CNFFT_FUNC_MATMUL &&
        fft_plan->fft_strategy != CNFFT_FUNC_COOLEY_TUKEY &&
        fft_plan->fft_strategy != CNFFT_FUNC_STOCKHAM) {
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
  } else {
    mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
    size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);

    int nfft = fft_plan->n[0];
    size_t factors_size = FFT_MAXFACTORS * sizeof(int);  // bytes
    size_t twiddles_size = in_c_dtype_size * nfft * 2;
    size_t reservespace_offset = 0;
    fft_plan->mlu_addrs.twiddles =
        (uint8_t *)fft_plan->reservespace_addr + reservespace_offset;
    reservespace_offset += twiddles_size;
    fft_plan->mlu_addrs.twiddles_end =
        (uint8_t *)fft_plan->mlu_addrs.twiddles + fft_plan->twiddles_used_bytes;

    fft_plan->mlu_addrs.dft_matrix =
        (int *)((uint8_t *)fft_plan->reservespace_addr + reservespace_offset);
    reservespace_offset += FFT_DFT_GDRAM_BYTES;

    // Reserve the factors slot. Kernels receive FFTKernelFactors by value.
    reservespace_offset += factors_size;
  }
  return MLUOP_STATUS_SUCCESS;
}

static void configureIRFFT1dMatmulWorkspaceAddrs(mluOpHandle_t handle,
                                                 mluOpFFTPlan_t fft_plan,
                                                 void *input, void *workspace,
                                                 void *output) {
  VLOG(5) << "Into configure IRFFT1d Matmul Workspace Addrs";
  size_t workspace_cur_offset = 0;
  size_t workspace_cur_offset_to_end = 0;
  size_t workspace_total_size = fft_plan->workspace_size;
  void *workspace_end = (uint8_t *)workspace + workspace_total_size;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);
  size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];

  // input contiguous
  size_t input_size = in_c_dtype_size * fft_plan->inum;
  if (!fft_plan->is_input_contiguous) {
    fft_plan->matmul_addrs.input_contiguous_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += input_size;
  } else {
    fft_plan->matmul_addrs.input_contiguous_addr = input;
  }

  // input pad
  bool need_pad = (fft_plan->inembed[0] != FFT_HALF(n));
  int64_t padded_input_num = int64_t(batch) * FFT_HALF(n);
  size_t padded_input_size = in_c_dtype_size * padded_input_num;
  if (need_pad) {
    fft_plan->matmul_addrs.input_pad_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += padded_input_size;
  } else {
    fft_plan->matmul_addrs.input_pad_addr =
        fft_plan->matmul_addrs.input_contiguous_addr;
  }

  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY ||
      fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    // input merge (transed_input and reversed_input reuse input_re)
    // 1st input trans: batch * (n / 2 + 1) * 2 --> 2 * batch * (n / 2 + 1)
    size_t transed_1st_input_size = padded_input_size;
    fft_plan->matmul_addrs.input_transed_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += transed_1st_input_size;

    // input reverse(stridedslice)
    int64_t reversed_input_num = int64_t(batch) * (n - FFT_HALF(n));
    size_t reversed_input_size = in_c_dtype_size * reversed_input_num;
    fft_plan->matmul_addrs.input_reversed_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += reversed_input_size;

    // input merge
    int64_t merged_input_num = int64_t(batch) * n;
    size_t merged_input_size = in_c_dtype_size * merged_input_num;
    fft_plan->matmul_addrs.input_merged_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += merged_input_size;

    // input_re reuse transed_input and reversed_input
    // 2nd input trans: 2 * batch * L * 2^m --> 2 * batch * 2^m * L
    size_t transed_2nd_input_size = merged_input_size;
    fft_plan->matmul_addrs.input_re_addr =
        (uint8_t *)fft_plan->matmul_addrs.input_transed_addr;
    fft_plan->matmul_addrs.input_im_addr =
        (uint8_t *)fft_plan->matmul_addrs.input_re_addr +
        transed_2nd_input_size / COMPLEX;
  }

  // Internal scratch is bound by mluOpSetFFTReserveArea.

  // output contiguous
  size_t output_size =
      mluOpDataTypeBytes(fft_plan->output_dtype) * fft_plan->onum;
  if (!fft_plan->is_output_contiguous) {
    workspace_cur_offset_to_end += output_size;
    fft_plan->matmul_addrs.output_contiguous_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
  } else {
    fft_plan->matmul_addrs.output_contiguous_addr = output;
  }

  // matmul output
  size_t per_matmul_output_size = 0;
  int64_t per_matmul_output_num = int64_t(batch) * n;
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY ||
      fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    per_matmul_output_size = in_r_dtype_size * per_matmul_output_num;
    workspace_cur_offset_to_end += per_matmul_output_size;
    fft_plan->matmul_addrs.matmul_im_mul_im_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
    workspace_cur_offset_to_end += per_matmul_output_size;
    fft_plan->matmul_addrs.matmul_im_mul_re_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
    workspace_cur_offset_to_end += per_matmul_output_size;
    fft_plan->matmul_addrs.matmul_re_mul_im_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
    workspace_cur_offset_to_end += per_matmul_output_size;
    fft_plan->matmul_addrs.matmul_re_mul_re_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
  }
}

static void configureIRFFT1dWorkspaceAddrs(mluOpHandle_t handle,
                                           mluOpFFTPlan_t fft_plan, void *input,
                                           void *workspace, void *output) {
  VLOG(5) << "Into configure IRFFT1d Workspace Addrs";
  const std::string make_plan_api = "[configureIRFFT1dWorkspaceAddrs]";
  size_t workspace_size = 0;
  size_t reservespace_size = 0;

  // c2r
  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t out_c_dtype = fft_plan->output_dtype;

  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;
  int nfft = fft_plan->n[0];

  size_t buffer_size = batch * in_c_dtype_size * nfft;

  size_t offset = 0;
  fft_plan->mlu_addrs.buffer_buf = (uint8_t *)workspace + offset;
  offset += buffer_size * 2;

  if (fft_plan->is_input_contiguous &&
      fft_plan->inembed[0] <= FFT_HALF(nfft)) {
    fft_plan->mlu_addrs.input = input;
  } else {
    fft_plan->mlu_addrs.input = (uint8_t *)workspace + offset;
    offset += buffer_size;
  }

  if (fft_plan->is_output_contiguous) {
    fft_plan->mlu_addrs.output = output;
  } else {
    fft_plan->mlu_addrs.output = (uint8_t *)workspace + offset;
    offset += buffer_size;
  }

  if (fft_plan->inembed[0] < FFT_HALF(nfft)) {
    fft_plan->mlu_addrs.input_pad_addr = (uint8_t *)workspace + offset;
  }
}

// input    : in input
// output   : in input_contiguous_addr
static mluOpStatus_t makeIRFFT1dContiguousInput(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan,
                                                const void *input) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into makeIRFFT1dContiguousInput";
  auto status = MLUOP_STATUS_SUCCESS;
  if (!fft_plan->is_input_contiguous ||
      (!fft_plan->prime && fft_plan->inembed[0] > fft_plan->n[0] / 2 + 1)) {
    VLOG(5) << "launch mluOpContiguous for irfft1d input";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 2;
    int64_t dims[IN_DIM_NUM] = {
        fft_plan->batch, fft_plan->prime ? fft_plan->inembed[0]
                                         : std::min(fft_plan->inembed[0],
                                                    FFT_HALF(fft_plan->n[0]))};
    int64_t strides[IN_DIM_NUM] = {fft_plan->idist, fft_plan->istride};
    status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                           fft_plan->input_dtype, IN_DIM_NUM,
                                           dims, strides);
    CHECK_RETURN(api, status);

    status = mluOpContiguous(handle, input_desc, input,
                             (fft_plan->prime)
                                 ? fft_plan->matmul_addrs.input_contiguous_addr
                                 : fft_plan->mlu_addrs.input);
    CHECK_RETURN(api, status);
  }
  return status;
}

// input    : in input_contiguous_addr
// output   : in input_pad_addr
static mluOpStatus_t padIRFFT1dContiguousInput(mluOpHandle_t handle,
                                               mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into padIRFFT1dContiguousInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];
  bool need_pad = (fft_plan->inembed[0] != FFT_HALF(n));
  if (need_pad) {
    VLOG(5) << "launch cnnlOpPad for input pad";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        padded_input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(padded_input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 2;
    int64_t dims[IN_DIM_NUM] = {batch, int64_t(fft_plan->inembed[0]) * COMPLEX};
    status = mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, dims);
    CHECK_RETURN(api, status);

    int64_t padded_dims[IN_DIM_NUM] = {batch, int64_t(FFT_HALF(n)) * COMPLEX};
    status = mluOpSetTensorDescriptor_v2(padded_input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, padded_dims);
    CHECK_RETURN(api, status);

    const int64_t padding =
        (int64_t(FFT_HALF(n)) - fft_plan->inembed[0]) * COMPLEX;
    if (padding < std::numeric_limits<int>::min() ||
        padding > std::numeric_limits<int>::max()) {
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
    const int pad_dim_num = 4;

    int paddings[pad_dim_num] = {
        0, 0, 0, static_cast<int>(padding)};
    uint64_t padding_value = 0x00000000;

    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor_v2(input_desc, cnnl_input_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_padded_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_padded_input_desc.getAddress()));
    CALL_CNNL(
        mluOpConvertDescriptor_v2(padded_input_desc, cnnl_padded_input_desc));
    CALL_CNNL(cnnlPad(cnnl_handle, cnnl_input_desc,
                      (fft_plan->prime)
                          ? fft_plan->matmul_addrs.input_contiguous_addr
                          : fft_plan->mlu_addrs.input,
                      paddings, &padding_value, cnnl_padded_input_desc,
                      (fft_plan->prime) ? fft_plan->matmul_addrs.input_pad_addr
                                        : fft_plan->mlu_addrs.input_pad_addr));

    VLOG(5) << "irfft cnnlOpPad end";
  }
  return status;
}

// input    : in input_contiguous_addr
// output   : in input_pad_addr
static mluOpStatus_t padIRFFT2dContiguousInput(mluOpHandle_t handle,
                                               mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into padIRFFT1dContiguousInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  int batch = fft_plan->batch;
  int n0 = fft_plan->n[0];
  int n1 = fft_plan->n[1];
  bool need_pad1 = fft_plan->inembed[0] != n0;
  bool need_pad2 = fft_plan->inembed[1] != FFT_HALF(n1);
  bool need_pad = need_pad1 || need_pad2;
  if (need_pad) {
    VLOG(5) << "launch cnnlOpPad for input pad";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        padded_input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(padded_input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 3;
    int64_t dims[IN_DIM_NUM] = {
        batch, std::min(fft_plan->inembed[0], n0),
        int64_t(std::min(fft_plan->inembed[1], FFT_HALF(n1))) * COMPLEX};
    status = mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, dims);
    CHECK_RETURN(api, status);

    int64_t padded_dims[IN_DIM_NUM] = {batch, n0,
                                       int64_t(FFT_HALF(n1)) * COMPLEX};
    status = mluOpSetTensorDescriptor_v2(padded_input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, padded_dims);
    CHECK_RETURN(api, status);

    const int64_t padding = std::max<int64_t>(
        (int64_t(FFT_HALF(n1)) - fft_plan->inembed[1]) * COMPLEX, 0);
    if (padding > std::numeric_limits<int>::max()) {
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
    const int pad_dim_num = 6;
    int paddings[pad_dim_num] = {
        0, 0,
        0, std::max((n0 - fft_plan->inembed[0]), 0),
        0, static_cast<int>(padding)};
    uint64_t padding_value = 0x00000000;

    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor_v2(input_desc, cnnl_input_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_padded_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_padded_input_desc.getAddress()));
    CALL_CNNL(
        mluOpConvertDescriptor_v2(padded_input_desc, cnnl_padded_input_desc));
    CALL_CNNL(cnnlPad(cnnl_handle, cnnl_input_desc,
                      fft_plan->mlu_addrs.input, paddings, &padding_value,
                      cnnl_padded_input_desc,
                      fft_plan->mlu_addrs.input_pad_addr));

    VLOG(5) << "irfft cnnlOpPad end";
  }
  return status;
}

/*  only for CNFFT_FUNC_COOLEY_TUKEY:
         -------------------------
         |      input_pad        |
         -------------------------
                    |
                    | input trans: batch * (n / 2 + 1) * 2 --> 2 * batch * (n /
   2 + 1)
                   \|/
         -------------------------
         |    input_transed_re   |
         |    input_transed_im   |
         -------------------------
                    |
                    | stridedslice
                    | optensor(im mul -1)
                   \|/
         -------------------------
         |    input_reversed_re   |
         |    input_reversed_im   |
         -------------------------
                    |
                    | concat
                   \|/
         -------------------------
         |    input_merged_re    |
         |    input_merged_im    |
         -------------------------
*/
static mluOpStatus_t mergeIRFFT1dInput(mluOpHandle_t handle,
                                       mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into mergeIRFFT1dInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY ||
      fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
    mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                     ? MLUOP_DTYPE_HALF
                                     : MLUOP_DTYPE_FLOAT;
    size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
    int batch = fft_plan->batch;
    int n = fft_plan->n[0];

    // 1st transpose: batch * (n / 2 + 1) * 2 --> 2 * batch * (n / 2 + 1)
    VLOG(5) << "launch mluOpTranspose for input";
    int64_t padded_input_num = int64_t(batch) * FFT_HALF(n);
    const int trans_dim_num = 2;
    int64_t trans_input_dims[trans_dim_num] = {padded_input_num, COMPLEX};
    int64_t trans_output_dims[trans_dim_num] = {COMPLEX, padded_input_num};
    int trans_permute[trans_dim_num] = {1, 0};

    status =
        fftTranspose(handle, trans_dim_num, trans_input_dims, trans_output_dims,
                     trans_permute, fft_plan->matmul_addrs.input_pad_addr,
                     fft_plan->matmul_addrs.input_transed_addr, in_r_dtype,
                     fft_plan->matmul_addrs.internal_workspace_addr,
                     fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);

    // stridedslice: [a, b, c, d]    --> [d, c, b]
    // stridedslice: [a, b, c, d, e] --> [d, c, b]
    VLOG(5) << "launch mluOpStridedSlice for input";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        ss_input_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        ss_output_desc;
    status = mluOpCreateTensorDescriptor(ss_input_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(ss_output_desc.getAddress());
    CHECK_RETURN(api, status);

    const int ss_dim_num = 2;
    int64_t ss_in_dims[ss_dim_num] = {int64_t(COMPLEX) * batch, FFT_HALF(n)};
    status = mluOpSetTensorDescriptor_v2(ss_input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, ss_dim_num, ss_in_dims);
    CHECK_RETURN(api, status);
    int64_t ss_out_dims[ss_dim_num] = {int64_t(COMPLEX) * batch,
                                       (n - FFT_HALF(n))};
    status = mluOpSetTensorDescriptor_v2(ss_output_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, ss_dim_num, ss_out_dims);
    CHECK_RETURN(api, status);

    int dim1_begin = (n % 2) ? -1 : -2;
    int dim1_end = -FFT_HALF(n);
    int64_t begin[ss_dim_num] = {0, dim1_begin};
    int64_t end[ss_dim_num] = {int64_t(COMPLEX) * batch, dim1_end};
    int64_t stride[ss_dim_num] = {1, -1};

    void *ss_input_addr = fft_plan->matmul_addrs.input_transed_addr;
    void *ss_output_addr = fft_plan->matmul_addrs.input_reversed_addr;

    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_ss_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_ss_input_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(ss_input_desc, cnnl_ss_input_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_ss_output_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_ss_output_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(ss_output_desc, cnnl_ss_output_desc));
    CALL_CNNL(cnnlStridedSlice_v2(cnnl_handle, cnnl_ss_input_desc,
                                  ss_input_addr, begin, end, stride,
                                  cnnl_ss_output_desc, ss_output_addr));

    // reversed input imag part mul -1
    int64_t reversed_input_num = int64_t(batch) * (n - FFT_HALF(n));
    void *input_reversed_re_addr =
        (uint8_t *)fft_plan->matmul_addrs.input_reversed_addr;
    void *input_reversed_im_addr =
        (uint8_t *)fft_plan->matmul_addrs.input_reversed_addr +
        in_r_dtype_size * reversed_input_num;

    status = fftOptensor(handle, reversed_input_num, input_reversed_im_addr,
                         input_reversed_re_addr, input_reversed_im_addr, -1.0,
                         0.0, 0.0, in_r_dtype, CNNL_OP_TENSOR_ADD,
                         fft_plan->matmul_addrs.internal_workspace_addr,
                         fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);

    // conat: [a, b, c, d]    + [d, c, b] --> [a, b, c, d, d, c, b]
    // conat: [a, b, c, d, e] + [d, c, b] --> [a, b, c, d, e, d, c, b]
    VLOG(5) << "launch mluOpConcat for input";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        concat_output_desc;
    status = mluOpCreateTensorDescriptor(concat_output_desc.getAddress());
    CHECK_RETURN(api, status);

    const int concat_dim_num = 2;
    int64_t concat_out_dims[concat_dim_num] = {int64_t(COMPLEX) * batch, n};
    status = mluOpSetTensorDescriptor_v2(concat_output_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, concat_dim_num,
                                         concat_out_dims);
    CHECK_RETURN(api, status);

    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_concat_output_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_concat_output_desc.getAddress()));
    CALL_CNNL(
        mluOpConvertDescriptor(concat_output_desc, cnnl_concat_output_desc));
    const int concat_num = 2;
    const int concat_axis = -1;
    cnnlTensorDescriptor_t concat_in_descs[concat_num] = {cnnl_ss_input_desc,
                                                          cnnl_ss_output_desc};

    void *concat_in_addrs[concat_num] = {ss_input_addr, ss_output_addr};
    void *concat_out_addr = fft_plan->matmul_addrs.input_merged_addr;
    CALL_CNNL(cnnlConcat(cnnl_handle, concat_num, concat_axis, concat_in_descs,
                         concat_in_addrs,
                         fft_plan->matmul_addrs.internal_workspace_addr,
                         fft_plan->matmul_addrs.internal_workspace_size,
                         cnnl_concat_output_desc, concat_out_addr));
    VLOG(5) << "launch mluOpConcat end";
  }
  return status;
}

/* CNFFT_FUNC_MATMUL:
         -------------------------
         |      input_pad        |
         -------------------------
                    |
                    | input trans: batch * (n / 2 + 1) * 2 --> 2 * batch * (n /
   2 + 1)
                   \|/
         -------------------------
         |      input_re         |
         |      input_im         |
         -------------------------

   CNFFT_FUNC_COOLEY_TUKEY:
         -------------------------
         |    input_merged_re    |
         |    input_merged_im    |
         -------------------------
                    |
                    | input trans: 2 * batch * L * 2^m --> 2 * batch * 2^m * L
                   \|/
         -------------------------
         |       input_re        |
         |       input_im        |
         -------------------------
*/
static mluOpStatus_t transposeIRFFT1dPaddedInput(mluOpHandle_t handle,
                                                 mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into transposeIRFFT1dPaddedInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];

  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
    VLOG(5) << "launch mluOpTranspose for input COOLEY_TUKEY";
    int L = fft_plan->L;
    int m = (1 << fft_plan->m);

    // 2nd transpose: 2 * batch * L * 2^m --> 2 * batch * 2^m * L
    const int trans_dim_num = 3;
    int64_t trans_input_dims[trans_dim_num] = {int64_t(COMPLEX) * batch, L, m};
    int64_t trans_output_dims[trans_dim_num] = {int64_t(COMPLEX) * batch, m, L};
    int trans_permute[trans_dim_num] = {0, 2, 1};

    status =
        fftTranspose(handle, trans_dim_num, trans_input_dims, trans_output_dims,
                     trans_permute, fft_plan->matmul_addrs.input_merged_addr,
                     fft_plan->matmul_addrs.input_re_addr, in_r_dtype,
                     fft_plan->matmul_addrs.internal_workspace_addr,
                     fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);
  }
  return status;
}

/* CNFFT_FUNC_MATMUL:
         -------------------------
         |      input_re         |
         |      input_im         |
         -------------------------
                    |
                    | matmul
                   \|/
         -------------------------
         |    matmul_re_mul_re   |
         |    matmul_im_mul_im   |(reuse output_contiguous)
         -------------------------
                    |
                    | op_tensor
                   \|/
         -------------------------
         |   output_contiguous   |
         -------------------------

   CNFFT_FUNC_COOLEY_TUKEY:
         -------------------------
         |       input_re        |
         |       input_im        |
         -------------------------
                    |
                    | matmul
                    | optensor(re_mul_re - im_mul_im, re_mul_im + im_mul_re)
                   \|/
         -------------------------
         |     matmul_re_mul_re   | (matmul_re)
         |     matmul_re_mul_im   | (matmul_im)
         |     matmul_im_mul_re   |
         |     matmul_im_mul_im   |
         -------------------------
*/
static mluOpStatus_t computeIRFFT1dMatmulResult(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan,
                                                const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];

  if (fft_plan->fft_strategy == CNFFT_FUNC_MATMUL) {
    VLOG(5) << "into computeIRFFT1dMatmulResult CNFFT_FUNC_MATMUL";
    // input matmul dft
    status =
        fftMatMul(handle, batch, 2 * FFT_HALF(n), n,
                  fft_plan->matmul_addrs.input_pad_addr,
                  fft_plan->matmul_addrs.dft_matrix_addr,
                  fft_plan->matmul_addrs.output_contiguous_addr, false, true,
                  scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
                  fft_plan->matmul_addrs.internal_workspace_addr,
                  fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
    VLOG(5) << "into computeIRFFT1dMatmulResult CNFFT_FUNC_COOLEY_TUKEY";
    int L = fft_plan->L;
    int m = (1 << fft_plan->m);

    // input real matmul dft real
    status =
        fftMatMul(handle, batch * m, L, L, fft_plan->matmul_addrs.input_re_addr,
                  fft_plan->matmul_addrs.dft_re_matrix_addr,
                  fft_plan->matmul_addrs.matmul_re_mul_re_addr, false, true,
                  scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
                  fft_plan->matmul_addrs.internal_workspace_addr,
                  fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);

    // input imag matmul dft imag
    status =
        fftMatMul(handle, batch * m, L, L, fft_plan->matmul_addrs.input_im_addr,
                  fft_plan->matmul_addrs.dft_im_matrix_addr,
                  fft_plan->matmul_addrs.matmul_im_mul_im_addr, false, true,
                  scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
                  fft_plan->matmul_addrs.internal_workspace_addr,
                  fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);

    // input real matmul dft imag
    status =
        fftMatMul(handle, batch * m, L, L, fft_plan->matmul_addrs.input_re_addr,
                  fft_plan->matmul_addrs.dft_im_matrix_addr,
                  fft_plan->matmul_addrs.matmul_re_mul_im_addr, false, true,
                  scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
                  fft_plan->matmul_addrs.internal_workspace_addr,
                  fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);

    // input imag matmul dft real
    status =
        fftMatMul(handle, batch * m, L, L, fft_plan->matmul_addrs.input_im_addr,
                  fft_plan->matmul_addrs.dft_re_matrix_addr,
                  fft_plan->matmul_addrs.matmul_im_mul_re_addr, false, true,
                  scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
                  fft_plan->matmul_addrs.internal_workspace_addr,
                  fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    int L = fft_plan->L;
    int m = (1 << fft_plan->m);

    // W[2 * L, L] * in[batch * 2, L, 2^m] -> out[batch, 2, 2, L, 2^m]
    if (batch > std::numeric_limits<int>::max() / 2) {
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
    status = fftBatchMatMulBcast(
        handle, 2 * L, L, m, batch * 2,
        fft_plan->matmul_addrs.dft_re_matrix_addr,
        fft_plan->matmul_addrs.input_merged_addr,
        fft_plan->matmul_addrs.matmul_re_mul_re_addr, false, false,
        scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
        fft_plan->matmul_addrs.internal_workspace_addr,
        fft_plan->matmul_addrs.internal_workspace_size, api);
  }

  return status;
}

static mluOpStatus_t policyFunc(mluOpHandle_t handle, cnrtDim3_t *k_dim,
                                cnrtFunctionType_t *k_type) {
  *k_type = cnrtFuncTypeUnion1;
  k_dim->x = handle->core_num_per_cluster;
  k_dim->y = mluop::runtime::getClusterLimitCapability(handle);
  k_dim->z = 1;
  return MLUOP_STATUS_SUCCESS;
}

// only for CNFFT_FUNC_COOLEY_TUKEY and CNFFT_FUNC_STOCKHAM
// input    : matmul real result in matmul_re_mul_re_addr
//            matmul imag result in matmul_re_mul_im_addr
// workspace: internal_workspace_addr
// output   : output real result in output_contiguous_addr
mluOpStatus_t mergeIRFFT1dOutput(mluOpHandle_t handle, mluOpFFTPlan_t fft_plan,
                                 const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  VLOG(5) << "launch merge irfft1d output";
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
    int core_num = handle->core_num_per_cluster;
    cnrtFunctionType_t k_type = cnrtFuncTypeUnion1;
    int task_type = mluop::runtime::getJobLimitCapability(handle);
    int task_num = 1;

    switch (task_type) {
      default:
        task_num = core_num;
        break;
      case (int)cnrtFuncTypeUnion2:
        task_num = core_num * 2;
        break;
      case (int)cnrtFuncTypeUnion4:
        task_num = core_num * 4;
        break;
      case (int)cnrtFuncTypeUnion8:
        task_num = core_num * 8;
        break;
      case (int)cnrtFuncTypeUnion16:
        task_num = core_num * 16;
        break;
    }

    unsigned int dimx = task_num;
    cnrtDim3_t k_dim = {dimx, 1, 1};
    k_type = (cnrtFunctionType_t)dimx;
    CHECK_RETURN(api, kernelFFTCooleyTukey(k_dim, k_type, handle->queue,
                                           fft_plan, -1, IRFFT));
    // direction, -1 means invalid(only FFT_IFFT use)
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    cnrtDim3_t k_dim;
    cnrtFunctionType_t k_type;
    policyFunc(handle, &k_dim, &k_type);
    CHECK_RETURN(api, kernelFFTStockham(k_dim, k_type, handle->queue, fft_plan,
                                        -1, scale_factor, IRFFT));
    // direction, -1 means invalid(only FFT_IFFT use).
  }
  return status;
}

// input    : in output_contiguous_addr
// output   : in output
static mluOpStatus_t makeIRFFT1dContiguousOutput(mluOpHandle_t handle,
                                                 mluOpFFTPlan_t fft_plan,
                                                 void *output) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into makeIRFFT1dContiguousOutput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  if (!fft_plan->is_output_contiguous) {
    VLOG(5) << "launch copy with stride";
    mluOpDataType_t out_r_dtype = fft_plan->output_dtype;
    // create tensor desc
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        copy_src_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        copy_dst_desc;
    status = mluOpCreateTensorDescriptor(copy_src_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(copy_dst_desc.getAddress());
    CHECK_RETURN(api, status);

    // set up tensor desc
    const int OUT_DIM_NUM = 2;
    int64_t dims[OUT_DIM_NUM] = {fft_plan->batch, fft_plan->prime
                                                      ? fft_plan->onembed[0]
                                                      : fft_plan->n[0]};
    int64_t strides[OUT_DIM_NUM] = {fft_plan->odist, fft_plan->ostride};
    status = mluOpSetTensorDescriptor_v2(copy_src_desc, MLUOP_LAYOUT_ARRAY,
                                         out_r_dtype, OUT_DIM_NUM, dims);
    CHECK_RETURN(api, status);
    status =
        mluOpSetTensorDescriptorEx_v2(copy_dst_desc, MLUOP_LAYOUT_ARRAY,
                                      out_r_dtype, OUT_DIM_NUM, dims, strides);
    CHECK_RETURN(api, status);

    // copy
    void *copy_src_addr = fft_plan->prime
                              ? fft_plan->matmul_addrs.output_contiguous_addr
                              : fft_plan->mlu_addrs.output;
    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle
    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_copy_src_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_copy_src_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(copy_src_desc, cnnl_copy_src_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_copy_dst_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_copy_dst_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(copy_dst_desc, cnnl_copy_dst_desc));

    CALL_CNNL(cnnlCopy_v2(cnnl_handle, cnnl_copy_src_desc, copy_src_addr,
                          cnnl_copy_dst_desc, output, nullptr, 0));
  }
  return status;
}

mluOpStatus_t execIRFFT1d(mluOpHandle_t handle, const mluOpFFTPlan_t fft_plan,
                          const void *input, const float scale_factor,
                          void *workspace, void *output) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  std::string api = "[mluOpExecFFT]";

  if (fft_plan->prime) {
    configureIRFFT1dMatmulWorkspaceAddrs(handle, fft_plan, (void *)input,
                                         workspace, output);

    status = makeIRFFT1dContiguousInput(handle, fft_plan, input);
    CHECK_RETURN(api, status);

    status = padIRFFT1dContiguousInput(handle, fft_plan);
    CHECK_RETURN(api, status);

    status = mergeIRFFT1dInput(handle, fft_plan);
    CHECK_RETURN(api, status);

    status = transposeIRFFT1dPaddedInput(handle, fft_plan);
    CHECK_RETURN(api, status);

    status = computeIRFFT1dMatmulResult(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);

    status = mergeIRFFT1dOutput(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);

    status = makeIRFFT1dContiguousOutput(handle, fft_plan, output);
    CHECK_RETURN(api, status);
  } else {
    configureIRFFT1dWorkspaceAddrs(handle, fft_plan, (void *)input, workspace,
                                   output);
    status = makeIRFFT1dContiguousInput(handle, fft_plan, input);
    CHECK_RETURN(api, status);

    if (FFT_HALF(fft_plan->n[0]) > fft_plan->inembed[0]) {
      status = padIRFFT1dContiguousInput(handle, fft_plan);
      CHECK_RETURN(api, status);
      fft_plan->mlu_addrs.input = fft_plan->mlu_addrs.input_pad_addr;
    }

    cnrtFunctionType_t k_type = cnrtFuncTypeUnion1;
    cnrtDim3_t k_dim;
    k_dim.x = handle->core_num_per_cluster;
    k_dim.y = mluop::runtime::getClusterLimitCapability(handle);
    k_dim.z = 1;

    status = kernelFFT1dButterflyRowC2R(k_dim, k_type, handle->queue, fft_plan,
                                        FFT_IFFT);

    CHECK_RETURN(api, status);

    if (scale_factor != 1.0) {
      const float alpha = scale_factor;
      const float beta = 0.0;
      FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
          c_desc;
      status = mluOpCreateTensorDescriptor(c_desc.getAddress());
      CHECK_RETURN(api, status);
      const int OUT_DIM_NUM = 2;
      int64_t dims[OUT_DIM_NUM] = {fft_plan->batch, fft_plan->n[0]};
      status = mluOpSetTensorDescriptor_v2(c_desc, MLUOP_LAYOUT_ARRAY,
                                           fft_plan->output_dtype, OUT_DIM_NUM,
                                           dims);
      CHECK_RETURN(api, status);
      status = mluOpSetTensorDescriptorOnchipDataType(
          c_desc, fft_plan->execution_dtype);
      CHECK_RETURN(api, status);

      FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
      CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
      CALL_CNNL(
          mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

      FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
          cnnl_output_desc;
      CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_output_desc.getAddress()));
      CALL_CNNL(mluOpConvertDescriptor(c_desc, cnnl_output_desc));

      CALL_CNNL(cnnlTransform_v2(cnnl_handle, CNNL_POINTER_MODE_HOST, &alpha,
                                 cnnl_output_desc, fft_plan->mlu_addrs.output,
                                 &beta, cnnl_output_desc,
                                 fft_plan->mlu_addrs.output));
    }
    CHECK_RETURN(api, status);

    status = makeIRFFT1dContiguousOutput(handle, fft_plan, output);
    CHECK_RETURN(api, status);
  }
  return status;
}

static void configureIRFFT2dWorkspaceAddrs(mluOpHandle_t handle,
                                           mluOpFFTPlan_t fft_plan, void *input,
                                           void *workspace, void *output) {
  const std::string make_plan_api = "[configureFFT2dWorkspaceAddrs]";

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t out_c_dtype = fft_plan->output_dtype;

  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);
  size_t out_c_dtype_size = mluOpDataTypeBytes(out_c_dtype);

  int batch = fft_plan->batch;
  int n0_ori = fft_plan->n[0];
  int n1_ori = fft_plan->n[1];

  size_t offset = 0;
  if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    // rr ri ir ii
    size_t buffer_size = batch * in_c_dtype_size * n0_ori * n1_ori * 2;
    offset = 0;
    fft_plan->mlu_addrs.input = input;
    fft_plan->mlu_addrs.output = output;
    fft_plan->mlu_addrs.buffer_in = (uint8_t *)workspace + offset;
    offset += buffer_size;
    fft_plan->mlu_addrs.buffer_out = (uint8_t *)workspace + offset;
    offset += buffer_size;
  }

  if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    offset = 0;
    fft_plan->mlu_addrs.buffer_buf = (uint8_t *)workspace + offset;
    offset += batch * in_c_dtype_size * n0_ori * n1_ori * 2;

    if (fft_plan->is_input_contiguous &&
            fft_plan->inembed[0] <= fft_plan->n[0] &&
            fft_plan->inembed[1] <= fft_plan->n[1] / 2 + 1 ||
        fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
      fft_plan->mlu_addrs.input = input;
    } else {
      fft_plan->mlu_addrs.input = (uint8_t *)workspace + offset;
      offset += batch * in_c_dtype_size * n0_ori * n1_ori;
    }

    if (fft_plan->is_output_contiguous) {
      fft_plan->mlu_addrs.output = output;
    } else {
      fft_plan->mlu_addrs.output = (uint8_t *)workspace + offset;
      offset += batch * in_c_dtype_size * n0_ori * n1_ori;
    }

    fft_plan->mlu_addrs.buffer_out = (uint8_t *)workspace + offset;
    offset += batch * in_c_dtype_size * n0_ori * n1_ori;
  }

  if (fft_plan->n[0] > fft_plan->inembed[0] ||
      fft_plan->n[1] / 2 + 1 > fft_plan->inembed[1]) {
    fft_plan->mlu_addrs.input_pad_addr = (uint8_t *)workspace + offset;
  }
}

// in: [2][n0][2][n1][batch]
mluOpStatus_t computeFFT2dMatMulColumnC2R(mluOpHandle_t handle,
                                          mluOpFFTPlan_t fft_plan,
                                          const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int batch = fft_plan->batch;
  int n0 = fft_plan->n[0];
  int n1 = fft_plan->n[1];

  void *dft_matrix_addr = fft_plan->mlu_addrs.dft_matrix_2d;
  void *in_addr = fft_plan->mlu_addrs.input;
  void *out_addr = fft_plan->mlu_addrs.buffer_out;
  // void *out_addr = fft_plan->mlu_addrs.output;

  // out[n0 * 2][(n1/2+1)*2][batch] = W[n0 * 2][n0] * In[n0][(n1/2+1)*2][batch]
  const int m = n0 * 2, k = n0, n = (n1 / 2 + 1) * 2 * batch;

  CHECK_RETURN(
      api, fft2dMatMul(handle, m, k, n, 0, in_e_dtype, dft_matrix_addr, in_addr,
                       out_addr, fft_plan->matmul_addrs.internal_workspace_addr,
                       fft_plan->matmul_addrs.internal_workspace_size, api));

  cnrtDim3_t k_dim;
  cnrtFunctionType_t k_type;
  policyFunc(handle, &k_dim, &k_type);

  CHECK_RETURN(api, kernelFFTBatchConjMergeC2R(k_dim, k_type, handle->queue,
                                               fft_plan->mlu_addrs.buffer_in,
                                               fft_plan->mlu_addrs.buffer_out,
                                               (n1 / 2 + 1) * batch, n0,
                                               in_e_dtype));

  return status;
}

mluOpStatus_t computeFFT2dMatMulRowC2R(mluOpHandle_t handle,
                                       mluOpFFTPlan_t fft_plan,
                                       const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int batch = fft_plan->batch;
  int n0 = fft_plan->n[0];
  int n1 = fft_plan->n[1];

  void *dft_matrix_addr = fft_plan->mlu_addrs.dft_matrix;
  void *in_addr = fft_plan->mlu_addrs.buffer_in;
  void *out_addr = fft_plan->mlu_addrs.output;

  // out[n0][(n1/2+1)*2][batch] = W[(n1/2+1) * 2][n1] * In[n0][n1][batch]
  const int m = n1, k = (n1 / 2 + 1) * 2, n = batch;

  CHECK_RETURN(api, fft2dMatMul(handle, m, k, n, n0, in_e_dtype,
                                dft_matrix_addr, in_addr, out_addr,
                                fft_plan->matmul_addrs.internal_workspace_addr,
                                fft_plan->matmul_addrs.internal_workspace_size,
                                api));

  return status;
}

// input    : in input
// output   : in input_contiguous_addr
static mluOpStatus_t makeIRFFT2dContiguousInput(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan,
                                                const void *input,
                                                void *input_contiguous) {
  // return MLUOP_STATUS_SUCCESS;
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into makeIRFFT2dContiguousInput";
  auto status = MLUOP_STATUS_SUCCESS;
  if ((!fft_plan->is_input_contiguous ||
       (fft_plan->inembed[0] > fft_plan->n[0] ||
        fft_plan->inembed[1] > fft_plan->n[1] / 2 + 1)) &&
      fft_plan->fft_strategy != CNFFT_FUNC_MANY_DIST1_2D) {
    VLOG(5) << "launch mluOpContiguous for irfft2d input";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 3;
    int64_t dims[IN_DIM_NUM] = {
        fft_plan->batch, std::min(fft_plan->inembed[0], fft_plan->n[0]),
        std::min(FFT_HALF(fft_plan->n[1]), fft_plan->inembed[1])};
    // Add the implicit batch dimension without shifting the spatial strides.
    int64_t strides[IN_DIM_NUM] = {
        fft_plan->idist, fft_plan->in_stride[fft_plan->idim - 2],
        fft_plan->in_stride[fft_plan->idim - 1]};
    status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                           fft_plan->input_dtype, IN_DIM_NUM,
                                           dims, strides);
    CHECK_RETURN(api, status);

    status = mluOpContiguous(handle, input_desc, input, input_contiguous);
    CHECK_RETURN(api, status);
  }
  return status;
}

static mluOpStatus_t makeIRFFT2dContiguousOutput(mluOpHandle_t handle,
                                                 mluOpFFTPlan_t fft_plan,
                                                 void *output,
                                                 void *output_contiguous) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  if (!fft_plan->is_output_contiguous &&
      fft_plan->fft_strategy != CNFFT_FUNC_MANY_DIST1_2D) {
    VLOG(5) << "launch copy with stride";
    mluOpDataType_t out_c_dtype = fft_plan->output_dtype;
    // create tensor desc
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        copy_src_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        copy_dst_desc;
    status = mluOpCreateTensorDescriptor(copy_src_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(copy_dst_desc.getAddress());
    CHECK_RETURN(api, status);

    // set up tensor desc
    const int OUT_DIM_NUM = 3;
    int64_t dims[OUT_DIM_NUM] = {fft_plan->batch, fft_plan->n[0],
                                 fft_plan->n[1]};
    // Add the implicit batch dimension without shifting the spatial strides.
    int64_t strides[OUT_DIM_NUM] = {
        fft_plan->odist, fft_plan->out_stride[fft_plan->odim - 2],
        fft_plan->out_stride[fft_plan->odim - 1]};
    status = mluOpSetTensorDescriptor_v2(copy_src_desc, MLUOP_LAYOUT_ARRAY,
                                         out_c_dtype, OUT_DIM_NUM, dims);
    CHECK_RETURN(api, status);
    status =
        mluOpSetTensorDescriptorEx_v2(copy_dst_desc, MLUOP_LAYOUT_ARRAY,
                                      out_c_dtype, OUT_DIM_NUM, dims, strides);
    CHECK_RETURN(api, status);

    // void *copy_src_addr = fft_plan->matmul_addrs.output_contiguous_addr;
    void *copy_src_addr = output_contiguous;
    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle
    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_copy_src_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_copy_src_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(copy_src_desc, cnnl_copy_src_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_copy_dst_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_copy_dst_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(copy_dst_desc, cnnl_copy_dst_desc));

    CALL_CNNL(cnnlCopy_v2(cnnl_handle, cnnl_copy_src_desc, copy_src_addr,
                          cnnl_copy_dst_desc, output, nullptr, 0));
  }
  return status;
}

mluOpStatus_t execIRFFT2d(mluOpHandle_t handle, const mluOpFFTPlan_t fft_plan,
                          const void *input, const float scale_factor,
                          void *workspace, void *output) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  std::string api = "[mluOpExecFFT]";
  configureIRFFT2dWorkspaceAddrs(handle, fft_plan, (void *)input, workspace,
                                 output);
  if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    cnrtDim3_t k_dim;
    cnrtFunctionType_t k_type;
    policyFunc(handle, &k_dim, &k_type);
    uint64_t idist = 0, odist = 0;  // bytes
    mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
    mluOpDataType_t in_r_dtype = fft_plan->output_dtype;
    size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);
    size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
    // outplace
    idist = in_c_dtype_size * fft_plan->n[0] * (fft_plan->n[1] / 2 + 1);
    odist = in_r_dtype_size * fft_plan->n[0] * fft_plan->n[1];
    status = makeIRFFT2dContiguousInput(handle, fft_plan, input,
                                        fft_plan->mlu_addrs.input);
    CHECK_RETURN(api, status);

    if (fft_plan->n[0] > fft_plan->inembed[0] ||
        FFT_HALF(fft_plan->n[1]) > fft_plan->inembed[1]) {
      status = padIRFFT2dContiguousInput(handle, fft_plan);
      CHECK_RETURN(api, status);

      fft_plan->mlu_addrs.input = fft_plan->mlu_addrs.input_pad_addr;
    }

    if (fft_plan->n[0] == 1 || fft_plan->n[1] == 1) {
      if (fft_plan->n[0] == 1 && fft_plan->n[1] == 1) {
        FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
            input_desc;
        status = mluOpCreateTensorDescriptor(input_desc.getAddress());
        CHECK_RETURN(api, status);

        const int IN_DIM_NUM = 2;
        int64_t dims[IN_DIM_NUM] = {
            fft_plan->batch * fft_plan->n[0] * fft_plan->n[1], 1};
        int64_t strides[IN_DIM_NUM] = {2, 1};
        status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                               MLUOP_DTYPE_FLOAT, IN_DIM_NUM,
                                               dims, strides);
        CHECK_RETURN(api, status);

        status = mluOpContiguous(handle, input_desc, fft_plan->mlu_addrs.input,
                                 fft_plan->mlu_addrs.output);
        CHECK_RETURN(api, status);

      } else if (fft_plan->n[0] != 1 && fft_plan->n[1] == 1) {
        for (int batch_id = 0; batch_id < fft_plan->batch; batch_id++) {
          status = kernelIRFFT2dButterflyColumn(k_dim, k_type, handle->queue,
                                                fft_plan, FFT_IFFT);

          CHECK_RETURN(api, status);

          fft_plan->mlu_addrs.input =
              (void *)((uint64_t)(fft_plan->mlu_addrs.input) + idist);
          fft_plan->mlu_addrs.buffer_out =
              (void *)((uint64_t)(fft_plan->mlu_addrs.buffer_out) + idist);
        }
        fft_plan->mlu_addrs.input =
            (void *)((uint64_t)(fft_plan->mlu_addrs.input) -
                     fft_plan->batch * idist);
        fft_plan->mlu_addrs.buffer_out =
            (void *)((uint64_t)(fft_plan->mlu_addrs.buffer_out) -
                     fft_plan->batch * idist);

        FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
            input_desc;
        status = mluOpCreateTensorDescriptor(input_desc.getAddress());
        CHECK_RETURN(api, status);

        const int IN_DIM_NUM = 2;
        int64_t dims[IN_DIM_NUM] = {
            fft_plan->batch * fft_plan->n[0] * fft_plan->n[1], 1};
        int64_t strides[IN_DIM_NUM] = {2, 1};
        status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                               MLUOP_DTYPE_FLOAT, IN_DIM_NUM,
                                               dims, strides);
        CHECK_RETURN(api, status);

        status =
            mluOpContiguous(handle, input_desc, fft_plan->mlu_addrs.buffer_out,
                            fft_plan->mlu_addrs.output);
        CHECK_RETURN(api, status);

      } else {
        for (int batch_id = 0; batch_id < fft_plan->batch; batch_id++) {
          status = kernelIRFFT2dButterflyRow(k_dim, k_type, handle->queue,
                                             fft_plan, FFT_IFFT);

          CHECK_RETURN(api, status);

          fft_plan->mlu_addrs.input =
              (void *)((uint64_t)(fft_plan->mlu_addrs.input) + idist);
          fft_plan->mlu_addrs.output =
              (void *)((uint64_t)(fft_plan->mlu_addrs.output) + odist);
        }
        fft_plan->mlu_addrs.input =
            (void *)((uint64_t)(fft_plan->mlu_addrs.input) -
                     fft_plan->batch * idist);
        fft_plan->mlu_addrs.output =
            (void *)((uint64_t)(fft_plan->mlu_addrs.output) -
                     fft_plan->batch * odist);
      }
    } else {
      for (int batch_id = 0; batch_id < fft_plan->batch; batch_id++) {
        status = kernelIRFFT2dButterflyColumn(k_dim, k_type, handle->queue,
                                              fft_plan, FFT_IFFT);

        CHECK_RETURN(api, status);
        status = kernelIRFFT2dButterflyRowBuffer(k_dim, k_type, handle->queue,
                                                 fft_plan, FFT_IFFT);
        CHECK_RETURN(api, status);

        fft_plan->mlu_addrs.input =
            (void *)((uint64_t)(fft_plan->mlu_addrs.input) + idist);
        fft_plan->mlu_addrs.buffer_out =
            (void *)((uint64_t)(fft_plan->mlu_addrs.buffer_out) + idist);
        fft_plan->mlu_addrs.output =
            (void *)((uint64_t)(fft_plan->mlu_addrs.output) + odist);
      }
      fft_plan->mlu_addrs.input =
          (void *)((uint64_t)(fft_plan->mlu_addrs.input) -
                   fft_plan->batch * idist);
      fft_plan->mlu_addrs.buffer_out =
          (void *)((uint64_t)(fft_plan->mlu_addrs.buffer_out) -
                   fft_plan->batch * idist);
      fft_plan->mlu_addrs.output =
          (void *)((uint64_t)(fft_plan->mlu_addrs.output) -
                   fft_plan->batch * odist);
    }
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    status = computeFFT2dMatMulColumnC2R(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);

    status = computeFFT2dMatMulRowC2R(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);
  }

  if (scale_factor != 1.0) {
    const float alpha[2] = {scale_factor, 0.0};
    const float beta[2] = {0.0, 0.0};
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        c_desc;
    status = mluOpCreateTensorDescriptor(c_desc.getAddress());
    CHECK_RETURN(api, status);
    const int OUT_DIM_NUM = 3;
    int64_t dims[OUT_DIM_NUM] = {fft_plan->batch, fft_plan->n[0],
                                 fft_plan->n[1]};
    status = mluOpSetTensorDescriptor_v2(
        c_desc, MLUOP_LAYOUT_ARRAY, fft_plan->output_dtype, OUT_DIM_NUM, dims);
    CHECK_RETURN(api, status);
    status = mluOpSetTensorDescriptorOnchipDataType(c_desc,
                                                    fft_plan->execution_dtype);
    CHECK_RETURN(api, status);

    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_output_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_output_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(c_desc, cnnl_output_desc));

    CALL_CNNL(cnnlTransform_v2(cnnl_handle, CNNL_POINTER_MODE_HOST, &alpha,
                               cnnl_output_desc, fft_plan->mlu_addrs.output,
                               &beta, cnnl_output_desc,
                               fft_plan->mlu_addrs.output));
  }
  CHECK_RETURN(api, status);

  if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    status = makeIRFFT2dContiguousOutput(handle, fft_plan, output,
                                         fft_plan->mlu_addrs.output);
    CHECK_RETURN(api, status);
  }
  return status;
}
