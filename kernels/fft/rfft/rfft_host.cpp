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

#include "kernels/fft/rfft/rfft.h"
#include <algorithm>
#include <string>

/*
 * Compute reserve-space and workspace sizes for matmul-based R2C1D.
 */
mluOpStatus_t computeR2C1DMatmulResourceSize(mluOpHandle_t handle,
                                             mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpMakeFFTPlanMany]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  // getFFTStrategy has finalized the strategy and optimization parameters.

  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];
  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Input  : [batch, n]
      // Matmul Matrix : [(n / 2 + 1), 2, n]
      // Matmul Result : [batch, (n / 2 + 1), 2]
      int dim0 = FFT_HALF(n);
      int dim1 = COMPLEX;  // complex
      int dim2 = n;
      int dft_mat_num = dim0 * dim1 * dim2;

      // reservespace size allocation
      fft_plan->reservespace_size = 0;
      fft_plan->reservespace_size += dft_mat_num * in_r_dtype_size;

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
      size_t input_size = in_r_dtype_size * fft_plan->inum;
      fft_plan->workspace_size +=
          fft_plan->is_input_contiguous ? 0 : input_size;

      // input pad
      bool need_pad = (fft_plan->inembed[0] != n);
      int64_t padded_input_num = int64_t(batch) * n;
      size_t padded_input_size = in_r_dtype_size * padded_input_num;
      fft_plan->workspace_size += need_pad ? padded_input_size : 0;

      // matmul workspace
      size_t matmul_workspace_size = 0;
      status = fftGetMatMulWorkspaceSize(
          handle, matmul_workspace_size, batch, dim2, dim0 * dim1, false, true,
          in_e_dtype, in_e_dtype, in_r_dtype, api);
      CHECK_RETURN(api, status);
      fft_plan->matmul_addrs.internal_workspace_size =
          std::max(fft_plan->matmul_addrs.internal_workspace_size,
                   matmul_workspace_size);

      // output contiguous
      int64_t padded_output_num = int64_t(batch) * FFT_HALF(n);
      size_t padded_output_size =
          mluOpDataTypeBytes(fft_plan->output_dtype) * padded_output_num;
      fft_plan->workspace_size +=
          fft_plan->is_output_contiguous ? 0 : padded_output_size;

      VLOG(5) << "internal workspace size: "
              << fft_plan->matmul_addrs.internal_workspace_size;
      VLOG(5) << "total workspace size: " << fft_plan->workspace_size;
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY:
    case CNFFT_FUNC_STOCKHAM: {
      int L = fft_plan->L;
      int m = (1 << fft_plan->m);
      // Matmul Input  : [batch, 2^m, L]
      // Matmul Matrix : 2 * [L, L]
      // Matmul Result : 2 * [batch, 2^m, L]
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
                    | input trans: batch * L * 2^m --> batch * 2^m * L
                   \|/
         -------------------------
         |    input_transed      |
         -------------------------
                    |
                    | matmul
                   \|/
         -------------------------
         |     matmul_re_mul_re   |
         |     matmul_re_mul_im   |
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
      size_t input_size = in_r_dtype_size * fft_plan->inum;
      fft_plan->workspace_size +=
          fft_plan->is_input_contiguous ? 0 : input_size;

      // input pad
      bool need_pad = (fft_plan->inembed[0] != n);
      int64_t padded_input_num = int64_t(batch) * n;
      size_t padded_input_size = in_r_dtype_size * padded_input_num;
      fft_plan->workspace_size += need_pad ? padded_input_size : 0;

      // input trans
      size_t transed_input_size = padded_input_size;
      fft_plan->workspace_size += transed_input_size;
      // input trans workspace: batch * L * 2^m --> batch * 2^m * L
      const int trans_dim_num = 3;
      int64_t trans_input_dims[trans_dim_num] = {batch, L, m};
      int trans_permute[trans_dim_num] = {0, 2, 1};
      size_t trans_workspace_size = 0;
      status = fftGetTransposeWorkspaceSize(handle, trans_workspace_size,
                                            trans_dim_num, trans_input_dims,
                                            trans_permute, in_r_dtype, api);
      CHECK_RETURN(api, status);
      fft_plan->matmul_addrs.internal_workspace_size = std::max(
          fft_plan->matmul_addrs.internal_workspace_size, trans_workspace_size);

      // matmul output
      int matmul_times = COMPLEX;  // real and imag
      int64_t per_matmul_output_num = int64_t(batch) * n;
      size_t matmul_output_size =
          matmul_times * in_r_dtype_size * per_matmul_output_num;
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
        status = fftGetBatchMatMulBcastWorkspaceSize(
            handle, matmul_workspace_size,
            2 * stockhamRFFTDataRowNum(L, fft_plan->L_sub), L, m, batch, false,
            false, in_e_dtype, in_e_dtype, in_r_dtype, api);
        CHECK_RETURN(api, status);
        fft_plan->matmul_addrs.internal_workspace_size =
            std::max(fft_plan->matmul_addrs.internal_workspace_size,
                     matmul_workspace_size);
      }

      // output merge workspace
      size_t merge_workspace_size = matmul_output_size;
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

static void configureRFFT1dMatmulReserveAddrs(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan) {
  size_t dft_mat_size = 0;
  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
  int n = fft_plan->n[0];

  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Matrix : [(n / 2 + 1), 2, n]
      int dim0 = FFT_HALF(n);
      int dim1 = COMPLEX;
      int dim2 = n;
      dft_mat_size = dim0 * dim1 * dim2 * in_r_dtype_size;
      fft_plan->matmul_addrs.dft_matrix_addr = fft_plan->reservespace_addr;
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY:
    case CNFFT_FUNC_STOCKHAM: {
      // Matmul Matrix : 2 * [L, L]
      int L = fft_plan->L;
      int dft_mat_times = COMPLEX;
      size_t per_dft_mat_size = L * L * in_r_dtype_size;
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

static void configureRFFT1dWorkspaceAddrs(mluOpHandle_t handle,
                                          mluOpFFTPlan_t fft_plan, void *input,
                                          void *workspace, void *output) {
  VLOG(5) << "Into configure FFT1d Workspace Addrs";
  const std::string make_plan_api = "[configureFFT1dWorkspaceAddrs]";
  size_t workspace_size = 0;
  size_t reservespace_size = 0;

  mluOpDataType_t out_c_dtype = fft_plan->output_dtype;

  size_t out_c_dtype_size = mluOpDataTypeBytes(out_c_dtype);

  int batch = fft_plan->batch;
  int nfft = fft_plan->n[0];

  size_t buffer_size = batch * out_c_dtype_size * nfft;

  size_t offset = 0;
  fft_plan->mlu_addrs.buffer_buf = (uint8_t *)workspace + offset;
  offset += buffer_size * 2;

  if (fft_plan->is_input_contiguous && fft_plan->inembed[0] <= fft_plan->n[0]) {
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
  if (fft_plan->n[0] > fft_plan->inembed[0]) {
    fft_plan->mlu_addrs.input_pad_addr = (uint8_t *)workspace + offset;
  }
}

static void configureRFFT2dWorkspaceAddrs(mluOpHandle_t handle,
                                          mluOpFFTPlan_t fft_plan, void *input,
                                          void *workspace, void *output) {
  const std::string make_plan_api = "[configureFFT2dWorkspaceAddrs]";

  mluOpDataType_t out_c_dtype = fft_plan->output_dtype;

  size_t out_c_dtype_size = mluOpDataTypeBytes(out_c_dtype);

  int batch = fft_plan->batch;
  int n0_ori = fft_plan->n[0];
  int n1_ori = fft_plan->n[1];

  size_t offset = 0;
  if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    // rr ri ir ii
    size_t buffer_size = batch * out_c_dtype_size * n0_ori * n1_ori * 2;
    fft_plan->mlu_addrs.input = input;
    fft_plan->mlu_addrs.output = output;
    fft_plan->mlu_addrs.buffer_in = (uint8_t *)workspace + offset;
    offset += buffer_size;
    fft_plan->mlu_addrs.buffer_out = (uint8_t *)workspace + offset;
    offset += buffer_size;
  }

  if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    fft_plan->mlu_addrs.buffer_buf = (uint8_t *)workspace + offset;
    offset += batch * out_c_dtype_size * n0_ori * n1_ori * 2;

    if ((fft_plan->is_input_contiguous &&
         fft_plan->inembed[0] <= fft_plan->n[0] &&
         fft_plan->inembed[1] <= fft_plan->n[1])) {
      fft_plan->mlu_addrs.input = input;
    } else {
      fft_plan->mlu_addrs.input = (uint8_t *)workspace + offset;
      offset += batch * out_c_dtype_size * n0_ori * n1_ori;
    }

    if (fft_plan->is_output_contiguous) {
      fft_plan->mlu_addrs.output = output;
    } else {
      fft_plan->mlu_addrs.output = (uint8_t *)workspace + offset;
      offset += batch * out_c_dtype_size * n0_ori * n1_ori;
    }
  }

  if (fft_plan->n[0] > fft_plan->inembed[0] ||
      fft_plan->n[1] > fft_plan->inembed[1]) {
    fft_plan->mlu_addrs.input_pad_addr = (uint8_t *)workspace + offset;
  }
}

mluOpStatus_t setRFFT1dReserveArea(mluOpHandle_t handle,
                                   mluOpFFTPlan_t fft_plan,
                                   const std::string api) {
  VLOG(5) << "setRFFT1dReserveArea";
  if (fft_plan->prime) {
    configureRFFT1dMatmulReserveAddrs(handle, fft_plan);

    // Preserve reserve-area validation; matrix generation runs during ExecFFT.
    if (fft_plan->fft_strategy != CNFFT_FUNC_MATMUL &&
        fft_plan->fft_strategy != CNFFT_FUNC_COOLEY_TUKEY &&
        fft_plan->fft_strategy != CNFFT_FUNC_STOCKHAM) {
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
  } else {
    mluOpDataType_t out_c_dtype = fft_plan->output_dtype;
    size_t out_c_dtype_size = mluOpDataTypeBytes(out_c_dtype);

    int nfft = fft_plan->n[0];
    size_t twiddles_size = out_c_dtype_size * nfft * 2;

    size_t factors_size = FFT_MAXFACTORS * sizeof(int);  // bytes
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

static void configureRFFT1dMatmulWorkspaceAddrs(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan,
                                                void *input, void *workspace,
                                                void *output) {
  VLOG(5) << "Into configure RFFT1d Matmul Workspace Addrs";
  size_t workspace_cur_offset = 0;
  size_t workspace_cur_offset_to_end = 0;
  size_t workspace_total_size = fft_plan->workspace_size;
  void *workspace_end = (uint8_t *)workspace + workspace_total_size;

  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];

  // input contiguous
  size_t input_size = in_r_dtype_size * fft_plan->inum;
  if (!fft_plan->is_input_contiguous) {
    fft_plan->matmul_addrs.input_contiguous_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += input_size;
  } else {
    fft_plan->matmul_addrs.input_contiguous_addr = input;
  }

  // input pad
  bool need_pad = (fft_plan->inembed[0] != n);
  int64_t padded_input_num = int64_t(batch) * n;
  size_t padded_input_size = in_r_dtype_size * padded_input_num;
  if (need_pad) {
    fft_plan->matmul_addrs.input_pad_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += padded_input_size;
  } else {
    fft_plan->matmul_addrs.input_pad_addr =
        fft_plan->matmul_addrs.input_contiguous_addr;
  }

  // input trans
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY ||
      fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    fft_plan->matmul_addrs.input_transed_addr =
        (uint8_t *)workspace + workspace_cur_offset;
    workspace_cur_offset += padded_input_size;
  } else {
    fft_plan->matmul_addrs.input_transed_addr =
        fft_plan->matmul_addrs.input_pad_addr;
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
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY ||
      fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    int64_t per_matmul_output_num = int64_t(batch) * n;
    size_t per_matmul_output_size = in_r_dtype_size * per_matmul_output_num;
    workspace_cur_offset_to_end += per_matmul_output_size;
    fft_plan->matmul_addrs.matmul_re_mul_im_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
    workspace_cur_offset_to_end += per_matmul_output_size;
    fft_plan->matmul_addrs.matmul_re_mul_re_addr =
        (uint8_t *)workspace_end - workspace_cur_offset_to_end;
  } else {
    fft_plan->matmul_addrs.matmul_re_mul_im_addr = nullptr;
    fft_plan->matmul_addrs.matmul_re_mul_re_addr = nullptr;
  }
}

// input    : in input
// output   : in input_contiguous_addr
static mluOpStatus_t makeRFFT1dContiguousInput(mluOpHandle_t handle,
                                               mluOpFFTPlan_t fft_plan,
                                               const void *input) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into makeRFFT1dContiguousInput";
  auto status = MLUOP_STATUS_SUCCESS;
  if (!fft_plan->is_input_contiguous ||
      (!fft_plan->prime && fft_plan->inembed[0] > fft_plan->n[0])) {
    VLOG(5) << "launch mluOpContiguous";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 2;
    if (fft_plan->prime) {
      int64_t dims[IN_DIM_NUM] = {fft_plan->batch, fft_plan->inembed[0]};
      int64_t strides[IN_DIM_NUM] = {fft_plan->idist, fft_plan->istride};
      status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                             fft_plan->input_dtype, IN_DIM_NUM,
                                             dims, strides);
      CHECK_RETURN(api, status);

      status = mluOpContiguous(handle, input_desc, input,
                               fft_plan->matmul_addrs.input_contiguous_addr);
      CHECK_RETURN(api, status);

    } else {
      int64_t dims[IN_DIM_NUM] = {
          fft_plan->batch, std::min(fft_plan->inembed[0], fft_plan->n[0])};
      int64_t strides[IN_DIM_NUM] = {fft_plan->idist, fft_plan->istride};
      status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                             fft_plan->input_dtype, IN_DIM_NUM,
                                             dims, strides);
      CHECK_RETURN(api, status);

      status =
          mluOpContiguous(handle, input_desc, input, fft_plan->mlu_addrs.input);
      CHECK_RETURN(api, status);
    }
  }
  return status;
}

// input    : in input_contiguous_addr
// output   : in input_pad_addr
static mluOpStatus_t padRFFT1dContiguousInput(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into padRFFT1dContiguousInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];
  bool need_pad = (fft_plan->inembed[0] != n);
  if (need_pad) {
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        padded_input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(padded_input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 2;
    int64_t dims[IN_DIM_NUM] = {batch, fft_plan->inembed[0]};
    status = mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, dims);
    CHECK_RETURN(api, status);

    int64_t padded_dims[IN_DIM_NUM] = {batch, n};
    status = mluOpSetTensorDescriptor_v2(padded_input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, padded_dims);
    CHECK_RETURN(api, status);

    const int pad_dim_num = 4;
    int paddings[pad_dim_num] = {0, 0, 0, n - fft_plan->inembed[0]};
    uint64_t padding_value = 0x00000000;
    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(input_desc, cnnl_input_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_padded_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_padded_input_desc.getAddress()));
    CALL_CNNL(
        mluOpConvertDescriptor(padded_input_desc, cnnl_padded_input_desc));
    CALL_CNNL(cnnlPad(cnnl_handle, cnnl_input_desc,
                      (fft_plan->prime)
                          ? fft_plan->matmul_addrs.input_contiguous_addr
                          : fft_plan->mlu_addrs.input,
                      paddings, &padding_value, cnnl_padded_input_desc,
                      (fft_plan->prime) ? fft_plan->matmul_addrs.input_pad_addr
                                        : fft_plan->mlu_addrs.input_pad_addr));
  }
  return status;
}

static mluOpStatus_t padRFFT2dContiguousInput(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into padRFFT2dContiguousInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  int batch = fft_plan->batch;
  int n0 = fft_plan->n[0];
  int n1 = fft_plan->n[1];
  bool need_pad = fft_plan->inembed[0] != n0 || fft_plan->inembed[1] != n1;
  if (need_pad) {
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        padded_input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);
    status = mluOpCreateTensorDescriptor(padded_input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 3;
    int64_t dims[IN_DIM_NUM] = {batch, std::min(n0, fft_plan->inembed[0]),
                                std::min(n1, fft_plan->inembed[1])};
    status = mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, dims);
    CHECK_RETURN(api, status);

    int64_t padded_dims[IN_DIM_NUM] = {batch, n0, n1};
    status = mluOpSetTensorDescriptor_v2(padded_input_desc, MLUOP_LAYOUT_ARRAY,
                                         in_r_dtype, IN_DIM_NUM, padded_dims);
    CHECK_RETURN(api, status);

    const int pad_dim_num = 6;
    int paddings[pad_dim_num] = {0, 0,
                                 0, std::max((n0 - fft_plan->inembed[0]), 0),
                                 0, std::max((n1 - fft_plan->inembed[1]), 0)};
    uint64_t padding_value = 0x00000000;
    FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
    CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
    CALL_CNNL(
        mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

    // convert to cnnl_tensor_descriptor
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
    CALL_CNNL(mluOpConvertDescriptor(input_desc, cnnl_input_desc));
    FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
        cnnl_padded_input_desc;
    CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_padded_input_desc.getAddress()));
    CALL_CNNL(
        mluOpConvertDescriptor(padded_input_desc, cnnl_padded_input_desc));
    CALL_CNNL(cnnlPad(cnnl_handle, cnnl_input_desc,
                      fft_plan->mlu_addrs.input,
                      paddings, &padding_value, cnnl_padded_input_desc,
                      fft_plan->mlu_addrs.input_pad_addr));
  }
  return status;
}

// only for CNFFT_FUNC_COOLEY_TUKEY
// batch * L * 2^m --> batch * 2^m * L
// input    : in input_pad_addr
// output   : in input_transed_addr
static mluOpStatus_t transposeRFFT1dPaddedInput(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into transposeRFFT1dPaddedInput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
    VLOG(5) << "launch mluOpTranspose";

    mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
    int batch = fft_plan->batch;
    int L = fft_plan->L;
    int m = (1 << fft_plan->m);

    const int trans_dim_num = 3;
    int64_t trans_input_dims[trans_dim_num] = {batch, L, m};
    int64_t trans_output_dims[trans_dim_num] = {batch, m, L};
    int trans_permute[trans_dim_num] = {0, 2, 1};

    status =
        fftTranspose(handle, trans_dim_num, trans_input_dims, trans_output_dims,
                     trans_permute, fft_plan->matmul_addrs.input_pad_addr,
                     fft_plan->matmul_addrs.input_transed_addr, in_r_dtype,
                     fft_plan->matmul_addrs.internal_workspace_addr,
                     fft_plan->matmul_addrs.internal_workspace_size, api);
  }
  return status;
}

// CNFFT_FUNC_MATMUL
// input    : in input_pad_addr
// output   : in output_contiguous_addr
// CNFFT_FUNC_COOLEY_TUKEY
// input    : in input_transed_addr
// output   : input real matmul dft real result in matmul_re_mul_re_addr
//            input real matmul dft imag result in matmul_re_mul_im_addr
static mluOpStatus_t computeRFFT1dMatmulResult(mluOpHandle_t handle,
                                               mluOpFFTPlan_t fft_plan,
                                               const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int batch = fft_plan->batch;
  int n = fft_plan->n[0];

  if (fft_plan->fft_strategy == CNFFT_FUNC_MATMUL) {
    VLOG(5) << "into CNFFT_FUNC_MATMUL";
    status =
        fftMatMul(handle, batch, n, FFT_HALF(n) * COMPLEX,
                  fft_plan->matmul_addrs.input_pad_addr,
                  fft_plan->matmul_addrs.dft_matrix_addr,
                  fft_plan->matmul_addrs.output_contiguous_addr, false, true,
                  scale_factor, 0.0, in_e_dtype, in_e_dtype, in_r_dtype,
                  fft_plan->matmul_addrs.internal_workspace_addr,
                  fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
    VLOG(5) << "into CNFFT_FUNC_COOLEY_TUKEY";
    int L = fft_plan->L;
    int m = (1 << fft_plan->m);
    // input real matmul dft real
    status = fftMatMul(
        handle, batch * m, L, L, fft_plan->matmul_addrs.input_transed_addr,
        fft_plan->matmul_addrs.dft_re_matrix_addr,
        fft_plan->matmul_addrs.matmul_re_mul_re_addr, false, true, scale_factor,
        0.0, in_e_dtype, in_e_dtype, in_r_dtype,
        fft_plan->matmul_addrs.internal_workspace_addr,
        fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);

    // input re matmul dft imag
    status = fftMatMul(
        handle, batch * m, L, L, fft_plan->matmul_addrs.input_transed_addr,
        fft_plan->matmul_addrs.dft_im_matrix_addr,
        fft_plan->matmul_addrs.matmul_re_mul_im_addr, false, true, scale_factor,
        0.0, in_e_dtype, in_e_dtype, in_r_dtype,
        fft_plan->matmul_addrs.internal_workspace_addr,
        fft_plan->matmul_addrs.internal_workspace_size, api);
    CHECK_RETURN(api, status);
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    VLOG(5) << "into CNFFT_FUNC_STOCKHAM";
    int L = fft_plan->L;
    int m = (1 << fft_plan->m);

    // origin: in_trans[batch, 2^m, L] * W_real[L, L] -> IN_real[batch, 2^m, L]
    //         in_trans[batch, 2^m, L] * W_imag[L, L] -> IN_imag[batch, 2^m, L]
    // update: W[c*L, L] * in[batch, L, 2^m] -> out[batch, c*L, 2^m]
    status = fftBatchMatMulBcast(
        handle, 2 * stockhamRFFTDataRowNum(L, fft_plan->L_sub), L, m, batch,
        fft_plan->matmul_addrs.dft_re_matrix_addr,
        fft_plan->matmul_addrs.input_pad_addr,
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
// input    : input real matmul dft real result in matmul_re_mul_re_addr
//            input real matmul dft imag result in matmul_re_mul_im_addr
// output   : output complex result in output_contiguous_addr
static mluOpStatus_t mergeRFFT1dOutput(mluOpHandle_t handle,
                                       mluOpFFTPlan_t fft_plan,
                                       const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY) {
    VLOG(5) << "launch merge rfft1d output";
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
                                           fft_plan, -1, RFFT));
    // direction, -1 means invalid(only FFT_IFFT use)
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_STOCKHAM) {
    VLOG(5) << "launch mrege four-step rfft1d output";
    cnrtDim3_t k_dim;
    cnrtFunctionType_t k_type;
    policyFunc(handle, &k_dim, &k_type);
    CHECK_RETURN(api, kernelFFTStockham(k_dim, k_type, handle->queue, fft_plan,
                                        -1, scale_factor, RFFT));
    // direction, -1 means invalid(only FFT_IFFT use).
  }
  return status;
}

// input    : in output_contiguous_addr
// output   : in output
static mluOpStatus_t makeRFFT1dContiguousOutput(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan,
                                                void *output) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into makeRFFT1dContiguousOutput";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  if (!fft_plan->is_output_contiguous) {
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
    const int OUT_DIM_NUM = 2;
    int64_t dims[OUT_DIM_NUM] = {
        fft_plan->batch,
        (fft_plan->prime) ? fft_plan->onembed[0] : (fft_plan->n[0] / 2 + 1)};
    int64_t strides[OUT_DIM_NUM] = {fft_plan->odist, fft_plan->ostride};
    status = mluOpSetTensorDescriptor_v2(copy_src_desc, MLUOP_LAYOUT_ARRAY,
                                         out_c_dtype, OUT_DIM_NUM, dims);
    CHECK_RETURN(api, status);
    status =
        mluOpSetTensorDescriptorEx_v2(copy_dst_desc, MLUOP_LAYOUT_ARRAY,
                                      out_c_dtype, OUT_DIM_NUM, dims, strides);
    CHECK_RETURN(api, status);

    // copy
    void *copy_src_addr = (fft_plan->prime)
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

// input    : in input
// output   : in input_contiguous_addr
static mluOpStatus_t makeRFFT2dContiguousInput(mluOpHandle_t handle,
                                               mluOpFFTPlan_t fft_plan,
                                               const void *input) {
  std::string api = "[mluOpExecFFT]";
  VLOG(5) << "into makeIRFFT2dContiguousInput";
  auto status = MLUOP_STATUS_SUCCESS;
  if ((!fft_plan->is_input_contiguous ||
       (fft_plan->inembed[0] > fft_plan->n[0] ||
        fft_plan->inembed[1] > fft_plan->n[1])) &&
      fft_plan->fft_strategy != CNFFT_FUNC_MANY_DIST1_2D) {
    VLOG(5) << "launch mluOpContiguous for rfft2d input";
    FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
        input_desc;
    status = mluOpCreateTensorDescriptor(input_desc.getAddress());
    CHECK_RETURN(api, status);

    const int IN_DIM_NUM = 3;
    int64_t dims[IN_DIM_NUM] = {
        fft_plan->batch,
        fft_plan->n[0] > fft_plan->inembed[0] ? fft_plan->inembed[0]
                                              : fft_plan->n[0],
        fft_plan->n[1] > fft_plan->inembed[1] ? fft_plan->inembed[1]
                                              : fft_plan->n[1]};
    // Add the implicit batch dimension without shifting the spatial strides.
    int64_t strides[IN_DIM_NUM] = {
        fft_plan->idist, fft_plan->in_stride[fft_plan->idim - 2],
        fft_plan->in_stride[fft_plan->idim - 1]};
    status = mluOpSetTensorDescriptorEx_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                           fft_plan->input_dtype, IN_DIM_NUM,
                                           dims, strides);
    CHECK_RETURN(api, status);

    status =
        mluOpContiguous(handle, input_desc, input, fft_plan->mlu_addrs.input);
    CHECK_RETURN(api, status);
  }
  return status;
}

static mluOpStatus_t makeRFFT2dContiguousOutput(mluOpHandle_t handle,
                                                mluOpFFTPlan_t fft_plan,
                                                void *output) {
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
                                 fft_plan->n[1] / 2 + 1};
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

    void *copy_src_addr = fft_plan->mlu_addrs.output;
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

mluOpStatus_t execRFFT1d(mluOpHandle_t handle, const mluOpFFTPlan_t fft_plan,
                         const void *input, const float scale_factor,
                         void *workspace, void *output) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  std::string api = "[mluOpExecFFT]";
  if (fft_plan->prime) {
    configureRFFT1dMatmulWorkspaceAddrs(handle, fft_plan, (void *)input,
                                        workspace, output);

    status = makeRFFT1dContiguousInput(handle, fft_plan, input);
    CHECK_RETURN(api, status);

    status = padRFFT1dContiguousInput(handle, fft_plan);
    CHECK_RETURN(api, status);

    status = transposeRFFT1dPaddedInput(handle, fft_plan);
    CHECK_RETURN(api, status);

    status = computeRFFT1dMatmulResult(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);

    status = mergeRFFT1dOutput(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);

    status = makeRFFT1dContiguousOutput(handle, fft_plan, output);
    CHECK_RETURN(api, status);
  } else {
    configureRFFT1dWorkspaceAddrs(handle, fft_plan, (void *)input, workspace,
                                  output);

    status = makeRFFT1dContiguousInput(handle, fft_plan, input);
    CHECK_RETURN(api, status);

    if (fft_plan->n[0] > fft_plan->inembed[0]) {
      status = padRFFT1dContiguousInput(handle, fft_plan);
      CHECK_RETURN(api, status);
      fft_plan->mlu_addrs.input = fft_plan->mlu_addrs.input_pad_addr;
    }

    cnrtFunctionType_t k_type = cnrtFuncTypeUnion1;
    cnrtDim3_t k_dim;
    k_dim.x = handle->core_num_per_cluster;
    k_dim.y = mluop::runtime::getClusterLimitCapability(handle);
    k_dim.z = 1;

    status = execFFTr2c1d(handle, fft_plan, scale_factor);

    CHECK_RETURN(api, status);

    if (scale_factor != 1.0) {
      const float alpha[2] = {scale_factor, 0.0};
      const float beta[2] = {0.0, 0.0};
      FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
          c_desc;
      status = mluOpCreateTensorDescriptor(c_desc.getAddress());
      CHECK_RETURN(api, status);
      const int OUT_DIM_NUM = 2;
      int64_t dims[OUT_DIM_NUM] = {fft_plan->batch, (fft_plan->n[0] / 2 + 1)};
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
    status = makeRFFT1dContiguousOutput(handle, fft_plan, output);
    CHECK_RETURN(api, status);
  }

  return status;
}

mluOpStatus_t execFFTr2c1d(mluOpHandle_t handle, mluOpFFTPlan_t fft_plan,
                           const float scale_factor) {
  std::string api = "[mluOpExecFFT]";

  VLOG(5) << "launch r2c fft1d";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  cnrtDim3_t k_dim;
  cnrtFunctionType_t k_type;
  policyFunc(handle, &k_dim, &k_type);

  CHECK_RETURN(api, kernelFFT1dButterflyR2C(k_dim, k_type, handle->queue,
                                            fft_plan, RFFT));

  return status;
}

// in: [2][n0][2][n1][batch]
mluOpStatus_t computeFFT2dMatMulColumnR2C(mluOpHandle_t handle,
                                          mluOpFFTPlan_t fft_plan,
                                          const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int batch = fft_plan->batch;
  int n0 = fft_plan->n[0];
  int n1 = fft_plan->n[1];

  void *dft_matrix_addr = fft_plan->mlu_addrs.dft_matrix_2d;
  void *in_addr = fft_plan->mlu_addrs.buffer_in;
  void *out_addr = fft_plan->mlu_addrs.buffer_out;

  // out[n0 * 2][(n1/2+1)*2][batch] = W[n0 * 2][n0] * In[n0][(n1/2+1)*2][batch]
  const int m = n0 * 2, k = n0, n = (n1 / 2 + 1) * 2 * batch;

  CHECK_RETURN(
      api, fft2dMatMul(handle, m, k, n, 0, in_e_dtype, dft_matrix_addr, in_addr,
                       out_addr, fft_plan->matmul_addrs.internal_workspace_addr,
                       fft_plan->matmul_addrs.internal_workspace_size, api));

  cnrtDim3_t k_dim;
  cnrtFunctionType_t k_type;
  policyFunc(handle, &k_dim, &k_type);
  CHECK_RETURN(api, kernelFFTBatchConjMergeR2C(k_dim, k_type, handle->queue,
                                               fft_plan->mlu_addrs.output,
                                               fft_plan->mlu_addrs.buffer_out,
                                               (n1 / 2 + 1) * batch, n0,
                                               in_e_dtype));

  return status;
}

mluOpStatus_t computeFFT2dMatMulRowR2C(mluOpHandle_t handle,
                                       mluOpFFTPlan_t fft_plan,
                                       const float scale_factor) {
  std::string api = "[mluOpExecFFT]";
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int batch = fft_plan->batch;
  int n0 = fft_plan->n[0];
  int n1 = fft_plan->n[1];

  void *dft_matrix_addr = fft_plan->mlu_addrs.dft_matrix;
  void *in_addr = fft_plan->mlu_addrs.input;
  void *out_addr = fft_plan->mlu_addrs.buffer_in;
  // void *out_addr = fft_plan->mlu_addrs.output;

  // out[n0][(n1/2+1)*2][batch] = W[(n1/2+1) * 2][n1] * In[n0][n1][batch]
  const int m = (n1 / 2 + 1) * 2, k = n1, n = batch;

  CHECK_RETURN(api, fft2dMatMul(handle, m, k, n, n0, in_e_dtype,
                                dft_matrix_addr, in_addr, out_addr,
                                fft_plan->matmul_addrs.internal_workspace_addr,
                                fft_plan->matmul_addrs.internal_workspace_size,
                                api));

  return status;
}

mluOpStatus_t execRFFT2d(mluOpHandle_t handle, const mluOpFFTPlan_t fft_plan,
                         const void *input, const float scale_factor,
                         void *workspace, void *output) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  std::string api = "[mluOpExecFFT]";

  configureRFFT2dWorkspaceAddrs(handle, fft_plan, (void *)input, workspace,
                                output);

  if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    cnrtDim3_t k_dim;
    cnrtFunctionType_t k_type;
    policyFunc(handle, &k_dim, &k_type);
    uint64_t idist = 0, odist = 0;  // bytes
    mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
    mluOpDataType_t in_c_dtype = fft_plan->output_dtype;
    size_t in_r_dtype_size = mluOpDataTypeBytes(in_r_dtype);
    size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);
    // outplace
    idist = in_r_dtype_size * fft_plan->n[0] * fft_plan->n[1];
    odist = in_c_dtype_size * fft_plan->n[0] * (fft_plan->n[1] / 2 + 1);
    status = makeRFFT2dContiguousInput(handle, fft_plan, input);
    CHECK_RETURN(api, status);

    if (fft_plan->inembed[0] < fft_plan->n[0] ||
        fft_plan->inembed[1] < fft_plan->n[1]) {
      status = padRFFT2dContiguousInput(handle, fft_plan);
      CHECK_RETURN(api, status);
      fft_plan->mlu_addrs.input = fft_plan->mlu_addrs.input_pad_addr;
    }

    if (fft_plan->n[0] == 1 || fft_plan->n[1] == 1) {
      if (fft_plan->n[0] != 1 && fft_plan->n[1] == 1) {
        {
          FFTScopedResource<mluOpTensorDescriptor_t,
                            mluOpDestroyTensorDescriptor>
              input_desc;
          FFTScopedResource<mluOpTensorDescriptor_t,
                            mluOpDestroyTensorDescriptor>
              padded_output_desc;
          status = mluOpCreateTensorDescriptor(input_desc.getAddress());
          CHECK_RETURN(api, status);
          status = mluOpCreateTensorDescriptor(padded_output_desc.getAddress());
          CHECK_RETURN(api, status);

          const int IN_DIM_NUM = 3;
          int64_t dims[IN_DIM_NUM] = {fft_plan->batch, fft_plan->n[0],
                                      fft_plan->n[1]};
          status =
              mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                          MLUOP_DTYPE_FLOAT, IN_DIM_NUM, dims);
          CHECK_RETURN(api, status);

          int64_t padded_dims[IN_DIM_NUM] = {fft_plan->batch, fft_plan->n[0],
                                             fft_plan->n[1] * 2};
          status = mluOpSetTensorDescriptor_v2(
              padded_output_desc, MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT,
              IN_DIM_NUM, padded_dims);
          CHECK_RETURN(api, status);

          const int pad_dim_num = 6;
          int paddings[pad_dim_num] = {0, 0, 0, 0, 0, 1};
          uint64_t padding_value = 0x00000000;
          FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
          CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
          CALL_CNNL(mluOpConvertHandle(handle,
                                       cnnl_handle));  // convert to cnnl_handle

          FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
              cnnl_input_desc;
          CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
          CALL_CNNL(mluOpConvertDescriptor(input_desc, cnnl_input_desc));
          FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
              cnnl_padded_output_desc;
          CALL_CNNL(
              cnnlCreateTensorDescriptor(cnnl_padded_output_desc.getAddress()));
          CALL_CNNL(mluOpConvertDescriptor(padded_output_desc,
                                           cnnl_padded_output_desc));
          CALL_CNNL(cnnlPad(cnnl_handle, cnnl_input_desc,
                            fft_plan->mlu_addrs.input, paddings, &padding_value,
                            cnnl_padded_output_desc,
                            fft_plan->mlu_addrs.output));
        }
        for (int batch_id = 0; batch_id < fft_plan->batch; batch_id++) {
          status = kernelRFFT2dButterflyColumn(k_dim, k_type, handle->queue,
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
      } else if (fft_plan->n[0] == 1 && fft_plan->n[1] != 1) {
        for (int batch_id = 0; batch_id < fft_plan->batch; batch_id++) {
          status = kernelRFFT2dButterflyRow(k_dim, k_type, handle->queue,
                                            fft_plan, RFFT);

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
      } else {
        FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
            input_desc;
        FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
            padded_output_desc;
        status = mluOpCreateTensorDescriptor(input_desc.getAddress());
        CHECK_RETURN(api, status);
        status = mluOpCreateTensorDescriptor(padded_output_desc.getAddress());
        CHECK_RETURN(api, status);

        const int IN_DIM_NUM = 2;
        int64_t dims[IN_DIM_NUM] = {fft_plan->batch,
                                    fft_plan->n[0] * fft_plan->n[1]};
        status =
            mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                        MLUOP_DTYPE_FLOAT, IN_DIM_NUM, dims);
        CHECK_RETURN(api, status);

        int64_t padded_dims[IN_DIM_NUM] = {fft_plan->batch,
                                           fft_plan->n[0] * fft_plan->n[1] * 2};
        status = mluOpSetTensorDescriptor_v2(
            padded_output_desc, MLUOP_LAYOUT_ARRAY, MLUOP_DTYPE_FLOAT,
            IN_DIM_NUM, padded_dims);
        CHECK_RETURN(api, status);

        const int pad_dim_num = 4;
        int paddings[pad_dim_num] = {0, 0, 0, 1};
        uint64_t padding_value = 0x00000000;
        FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
        CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
        CALL_CNNL(
            mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

        FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
            cnnl_input_desc;
        CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
        CALL_CNNL(mluOpConvertDescriptor(input_desc, cnnl_input_desc));
        FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
            cnnl_padded_output_desc;
        CALL_CNNL(
            cnnlCreateTensorDescriptor(cnnl_padded_output_desc.getAddress()));
        CALL_CNNL(mluOpConvertDescriptor(padded_output_desc,
                                         cnnl_padded_output_desc));
        CALL_CNNL(cnnlPad(cnnl_handle, cnnl_input_desc,
                          fft_plan->mlu_addrs.input, paddings, &padding_value,
                          cnnl_padded_output_desc, fft_plan->mlu_addrs.output));
      }
    } else {
      for (int batch_id = 0; batch_id < fft_plan->batch; batch_id++) {
        status = kernelRFFT2dButterflyRow(k_dim, k_type, handle->queue,
                                          fft_plan, RFFT);

        CHECK_RETURN(api, status);

        status = kernelRFFT2dButterflyColumn(k_dim, k_type, handle->queue,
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
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    status = computeFFT2dMatMulRowR2C(handle, fft_plan, scale_factor);
    CHECK_RETURN(api, status);
    status = computeFFT2dMatMulColumnR2C(handle, fft_plan, scale_factor);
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
                                 fft_plan->n[1] / 2 + 1};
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
    status = makeRFFT2dContiguousOutput(handle, fft_plan, output);
    CHECK_RETURN(api, status);
  }
  return status;
}
