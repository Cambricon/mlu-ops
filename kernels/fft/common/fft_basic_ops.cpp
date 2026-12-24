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

#include "fft_basic_ops.h"

#ifndef FFT_STOCK_BATCH_LIMIT
#define FFT_STOCK_BATCH_LIMIT 512
#endif

bool fftIsFloatDtype(const mluOpDataType_t dtype) {
  if (dtype == MLUOP_DTYPE_HALF || dtype == MLUOP_DTYPE_FLOAT) {
    return true;
  } else {
    return false;
  }
}

namespace {
// One descriptor construction path for workspace queries and execution.
// batch == 0 denotes MatMul; positive batch denotes broadcast BatchMatMul.
mluOpStatus_t runFFTMatMul(mluOpHandle_t handle, int m, int k, int n, int batch,
                           bool trans_a, bool trans_b,
                           mluOpDataType_t a_compute, mluOpDataType_t b_compute,
                           mluOpDataType_t dtype, mluOpDataType_t c_compute,
                           bool float_compute, void *a, void *b, void *c,
                           float alpha, float beta, void *workspace,
                           size_t capacity, size_t *required,
                           const std::string &api) {
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      a_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      b_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      c_desc;
  CHECK_RETURN(api, mluOpCreateTensorDescriptor(a_desc.getAddress()));
  CHECK_RETURN(api, mluOpCreateTensorDescriptor(b_desc.getAddress()));
  CHECK_RETURN(api, mluOpCreateTensorDescriptor(c_desc.getAddress()));
  int64_t a_dims[2] = {trans_a ? k : m, trans_a ? m : k};
  int64_t b_dims[3] = {batch, trans_b ? n : k, trans_b ? k : n};
  int64_t c_dims[3] = {batch, m, n};
  CHECK_RETURN(api, mluOpSetTensorDescriptor_v2(a_desc, MLUOP_LAYOUT_ARRAY,
                                                dtype, 2, a_dims));
  CHECK_RETURN(api, mluOpSetTensorDescriptor_v2(b_desc, MLUOP_LAYOUT_ARRAY,
                                                dtype, batch ? 3 : 2,
                                                b_dims + (batch ? 0 : 1)));
  CHECK_RETURN(api, mluOpSetTensorDescriptor_v2(c_desc, MLUOP_LAYOUT_ARRAY,
                                                dtype, batch ? 3 : 2,
                                                c_dims + (batch ? 0 : 1)));
  CHECK_RETURN(api, mluOpSetTensorDescriptorOnchipDataType(a_desc, a_compute));
  CHECK_RETURN(api, mluOpSetTensorDescriptorOnchipDataType(b_desc, b_compute));
  CHECK_RETURN(api, mluOpSetTensorDescriptorOnchipDataType(c_desc, c_compute));

  FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
  CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
  CALL_CNNL(mluOpConvertHandle(handle, cnnl_handle));
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor> ca;
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor> cb;
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor> cc;
  CALL_CNNL(cnnlCreateTensorDescriptor(ca.getAddress()));
  CALL_CNNL(cnnlCreateTensorDescriptor(cb.getAddress()));
  CALL_CNNL(cnnlCreateTensorDescriptor(cc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor(a_desc, ca));
  CALL_CNNL(mluOpConvertDescriptor(b_desc, cb));
  CALL_CNNL(mluOpConvertDescriptor(c_desc, cc));
  FFTScopedResource<cnnlMatMulDescriptor_t, cnnlDestroyMatMulDescriptor> desc;
  FFTScopedResource<cnnlMatMulAlgo_t, cnnlDestroyMatMulAlgo> algo;
  FFTScopedResource<cnnlMatMulHeuristicResult_t,
                    cnnlDestroyMatMulHeuristicResult>
      result;
  CALL_CNNL(cnnlCreateMatMulDescriptor(desc.getAddress()));
  CALL_CNNL(cnnlCreateMatMulAlgo(algo.getAddress()));
  CALL_CNNL(cnnlCreateMatMulHeuristicResult(result.getAddress()));
  int trans_a_int = trans_a, trans_b_int = trans_b;
  CALL_CNNL(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_DESC_TRANSA, &trans_a_int,
                                  sizeof(trans_a_int)));
  CALL_CNNL(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_DESC_TRANSB, &trans_b_int,
                                  sizeof(trans_b_int)));
  if (float_compute) {
    // CNNL expects an int32_t flag, including its four-byte buffer size.
    int32_t allow_tf32 = 0;
    cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
    CALL_CNNL(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_ALLOW_TF32, &allow_tf32,
                                    sizeof(allow_tf32)));
    CALL_CNNL(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_DESC_COMPUTE_TYPE,
                                    &compute, sizeof(compute)));
  }
  int returned = 0;
  size_t bytes = 0;
  if (batch) {
    CALL_CNNL(cnnlGetBatchMatMulExAlgoHeuristic(cnnl_handle, desc, ca, cb, cc,
                                                nullptr, 1, result.getAddress(),
                                                &returned));
  } else {
    CALL_CNNL(cnnlGetMatMulAlgoHeuristic(cnnl_handle, desc, ca, cb, cc, cc,
                                         nullptr, 1, result.getAddress(),
                                         &returned));
  }
  // Match the original MatMul/BatchMatMul flow: validate the query and
  // result extraction status without adding an algorithm-count restriction.
  if (batch) {
    CALL_CNNL(cnnlGetBatchMatMulExHeuristicResult(result, algo, &bytes));
  } else {
    CALL_CNNL(cnnlGetMatMulHeuristicResult(result, algo, &bytes));
  }
  if (required) {
    *required = bytes;
    return MLUOP_STATUS_SUCCESS;
  }
  PARAM_CHECK_GE(api, capacity, bytes);
  if (bytes)
    PARAM_CHECK_NE(api, workspace, nullptr);
  void *scratch = bytes ? workspace : nullptr;
  if (batch) {
    CALL_CNNL(cnnlBatchMatMulEx(cnnl_handle, desc, algo, &alpha, ca, a, cb, b,
                                &beta, cc, c, scratch, bytes));
  } else {
    CALL_CNNL(cnnlMatMul_v2(cnnl_handle, desc, algo, &alpha, ca, a, cb, b,
                            &beta, cc, c, scratch, bytes, cc, c));
  }
  return MLUOP_STATUS_SUCCESS;
}
}  // namespace

mluOpStatus_t fftGetMatMulWorkspaceSize(mluOpHandle_t handle, size_t &bytes,
                                        int m, int k, int n, bool trans_a,
                                        bool trans_b, mluOpDataType_t a_compute,
                                        mluOpDataType_t b_compute,
                                        mluOpDataType_t dtype,
                                        const std::string api) {
  return runFFTMatMul(handle, m, k, n, 0, trans_a, trans_b, a_compute,
                      b_compute, dtype, dtype, true, nullptr, nullptr, nullptr,
                      1.0f, 0.0f, nullptr, 0, &bytes, api);
}

mluOpStatus_t fftMatMul(mluOpHandle_t handle, int m, int k, int n, void *a,
                        void *b, void *c, bool trans_a, bool trans_b,
                        float alpha, float beta, mluOpDataType_t a_compute,
                        mluOpDataType_t b_compute, mluOpDataType_t dtype,
                        void *workspace, size_t capacity,
                        const std::string api) {
  return runFFTMatMul(handle, m, k, n, 0, trans_a, trans_b, a_compute,
                      b_compute, dtype, dtype, true, a, b, c, alpha, beta,
                      workspace, capacity, nullptr, api);
}

mluOpStatus_t fftGetBatchMatMulBcastWorkspaceSize(
    mluOpHandle_t handle, size_t &bytes, int m, int k, int n, int batch,
    bool trans_a, bool trans_b, mluOpDataType_t a_compute,
    mluOpDataType_t b_compute, mluOpDataType_t dtype, const std::string api) {
  return runFFTMatMul(handle, m, k, n, batch, trans_a, trans_b, a_compute,
                      b_compute, dtype, MLUOP_DTYPE_FLOAT, false, nullptr,
                      nullptr, nullptr, 1.0f, 0.0f, nullptr, 0, &bytes, api);
}

mluOpStatus_t fftBatchMatMulBcast(mluOpHandle_t handle, int m, int k, int n,
                                  int batch, void *a, void *b, void *c,
                                  bool trans_a, bool trans_b, float alpha,
                                  float beta, mluOpDataType_t a_compute,
                                  mluOpDataType_t b_compute,
                                  mluOpDataType_t dtype, void *workspace,
                                  size_t capacity, const std::string api) {
  // Preserve the original broadcast stage's unscaled product. The existing
  // merge path applies the FFT scaling separately.
  (void)alpha;
  (void)beta;
  return runFFTMatMul(handle, m, k, n, batch, trans_a, trans_b, a_compute,
                      b_compute, dtype, MLUOP_DTYPE_FLOAT, false, a, b, c,
                      1.0f, 0.0f, workspace, capacity, nullptr, api);
}

mluOpStatus_t fftGet2dMatMulWorkspaceSize(mluOpHandle_t handle, size_t &bytes,
                                          int m, int k, int n, int batch,
                                          mluOpDataType_t dtype,
                                          const std::string api) {
  return runFFTMatMul(handle, m, k, n, batch, false, false, dtype, dtype, dtype,
                      dtype, false, nullptr, nullptr, nullptr, 1.0f, 0.0f,
                      nullptr, 0, &bytes, api);
}

mluOpStatus_t fft2dMatMul(mluOpHandle_t handle, int m, int k, int n, int batch,
                          mluOpDataType_t dtype, void *a, void *b, void *c,
                          void *workspace, size_t capacity,
                          const std::string api) {
  return runFFTMatMul(handle, m, k, n, batch, false, false, dtype, dtype, dtype,
                      dtype, false, a, b, c, 1.0f, 0.0f, workspace, capacity,
                      nullptr, api);
}

mluOpStatus_t fftGetTransposeWorkspaceSize(mluOpHandle_t handle,
                                           size_t &workspace_size, int dim_num,
                                           int64_t ori_dims[], int permute[],
                                           mluOpDataType_t data_type,
                                           const std::string api) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  // create descriptor
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      input_desc;
  status = mluOpCreateTensorDescriptor(input_desc.getAddress());
  CHECK_RETURN(api, status);

  FFTScopedResource<cnnlTransposeDescriptor_t, cnnlDestroyTransposeDescriptor>
      trans_desc;
  CALL_CNNL(cnnlCreateTransposeDescriptor(trans_desc.getAddress()));

  FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
  CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
  CALL_CNNL(mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle
  // set descriptor
  status = mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                       data_type, dim_num, ori_dims);
  CHECK_RETURN(api, status);
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_input_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(input_desc, cnnl_input_desc));
  CALL_CNNL(cnnlSetTransposeDescriptor(trans_desc, dim_num, permute));
  // get workspace
  CALL_CNNL(cnnlGetTransposeWorkspaceSize(cnnl_handle, cnnl_input_desc,
                                          trans_desc, &workspace_size));

  return status;
}

mluOpStatus_t fftTranspose(mluOpHandle_t handle, int dim_num,
                           int64_t ori_dims[], int64_t transed_dims[],
                           int permute[], void *ori_ptr, void *transed_ptr,
                           mluOpDataType_t data_type, void *workspace,
                           size_t workspace_size, const std::string api) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  // create descriptor
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      input_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      transed_input_desc;
  status = mluOpCreateTensorDescriptor(input_desc.getAddress());
  CHECK_RETURN(api, status);
  status = mluOpCreateTensorDescriptor(transed_input_desc.getAddress());
  CHECK_RETURN(api, status);

  // set descriptor
  status = mluOpSetTensorDescriptor_v2(input_desc, MLUOP_LAYOUT_ARRAY,
                                       data_type, dim_num, ori_dims);
  CHECK_RETURN(api, status);
  status = mluOpSetTensorDescriptor_v2(transed_input_desc, MLUOP_LAYOUT_ARRAY,
                                       data_type, dim_num, transed_dims);
  CHECK_RETURN(api, status);

  FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
  CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
  CALL_CNNL(mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

  // convert to cnnl_tensor_descriptor
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_input_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_input_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(input_desc, cnnl_input_desc));
  // cnnlTensorDescriptor_t cnnl_input_desc = nullptr;
  // CALL_CNNL(cnnlSetTensorDescriptor_v2(cnnl_input_desc, CNNL_LAYOUT_ARRAY,
  // data_type,
  //                                   dim_num, ori_dims));
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_transed_input_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_transed_input_desc.getAddress()));
  CALL_CNNL(
      mluOpConvertDescriptor_v2(transed_input_desc, cnnl_transed_input_desc));
  // compute transpose
  FFTScopedResource<cnnlTransposeDescriptor_t, cnnlDestroyTransposeDescriptor>
      trans_desc;
  CALL_CNNL(cnnlCreateTransposeDescriptor(trans_desc.getAddress()));
  CALL_CNNL(cnnlSetTransposeDescriptor(trans_desc, dim_num, permute));

  CALL_CNNL(cnnlTranspose_v2(cnnl_handle, trans_desc, cnnl_input_desc, ori_ptr,
                             cnnl_transed_input_desc, transed_ptr, workspace,
                             workspace_size));

  return status;
}

mluOpStatus_t fftGetOptensorWorkspaceSize(mluOpHandle_t handle,
                                          size_t &workspace_size,
                                          int64_t elem_num,
                                          mluOpDataType_t data_type,
                                          const std::string api) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  // create descriptor
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      in1_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      in2_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      out_desc;
  status = mluOpCreateTensorDescriptor(in1_desc.getAddress());
  CHECK_RETURN(api, status);
  status = mluOpCreateTensorDescriptor(in2_desc.getAddress());
  CHECK_RETURN(api, status);
  status = mluOpCreateTensorDescriptor(out_desc.getAddress());
  CHECK_RETURN(api, status);

  // set descriptor
  int64_t dims[1] = {elem_num};
  status = mluOpSetTensorDescriptor_v2(in1_desc, MLUOP_LAYOUT_ARRAY, data_type,
                                       1, dims);
  CHECK_RETURN(api, status);
  status = mluOpSetTensorDescriptor_v2(in2_desc, MLUOP_LAYOUT_ARRAY, data_type,
                                       1, dims);
  CHECK_RETURN(api, status);
  status = mluOpSetTensorDescriptor_v2(out_desc, MLUOP_LAYOUT_ARRAY, data_type,
                                       1, dims);
  CHECK_RETURN(api, status);

  FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
  CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
  CALL_CNNL(mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

  // convert to cnnl_tensor_descriptor
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_in1_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_in1_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(in1_desc, cnnl_in1_desc));
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_in2_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_in2_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(in2_desc, cnnl_in2_desc));
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_out_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_out_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(out_desc, cnnl_out_desc));

  // get workspace
  CALL_CNNL(cnnlGetOpTensorWorkspaceSize(cnnl_handle, cnnl_in1_desc,
                                         cnnl_in2_desc, cnnl_out_desc,
                                         &workspace_size));
  CHECK_RETURN(api, status);

  return status;
}

mluOpStatus_t fftOptensor(mluOpHandle_t handle, int64_t elem_num, void *in1_ptr,
                          void *in2_ptr, void *out_ptr, float alpha1,
                          float alpha2, float beta, mluOpDataType_t data_type,
                          cnnlOpTensorDesc_t op_type, void *workspace,
                          size_t workspace_size, const std::string api) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  // create descriptor
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      in1_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      in2_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      out_desc;
  status = mluOpCreateTensorDescriptor(in1_desc.getAddress());
  CHECK_RETURN(api, status);
  status = mluOpCreateTensorDescriptor(in2_desc.getAddress());
  CHECK_RETURN(api, status);
  status = mluOpCreateTensorDescriptor(out_desc.getAddress());
  CHECK_RETURN(api, status);

  // set descriptor
  int64_t dims[1] = {elem_num};
  status = mluOpSetTensorDescriptor_v2(in1_desc, MLUOP_LAYOUT_ARRAY, data_type,
                                       1, dims);
  CHECK_RETURN(api, status);
  status = mluOpSetTensorDescriptor_v2(in2_desc, MLUOP_LAYOUT_ARRAY, data_type,
                                       1, dims);
  CHECK_RETURN(api, status);
  status = mluOpSetTensorDescriptor_v2(out_desc, MLUOP_LAYOUT_ARRAY, data_type,
                                       1, dims);
  CHECK_RETURN(api, status);

  FFTScopedResource<cnnlHandle_t, fftDestroyCnnlHandle> cnnl_handle;
  CALL_CNNL(cnnlCreate(cnnl_handle.getAddress()));
  CALL_CNNL(mluOpConvertHandle(handle, cnnl_handle));  // convert to cnnl_handle

  // convert to cnnl_tensor_descriptor
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_in1_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_in1_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(in1_desc, cnnl_in1_desc));
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_in2_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_in2_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(in2_desc, cnnl_in2_desc));
  FFTScopedResource<cnnlTensorDescriptor_t, cnnlDestroyTensorDescriptor>
      cnnl_out_desc;
  CALL_CNNL(cnnlCreateTensorDescriptor(cnnl_out_desc.getAddress()));
  CALL_CNNL(mluOpConvertDescriptor_v2(out_desc, cnnl_out_desc));
  // compute optensor
  FFTScopedResource<cnnlOpTensorDescriptor_t, cnnlDestroyOpTensorDescriptor>
      opTensor_desc;
  CALL_CNNL(cnnlCreateOpTensorDescriptor(opTensor_desc.getAddress()));
  CALL_CNNL(cnnlSetOpTensorDescriptor(opTensor_desc, op_type,
                                      (cnnlDataType_t)data_type,
                                      CNNL_NOT_PROPAGATE_NAN));

  CALL_CNNL(cnnlOpTensor(cnnl_handle, opTensor_desc, &alpha1, cnnl_in1_desc,
                         in1_ptr, &alpha2, cnnl_in2_desc, in2_ptr, workspace,
                         workspace_size, &beta, cnnl_out_desc, out_ptr));

  // destroy cnnl descriptor

  return status;
}

//
static void initBasicParam(const int n, int &L, int &m) {
  // split n into 2^m * L
  m = 0;
  L = n;
  while (1) {
    int rem = L % 2;
    if (rem != 0) {
      break;
    }
    m++;
    L = L / 2;
  }

  // when L is smaller than 64, encrease L to ensure IO efficiency.
  while (L < 64 && m > 1) {
    L = L * 2;
    m--;
  }
}

static bool findStockham(mluOpHandle_t handle, int &L, int &m, int &L_sub,
                         bool &find_stockham) {
  // Both searches require L <= FFT_L_LIMIT; reject before alignment.
  if (L > FFT_L_LIMIT) return false;
  if (find_stockham) {
    int NFU_ALIGN_NUM = NFU_ALIGN_SIZE / sizeof(float);
    int max_nram_size = handle->nram_size + REM_FOR_STACK - 32 * 1024;
    L_sub = PAD_UP(L, NFU_ALIGN_NUM);
    int L_tmp = L;
    int m_tmp = m;
    // one calculation requires 14 copies of space as follows:
    // input(4): y_in_r, z_in_r, y_in_i, z_in_i,
    // output(4): x_out1_r, x_out2_r, x_out1_i, x_out2_i,
    // w matrix(6): w_r, w_i, wz_rr, wz_ri, wz_ir, wz_ii
    // 2 represents ping_pong for pipeline.
    // 1 represents a public space stores the incremental sequence shared by
    // ping_pong.
    int cal_unit_tmp = 14 * 2 + 1;
    size_t cal_unit_once_tmp =
        L_sub * pow(2, m_tmp - 1) * cal_unit_tmp * sizeof(float);
    while (cal_unit_once_tmp > max_nram_size) {
      if (L_sub >= NFU_ALIGN_NUM * 2) {
        L_sub -= NFU_ALIGN_NUM;
      } else if (m_tmp > 1) {
        L_tmp = L_tmp * 2;
        m_tmp--;
      } else {
        break;
      }
      cal_unit_once_tmp =
          L_sub * pow(2, m_tmp - 1) * cal_unit_tmp * sizeof(float);
    }
    if (cal_unit_once_tmp < max_nram_size && L_tmp <= 4096) {
      L = L_tmp;
      m = m_tmp;
      L_sub = std::min(L, PAD_UP(L_sub, NFU_ALIGN_NUM));
      VLOG(5) << "m: " << m << ", L: " << L << ", L_sub: " << L_sub;
      return true;
    }
  }
  return false;
}

static bool findCooleyTukey(mluOpHandle_t handle, int &L, int &m, int &s) {
  if (L > FFT_L_LIMIT) return false;
  int cal_unit = 14;
  int cal_unit_once =
      PAD_UP(L, NFU_ALIGN_SIZE / sizeof(float)) * cal_unit * sizeof(float);

  // Search without changing the caller's parameters on failure. In particular,
  // a failed CT probe must preserve an already usable Stockham configuration.
  int candidate_s = m;
  bool found = false;
  if (cal_unit_once <= handle->nram_size) {
    for (int i = m; i >= 0; i--) {
      size_t space_use = pow(2, i) * cal_unit_once;
      if (space_use < handle->nram_size) {
        candidate_s = i;
        found = true;
        break;
      }
    }
  }
  if (!found) {
    return false;
  }
  if (candidate_s == m) {
    candidate_s--;
  }

  s = candidate_s;
  VLOG(5) << "m: " << m << ", L: " << L << ", s: " << s;
  return true;
}

// Find the most suitable parameters for Cooley-Tukey or Stockham algorithm.
int findFFTOptLimit(mluOpHandle_t handle, const int n, const int batch, int &m,
                    int &L, int &s, int &L_sub, bool &find_stockham) {
  initBasicParam(n, L, m);
  const bool stockham_ok = findStockham(handle, L, m, L_sub, find_stockham);
  if (stockham_ok) {
    if (batch > FFT_STOCK_BATCH_LIMIT && L > 30 * std::pow(2, m)) {
      // Keep the existing performance preference, but retain Stockham and its
      // parameters if the optional CT search fails.
      if (findCooleyTukey(handle, L, m, s)) {
        return 1;
      }
    }
    return 0;
  }
  // A boolean failure is not the Stockham strategy (0).
  return findCooleyTukey(handle, L, m, s) ? 1 : -1;
}
