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
#include <iostream>
#include <vector>
#include <string>
#include <tuple>

#include "gtest/gtest.h"
#include "mlu_op.h"
#include "api_test_tools.h"
#include "core/context.h"
#include "core/logging.h"
#include "core/tensor.h"

namespace mluopapitest {
class fft_ExecFFT : public testing::Test {
 public:
  void setParam(bool handle, bool fft_plan, bool input, bool workspace,
                bool output) {
    if (handle) {
      MLUOP_CHECK(mluOpCreate(&handle_));
    }

    if (fft_plan) {
      MLUOP_CHECK(mluOpCreateFFTPlan(&fft_plan_));
    }

    if (input) {
      size_t i_bytes = mluOpDataTypeBytes(MLUOP_DTYPE_FLOAT);
      GTEST_CHECK(cnrtSuccess == cnrtMalloc(&input_, i_bytes));
    }

    if (workspace) {
      GTEST_CHECK(cnrtSuccess == cnrtMalloc(&workspace_, workspace_size_));
    }

    if (output) {
      size_t o_bytes = mluOpDataTypeBytes(MLUOP_DTYPE_COMPLEX_FLOAT);
      GTEST_CHECK(cnrtSuccess == cnrtMalloc(&output_, o_bytes));
    }
  }

  mluOpStatus_t compute() {
    mluOpDataType_t input_data_type = MLUOP_DTYPE_FLOAT;
    mluOpDataType_t output_data_type = MLUOP_DTYPE_COMPLEX_FLOAT;
    mluOpDataType_t execution_dtype = MLUOP_DTYPE_FLOAT;
    const int rank = 1;
    const int batch = 2000;
    const int n[rank] = {400};
    const int ndim = rank + 1;
    const int64_t input_dim_size[ndim] = {batch, n[0] / 2 + 1};
    const int64_t input_dim_stride[ndim] = {n[0] / 2 + 1, 1};

    const int64_t output_dim_size[ndim] = {batch, n[0] / 2 + 1};
    const int64_t output_dim_stride[ndim] = {n[0] / 2 + 1, 1};

    mluOpCreateTensorDescriptor(&input_desc_);
    mluOpCreateTensorDescriptor(&output_desc_);
    mluOpSetTensorDescriptorEx_v2(input_desc_, MLUOP_LAYOUT_ARRAY,
                                  input_data_type, ndim, input_dim_size,
                                  input_dim_stride);
    mluOpSetTensorDescriptorOnchipDataType(input_desc_, execution_dtype);
    mluOpSetTensorDescriptorEx_v2(output_desc_, MLUOP_LAYOUT_ARRAY,
                                  output_data_type, ndim, output_dim_size,
                                  output_dim_stride);
    size_t reservespaceSizeInBytes_ = 64;
    size_t workspaceSizeInBytes_ = 64;
    size_t *reservespace_size = &reservespaceSizeInBytes_;
    size_t *workspace_size = &workspaceSizeInBytes_;

    mluOpStatus_t status;
    if (handle_ != nullptr && fft_plan_ != nullptr) {
      status =
          mluOpMakeFFTPlanMany(handle_, fft_plan_, input_desc_, output_desc_,
                               rank, n, reservespace_size, workspace_size);

      if (status != MLUOP_STATUS_SUCCESS) {
        destroy();
        return status;
      }
    }

    status = mluOpExecFFT(handle_, fft_plan_, input_, scale_factor_, workspace_,
                          output_, direction_);
    destroy();

    return status;
  }

 protected:
  virtual void SetUp() {
    handle_ = nullptr;
    fft_plan_ = nullptr;
    input_ = nullptr;
    workspace_ = nullptr;
    output_ = nullptr;
  }

  void destroy() {
    try {
      if (handle_) {
        CNRT_CHECK(cnrtQueueSync(handle_->queue));
        VLOG(4) << "Destroy handle_";
        MLUOP_CHECK(mluOpDestroy(handle_));
        handle_ = nullptr;
      }
      if (input_desc_) {
        VLOG(4) << "Destroy input_desc_";
        MLUOP_CHECK(mluOpDestroyTensorDescriptor(input_desc_));
        input_desc_ = nullptr;
      }
      if (output_desc_) {
        VLOG(4) << "Destroy output_desc_";
        MLUOP_CHECK(mluOpDestroyTensorDescriptor(output_desc_));
        output_desc_ = nullptr;
      }
      if (input_) {
        VLOG(4) << "Destroy input_";
        GTEST_CHECK(cnrtSuccess == cnrtFree(input_));
        input_ = nullptr;
      }
      if (output_) {
        VLOG(4) << "Destroy output_";
        GTEST_CHECK(cnrtSuccess == cnrtFree(output_));
        output_ = nullptr;
      }
      if (fft_plan_) {
        VLOG(4) << "Destroy fft_plan_";
        MLUOP_CHECK(mluOpDestroyFFTPlan(fft_plan_));
        fft_plan_ = nullptr;
      }
      if (workspace_) {
        VLOG(4) << "Destroy workspace_";
        GTEST_CHECK(cnrtSuccess == cnrtFree(workspace_));
        workspace_ = nullptr;
      }
    } catch (const std::exception &e) {
      FAIL() << "MLUOPAPIGTEST: catched " << e.what() << " in fft_ExecFFT";
    }
  }

  mluOpHandle_t handle_ = nullptr;
  mluOpFFTPlan_t fft_plan_ = nullptr;
  mluOpTensorDescriptor_t input_desc_ = nullptr;
  mluOpTensorDescriptor_t output_desc_ = nullptr;
  void *input_ = nullptr;
  float scale_factor_ = 0.1;
  void *workspace_ = nullptr;
  void *output_ = nullptr;
  int direction_ = 0;
  size_t workspace_size_ = 64;
};

TEST_F(fft_ExecFFT, BAD_PARAM_handle_null) {
  try {
    setParam(false, true, true, true, true);
    EXPECT_TRUE(MLUOP_STATUS_BAD_PARAM == compute());
  } catch (const std::exception &e) {
    FAIL() << "MLUOPAPIGTEST: catched " << e.what() << " in fft_ExecFFT";
  }
}

TEST_F(fft_ExecFFT, BAD_PARAM_fft_plan_null) {
  try {
    setParam(true, false, true, true, true);
    EXPECT_TRUE(MLUOP_STATUS_BAD_PARAM == compute());
  } catch (const std::exception &e) {
    FAIL() << "MLUOPAPIGTEST: catched " << e.what() << " in fft_ExecFFT";
  }
}

TEST_F(fft_ExecFFT, BAD_PARAM_input_null) {
  try {
    setParam(true, true, false, true, true);
    EXPECT_TRUE(MLUOP_STATUS_BAD_PARAM == compute());
  } catch (const std::exception &e) {
    FAIL() << "MLUOPAPIGTEST: catched " << e.what() << " in fft_ExecFFT";
  }
}

TEST_F(fft_ExecFFT, BAD_PARAM_workspace_null) {
  try {
    setParam(true, true, true, false, true);
    EXPECT_TRUE(MLUOP_STATUS_BAD_PARAM == compute());
  } catch (const std::exception &e) {
    FAIL() << "MLUOPAPIGTEST: catched " << e.what() << " in fft_ExecFFT";
  }
}

TEST_F(fft_ExecFFT, BAD_PARAM_output_null) {
  try {
    setParam(true, true, true, true, false);
    EXPECT_TRUE(MLUOP_STATUS_BAD_PARAM == compute());
  } catch (const std::exception &e) {
    FAIL() << "MLUOPAPIGTEST: catched " << e.what() << " in fft_ExecFFT";
  }
}

class fft_PlanExecution : public fft_ExecFFT {
 protected:
  void SetUp() override {
    setParam(true, true, false, false, false);
    ASSERT_EQ(MLUOP_STATUS_SUCCESS, mluOpCreateTensorDescriptor(&input_desc_));
    ASSERT_EQ(MLUOP_STATUS_SUCCESS, mluOpCreateTensorDescriptor(&output_desc_));
  }

  void TearDown() override {
    destroy();
    if (reserve_) {
      EXPECT_EQ(cnrtSuccess, cnrtFree(reserve_));
    }
  }

  void checkInPlace(bool inverse) {
    // Two impulses with different amplitudes detect overwrites between batches.
    const int n = 8;
    const int width = n / 2 + 1;
    const int pitch = 2 * width;
    const int64_t real_dims[] = {2, n}, real_strides[] = {pitch, 1};
    const int64_t complex_dims[] = {2, width}, complex_strides[] = {width, 1};
    ASSERT_EQ(MLUOP_STATUS_SUCCESS,
              mluOpSetTensorDescriptorEx_v2(
                  inverse ? output_desc_ : input_desc_, MLUOP_LAYOUT_ARRAY,
                  MLUOP_DTYPE_FLOAT, 2, real_dims, real_strides));
    ASSERT_EQ(MLUOP_STATUS_SUCCESS,
              mluOpSetTensorDescriptorEx_v2(
                  inverse ? input_desc_ : output_desc_, MLUOP_LAYOUT_ARRAY,
                  MLUOP_DTYPE_COMPLEX_FLOAT, 2, complex_dims, complex_strides));
    ASSERT_EQ(MLUOP_STATUS_SUCCESS, mluOpSetTensorDescriptorOnchipDataType(
                                        input_desc_, MLUOP_DTYPE_FLOAT));
    size_t reserve_size = 0;
    ASSERT_EQ(
        MLUOP_STATUS_SUCCESS,
        mluOpMakeFFTPlanMany(handle_, fft_plan_, input_desc_, output_desc_, 1,
                             &n, &reserve_size, &workspace_size_));
    ASSERT_EQ(cnrtSuccess, cnrtMalloc(&reserve_, reserve_size));
    ASSERT_EQ(MLUOP_STATUS_SUCCESS,
              mluOpSetFFTReserveArea(handle_, fft_plan_, reserve_));
    if (workspace_size_) {
      ASSERT_EQ(cnrtSuccess, cnrtMalloc(&workspace_, workspace_size_));
    }
    float data[2 * pitch] = {};
    data[0] = 1;
    data[pitch] = 2;
    ASSERT_EQ(cnrtSuccess, cnrtMalloc(&input_, sizeof(data)));
    ASSERT_EQ(cnrtSuccess,
              cnrtMemcpy(input_, data, sizeof(data), cnrtMemcpyHostToDev));
    ASSERT_EQ(MLUOP_STATUS_SUCCESS,
              mluOpExecFFT(handle_, fft_plan_, input_, 1.0f, workspace_, input_,
                           inverse ? 1 : 0));
    ASSERT_EQ(cnrtSuccess, cnrtQueueSync(handle_->queue));
    ASSERT_EQ(cnrtSuccess,
              cnrtMemcpy(data, input_, sizeof(data), cnrtMemcpyDevToHost));
    for (int b = 0; b < 2; ++b) {
      for (int i = 0; i < (inverse ? n : pitch); ++i) {
        const float expected = inverse || i % 2 == 0 ? b + 1 : 0;
        EXPECT_NEAR(expected, data[b * pitch + i], 1e-5);
      }
    }
  }

  void *reserve_ = nullptr;
};

TEST_F(fft_PlanExecution, InPlaceR2C) { checkInPlace(false); }

TEST_F(fft_PlanExecution, InPlaceC2R) { checkInPlace(true); }

TEST_F(fft_PlanExecution, ReplanWithZeroBatch) {
  const int n[] = {8, 8};
  size_t reserve_size = 0;
  // Reconfigure the same C2C plan with a batch-contiguous empty tensor.
  for (int batch : {1, 0}) {
    const int64_t dims[] = {batch, n[0], n[1]};
    const int64_t strides[] = {1, n[1] * batch, batch};
    for (auto desc : {input_desc_, output_desc_}) {
      ASSERT_EQ(MLUOP_STATUS_SUCCESS,
                mluOpSetTensorDescriptorEx_v2(desc, MLUOP_LAYOUT_ARRAY,
                                              MLUOP_DTYPE_COMPLEX_FLOAT, 3,
                                              dims, strides));
    }
    ASSERT_EQ(MLUOP_STATUS_SUCCESS, mluOpSetTensorDescriptorOnchipDataType(
                                        input_desc_, MLUOP_DTYPE_FLOAT));
    ASSERT_EQ(
        MLUOP_STATUS_SUCCESS,
        mluOpMakeFFTPlanMany(handle_, fft_plan_, input_desc_, output_desc_, 2,
                             n, &reserve_size, &workspace_size_));
  }
  ASSERT_EQ(0u, workspace_size_);
  ASSERT_GT(reserve_size, 0u);
  ASSERT_EQ(cnrtSuccess, cnrtMalloc(&reserve_, reserve_size));
  ASSERT_EQ(MLUOP_STATUS_SUCCESS,
            mluOpSetFFTReserveArea(handle_, fft_plan_, reserve_));
  EXPECT_EQ(MLUOP_STATUS_SUCCESS, mluOpExecFFT(handle_, fft_plan_, nullptr,
                                               1.0f, nullptr, nullptr, 0));
}

}  // namespace mluopapitest
