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

#include "cnnl.h"
#include "core/logging.h"

// Scope-owned host resources used by FFT helpers, including error returns.
#pragma once

inline cnnlStatus_t fftDestroyCnnlHandle(cnnlHandle_t handle) {
  const auto queue_status = cnnlSetQueue(handle, nullptr);
  const auto destroy_status = cnnlDestroy(handle);
  return queue_status == CNNL_STATUS_SUCCESS ? destroy_status : queue_status;
}

template <typename T, auto Destroy>
class FFTScopedResource {
 public:
  FFTScopedResource() = default;
  FFTScopedResource(const FFTScopedResource &) = delete;
  FFTScopedResource &operator=(const FFTScopedResource &) = delete;
  ~FFTScopedResource() {
    if (value_ != nullptr) {
      const auto status = Destroy(value_);
      if (status != 0)
        LOG(ERROR) << "FFT resource cleanup failed: " << status;
    }
  }
  operator T() const { return value_; }
  T operator->() const { return value_; }
  T *getAddress() { return &value_; }
  T release() {
    T value = value_;
    value_ = nullptr;
    return value;
  }

 private:
  T value_ = nullptr;
};
