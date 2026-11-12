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
#include <algorithm>
#include <limits>
#include <string>

#include "kernels/fft/fft.h"
#include "kernels/fft/c2c_fft/c2c_fft.h"
#include "kernels/fft/irfft/irfft.h"
#include "kernels/fft/rfft/rfft.h"

static inline int64_t getPadN(int64_t n) {
  int64_t pad_n = 0;
  int64_t r = 0;
  int64_t pad_temp = 2 * n - 1;
  int64_t pad_temp2 = 0;
  for (int64_t i = 1; i < n; i++) {
    pad_temp2 = pad_temp + i;
    pad_n = pad_temp2;
    while (pad_temp2 > 1) {
      for (r = 64; r > 1; r--) {
        if (pad_temp2 % r == 0) {
          pad_temp2 /= r;
          break;
        }
      }
      if (r == 1) {
        break;
      }
    }
    if (pad_temp2 == 1) {
      break;
    }
  }
  if (pad_n < 204) {
    pad_n = 256;
  }
  return pad_n;
}

// May be use a common function is a better choice?
static inline bool supportFloatConv(mluOpHandle_t handle) {
  switch (handle->arch) {
    case MLUOP_MLU370:
      return true;
    default:
      return true;
  }
}

// Calculate whether the optimization strategy can be
// entered(CNFFT_FUNC_STOCKHAM and CNFFT_FUNC_COOLEY_TUKEY). If it can enter,
// select the optimal strategy and calculate corresponding parameters.
mluOpStatus_t selectFFTStrategy(mluOpHandle_t handle, mluOpFFTPlan_t fft_plan,
                                const std::string make_plan_api) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  fft_plan->fft_strategy = CNFFT_FUNC_MATMUL;
  // The basic conditions for entering the optimization.
  if ((handle->arch > MLUOP_MLU370 && fft_plan->n[0] > 4098) ||
      (handle->arch == MLUOP_MLU370 && fft_plan->n[0] > 4096)) {
    bool find_stockham = 0;
    // CNFFT_FUNC_STOCKHAM optimizaion currently has more retrictions as
    // follows:
    if (fft_plan->execution_dtype == MLUOP_DTYPE_HALF ||
        fft_plan->execution_dtype == MLUOP_DTYPE_FLOAT) {
      find_stockham = true;
    }
    // strategy_status: 0 means select MLUOP_FUNC_STOCKHAM, 1 means selelct
    // COOLEY_TUKEY,
    //                  -1 means still select CNFFT_FUNC_MATMUL.
    VLOG(5) << "signal_length: " << fft_plan->n[0];
    VLOG(5) << "batch: " << fft_plan->batch;
    int strategy_status = findFFTOptLimit(
        handle, fft_plan->n[0], fft_plan->batch, fft_plan->m, fft_plan->L,
        fft_plan->s, fft_plan->L_sub, find_stockham);
    if (strategy_status == 1) {
      fft_plan->fft_strategy = CNFFT_FUNC_COOLEY_TUKEY;
    } else if (strategy_status == 0) {
      fft_plan->fft_strategy = CNFFT_FUNC_STOCKHAM;
    }
  }
  return status;
}

mluOpStatus_t MLUOP_WIN_API mluOpCreateFFTPlan(mluOpFFTPlan_t *fft_plan) {
  if (fft_plan == nullptr) {
    LOG(ERROR) << "[mluOpCreateFFTPlan]: fft_plan is null";
    return MLUOP_STATUS_BAD_PARAM;
  }

  mluOpFFTStruct *ts = new (std::nothrow) mluOpFFTStruct();
  if (ts == nullptr) {
    LOG(ERROR) << "[mluOpCreateFFTPlan]: alloc failed";
    return MLUOP_STATUS_ALLOC_FAILED;
  }

  memset((void *)ts, 0, sizeof(mluOpFFTStruct));
  *fft_plan = ts;
  return MLUOP_STATUS_SUCCESS;
}

// data struct
// factors[0]: stage_count
// factors[1]: nfft
// factors[2]: null
// factors[3]: null
// factors[4]: null
// factors[5]: null

// i-th large radix info:
// factors[5*(i+1)+0]: radix
// factors[5*(i+1)+1]: section_num
// factors[5*(i+1)+2]: butterfly_num
// factors[5*(i+1)+3]: in_stride
// factors[5*(i+1)+4]: small_factors_offset

// factors[small_factors_offset+0]: small_stage_count
// factors[small_factors_offset+1]: large radix
// factors[small_factors_offset+2]: tw_offset

// i-th large radix, j-th small radix info:
// factors[small_factors_offset+4*(j+1)+0]: radix
// factors[small_factors_offset+4*(j+1)+1]: section_num
// factors[small_factors_offset+4*(j+1)+2]: butterfly_num
// factors[small_factors_offset+4*(j+1)+3]: in_stride

mluOpStatus_t MLUOP_WIN_API fftFactor(const int _n, int *facbuf,
                                      int &small_factors_offset,
                                      const int factor_type,
                                      const int large_count) {
  int n = _n;
  int r, in_stride, section_num, stage_num = 0, out_stride = 1;

  int large_radix = 1;
  facbuf += small_factors_offset;
  while (n > 1) {
    switch (_n) {
      case 128:
        if (n % 16 == 0) {
          r = 16;
        } else if ((n % 8) == 0) {
          r = 8;
        }
        break;

      case 12:
        if (n % 4 == 0) {
          r = 4;
        } else if ((n % 3) == 0) {
          r = 3;
        }
        break;

      case 140:
        if (n % 14 == 0) {
          r = 14;
        } else if ((n % 10) == 0) {
          r = 10;
        }
        break;

      case 160:
        if (n % 16 == 0) {
          r = 16;
        } else if ((n % 10) == 0) {
          r = 10;
        }
        break;

      case 200:
        if (n % 20 == 0) {
          r = 20;
        } else if ((n % 10) == 0) {
          r = 10;
        }
        break;

      case 275:
        if (n % 25 == 0) {
          r = 25;
        } else if ((n % 11) == 0) {
          r = 11;
        }
        break;

      case 280:
        if (n % 20 == 0) {
          r = 20;
        } else if ((n % 14) == 0) {
          r = 14;
        }
        break;
      case 256:
        if (n % 32 == 0) {
          r = 32;
        } else if ((n % 8) == 0) {
          r = 8;
        }
        break;

      case 300:
        if (n % 30 == 0) {
          r = 30;
        } else if ((n % 10) == 0) {
          r = 10;
        }
        break;

      case 320:
        if (n % 20 == 0) {
          r = 20;
        } else if ((n % 16) == 0) {
          r = 16;
        }
        break;

      case 350:
        if (n % 25 == 0) {
          r = 25;
        } else if ((n % 14) == 0) {
          r = 14;
        }
        break;

      case 400:
        if (n % 25 == 0) {
          r = 25;
        } else if ((n % 16) == 0) {
          r = 16;
        }
        break;

      case 500:
        if (n % 25 == 0) {
          r = 25;
        } else if ((n % 20) == 0) {
          r = 20;
        }
        break;

      case (32 * 17):
        if (n % 32 == 0) {
          r = 32;
        } else if ((n % 17) == 0) {
          r = 17;
        }
        break;

      case 600:
        if (n % 30 == 0) {
          r = 30;
        } else if ((n % 20) == 0) {
          r = 20;
        }
        break;

      case 650:
        if (n % 25 == 0) {
          r = 25;
        } else if ((n % 26) == 0) {
          r = 26;
        }
        break;
      case 512:
        if (n % 64 == 0) {
          r = 64;
        } else if ((n % 8) == 0) {
          r = 8;
        }
        break;

      case 1024:
        if (n % 32 == 0) {
          r = 32;
        }
        break;
      case 2048:
        if (n % 16 == 0) {
          r = 16;
        } else if ((n % 8) == 0) {
          r = 8;
        }
        break;

      case 4096:
        if (n % 16 == 0) {
          r = 16;
        }
        break;

      case 6000:
        if (n % 30 == 0) {
          r = 30;
        } else if ((n % 20) == 0) {
          r = 20;
        } else if ((n % 10) == 0) {
          r = 10;
        }
        break;

      case 7000:
        if (n % 50 == 0) {
          r = 50;
        } else if ((n % 14) == 0) {
          r = 14;
        } else if ((n % 10) == 0) {
          r = 10;
        }
        break;

      default:
        if (_n <= 64) {
          r = _n;
          break;
        } else {
          for (int cur_r = 64; cur_r > 1; cur_r--) {
            if (n % cur_r == 0) {
              r = cur_r;
              break;
            }
          }
        }

        break;
    }

    n /= r;
    switch (factor_type) {
      case CNFFT_HALF2COMPLEX_HALF:
      case CNFFT_FLOAT2COMPLEX_FLOAT: {
        if (large_count == 1) {
          if ((n * r) != _n) {
            in_stride = (((out_stride / 2) + 1) * section_num) / r;
          } else {
            in_stride = _n / r;
          }
        } else {
          in_stride = _n / r;
        }
      }; break;

      case CNFFT_COMPLEX_HALF2HALF:
      case CNFFT_COMPLEX_FLOAT2FLOAT:
      case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT:
      case CNFFT_COMPLEX_HALF2COMPLEX_HALF: {
        in_stride = _n / r;
      }; break;

      default:
        break;
    }

    section_num = n;
    stage_num++;

    facbuf[4 * stage_num + 0] = r;
    facbuf[4 * stage_num + 1] = section_num;
    facbuf[4 * stage_num + 2] = out_stride;
    facbuf[4 * stage_num + 3] = in_stride;

    out_stride *= r;
  }

  facbuf[0] = stage_num;
  facbuf[1] = 0;  // tw_offset
  facbuf[2] = 0;  // tw_end_offset

  if (stage_num > FFT_MAX_STAGES) {
    return MLUOP_STATUS_ALLOC_FAILED;
  }

  small_factors_offset += (stage_num + 1) * 4;

  return MLUOP_STATUS_SUCCESS;
}

// Factors for large radices network.
// Head info:
// facbuf[0] = stage_num;
// facbuf[1] = _n;
// Stages info:
// facbuf[5 * stage_num + 0] = r;
// facbuf[5 * stage_num + 1] = section_num;
// facbuf[5 * stage_num + 2] = out_stride;
// facbuf[5 * stage_num + 3] = in_stride;
// facbuf[5 * stage_num + 4] = small_factors_offset;
mluOpStatus_t MLUOP_WIN_API fftTwoStepFactor(mluOpHandle_t handle,
                                             mluOpFFTPlan_t fft_plan,
                                             const int _n, int *facbuf,
                                             const int is_row_major,
                                             const int factor_type) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  int n = _n;
  int r, in_stride, section_num, stage_num = 0, out_stride = 1;

  int large_radix = 1;
  int large_count = 1;
  int small_factors_offset = (FFT_MAX_STAGES + 1) * 5;
  int max_nram_size = handle->nram_size + REM_FOR_STACK - 32 * 1024;
  while (n > 1) {
    if (is_row_major) {
      if (max_nram_size >= NRAM_SIZE_370) {
        switch (_n) {
          case (200):
            r = 200;
            break;

          case (600):
            r = 600;
            break;

          case (256):
            r = 256;
            break;

          case 1024:
            if (n % 32 == 0) {
              r = 32;
            }
            break;

          case 2048:
            if (n % 64 == 0) {
              r = 64;
            } else if ((n % 32) == 0) {
              r = 32;
            }
            break;

          case 6000:
            if (n % 300 == 0) {
              r = 300;
            } else if ((n % 20) == 0) {
              r = 20;
            }
            break;

          case 7000:
            if (n % 280 == 0) {
              r = 280;
            } else if ((n % 25) == 0) {
              r = 25;
            }
            break;

          case 8000:
            if (n % 160 == 0) {
              r = 160;
            } else if ((n % 50) == 0) {
              r = 50;
            }
            break;

          case 9000:
            if (n % 500 == 0) {
              r = 500;
            } else if ((n % 18) == 0) {
              r = 18;
            }
            break;

          case 10000:
            if (n % 500 == 0) {
              r = 500;
            } else if ((n % 20) == 0) {
              r = 20;
            }
            break;

          case 11000:
            if (n % 275 == 0) {
              r = 275;
            } else if ((n % 40) == 0) {
              r = 40;
            }
            break;

          case 12000:
            if (n % 400 == 0) {
              r = 400;
            } else if ((n % 30) == 0) {
              r = 30;
            }
            break;

          case 13000:
            if (n % 650 == 0) {
              r = 650;
            } else if ((n % 20) == 0) {
              r = 20;
            }
            break;

          case 14000:
            if (n % 350 == 0) {
              r = 350;
            } else if ((n % 40) == 0) {
              r = 40;
            }
            break;

          case 8192:
            if (n % 512 == 0) {
              r = 512;
            } else if ((n % 16) == 0) {
              r = 16;
            }
            break;

          case 16384:
            if (n % 256 == 0) {
              r = 256;
            } else if ((n % 64) == 0) {
              r = 64;
            }
            break;

          case 32768:
            if (n % 512 == 0) {
              r = 512;
            } else if ((n % 64) == 0) {
              r = 64;
            }
            break;

          case 131072:
            if (n % 1024 == 0) {
              r = 1024;
            } else if ((n % 128) == 0) {
              r = 128;
            }
            break;

          default:
            if (n <= 64) {
              r = n;
            } else {
              VLOG(5) << "n " << n;
              int *cur_facbuf = &facbuf[small_factors_offset];
              searchLargeRadix(handle, fft_plan, r, cur_facbuf, stage_num + 1,
                               n, is_row_major);
            }
            break;
        }
      } else {
        switch (_n) {
          default:
            if (n <= 64) {
              r = n;
            } else {
              int *cur_facbuf = &facbuf[small_factors_offset];
              searchLargeRadix(handle, fft_plan, r, cur_facbuf, stage_num + 1,
                               n, is_row_major);
            }
            break;
        }
      }

    } else {
      // column major
      // Larger base factorization (e.g., 64) is faster but less accurate.
      // Smaller base factorization (e.g., 16, 8) is slower but more accurate.
      switch (_n) {
        // For the case where _n is 2048, use smaller bases for factorization.
        case 1024:
          if (n % 32 == 0) {
            r = 32;
          }
          break;

        case 2048:
          if (n % 16 == 0) {
            r = 16;
          } else if ((n % 8) == 0) {
            r = 8;
          }
          break;

        case 4096:
          if (n % 16 == 0) {
            r = 16;
          }
          break;

        default:
          // For other cases, use larger bases for factorization.
          for (int cur_r = 64; cur_r > 1; cur_r--) {
            if (n % cur_r == 0) {
              r = cur_r;
              break;
            }
          }
          break;
      }
    }
    n /= r;
    switch (factor_type) {
      // r2c
      case CNFFT_HALF2COMPLEX_HALF:
      case CNFFT_FLOAT2COMPLEX_FLOAT:
      case CNFFT_COMPLEX_HALF2HALF:
      case CNFFT_COMPLEX_FLOAT2FLOAT: {
        if ((n * r) != _n) {
          in_stride = (((out_stride / 2) + 1) * section_num) / r;

        } else {
          in_stride = _n / r;
        }
      } break;

      case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
      case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT: {
        in_stride = _n / r;
      } break;

      default:
        break;
    }
    section_num = n;
    stage_num++;

    facbuf[5 * stage_num + 0] = r;
    facbuf[5 * stage_num + 1] = section_num;
    facbuf[5 * stage_num + 2] = out_stride;
    facbuf[5 * stage_num + 3] = in_stride;
    facbuf[5 * stage_num + 4] = small_factors_offset;
    int *cur_facbuf = &facbuf[small_factors_offset];
    status =
        fftFactor(r, facbuf, small_factors_offset, factor_type, large_count);
    CHECK_RETURN("[fftTwoStepFactor]", status);
    status = setMaxParallelNum(handle, fft_plan, cur_facbuf, stage_num, r,
                               is_row_major);
    CHECK_RETURN("[fftTwoStepFactor]", status);
    out_stride *= r;
    large_count++;
  }

  facbuf[0] = stage_num;
  facbuf[1] = _n;
  facbuf[2] = 0;
  facbuf[3] = 0;
  facbuf[4] = 0;
  if (stage_num > FFT_MAX_STAGES) {
    return MLUOP_STATUS_ALLOC_FAILED;
  }

  return status;
}

mluOpStatus_t MLUOP_WIN_API searchLargeRadix(mluOpHandle_t handle,
                                             mluOpFFTPlan_t fft_plan,
                                             int &large_radix, int *facbuf,
                                             const int large_stage_id,
                                             const int _n,
                                             const int is_row_major) {
  large_radix = 1;

  int cur_stage_num = 0, cur_large_radix = 1;
  int section_num = 0;
  int stage_num = 0, out_stride = 1;
  int n = _n;
  int small_radix;
  while (n > 1) {
    for (small_radix = 64; small_radix > 1; small_radix--) {
      if (n % small_radix == 0) {
        cur_stage_num = stage_num + 1;

        facbuf[4 * cur_stage_num + 0] = small_radix;
        for (int stage_id = 1; stage_id <= cur_stage_num; stage_id++) {
          if (stage_id == 1) {
            facbuf[4 * stage_id + 1] =
                large_radix * small_radix / facbuf[4 * stage_id + 0];

          } else {
            facbuf[4 * stage_id + 1] =
                facbuf[4 * (stage_id - 1) + 1] / facbuf[4 * stage_id + 0];
          }
        }
        facbuf[4 * cur_stage_num + 2] = out_stride;

        facbuf[0] = cur_stage_num;
        facbuf[1] = large_radix * small_radix;
        int parallel_num_lb = 0;

        calParallelNumLowBound(handle, fft_plan, facbuf, large_stage_id,
                               parallel_num_lb, is_row_major);
        if (parallel_num_lb > 0) {
          out_stride *= small_radix;
          large_radix *= small_radix;
          section_num = n / small_radix;
          stage_num++;
          n /= small_radix;
          break;
        } else {
          facbuf[0] = stage_num;
          facbuf[1] = large_radix;
        }
      }
    }
    if (small_radix == 1) {
      break;
    }
  }
  return MLUOP_STATUS_SUCCESS;
}

// low bound
mluOpStatus_t MLUOP_WIN_API calParallelNumLowBound(mluOpHandle_t handle,
                                                   mluOpFFTPlan_t fft_plan,
                                                   int *facbuf, const int stage,
                                                   int &parallel_num_lb,
                                                   const int is_row_major) {
  const size_t nram_space_size =
      (handle->nram_size + REM_FOR_STACK - 32 * 1024 - FFT_MAXFACTORS * 4);
  size_t workspace_size = 0;
  size_t reservespace_size = 0;
  const int max_radix = 64;
  size_t TYPE_SIZE = 0;
  parallel_num_lb = 0;
  size_t nram_space_need = 0;
  size_t nram_space_need_tw = 0;
  size_t nram_space_need_dftmtx =
      (stage == 1) ? max_radix * max_radix * 2 * 2 * 4
                   : max_radix * max_radix * 2 * 4;  // complex
  // int nram_space_need_dftmtx_align = 0;
  size_t space_need_matmul = 0;
  size_t space_need_matmul_tmp = 0;
  int small_stage_num = facbuf[0];
  int _n = facbuf[1];
  int radix = 0;
  int section_num = 0;
  int butterfly_num = 0;
  int para_num = 0;
  int K_num = 0;
  int align_M = 0;
  int align_K = 0;
  int align_N = 0;

  mluOpStatus_t status;

  switch (fft_plan->fft_type) {
    // r2c
    case CNFFT_COMPLEX_HALF2HALF:
    case CNFFT_COMPLEX_FLOAT2FLOAT:
    case CNFFT_HALF2COMPLEX_HALF:
    case CNFFT_FLOAT2COMPLEX_FLOAT: {
      TYPE_SIZE = 4;
      K_num = 64 / TYPE_SIZE;

      if (stage == 1) {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex

        nram_space_need += _n * 5 * TYPE_SIZE;  // complex
      } else {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_load_tw
        nram_space_need += _n * 4 * TYPE_SIZE;  // complex
        // // _nram_tw
        nram_space_need += _n * 5 * TYPE_SIZE;  // complex
        // nram_space_need += _n * 2 * TYPE_SIZE;  // complex
      }

      space_need_matmul = 0;
      if (stage != 1) {
        space_need_matmul = _n * 6 * TYPE_SIZE;
      }
      for (int small_stage_id = 1; small_stage_id <= small_stage_num;
           small_stage_id++) {
        radix = facbuf[small_stage_id * 4 + 0];
        section_num = facbuf[small_stage_id * 4 + 1];
        butterfly_num = facbuf[small_stage_id * 4 + 2];
        if (small_stage_id == 1) {
          para_num = section_num * 2;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = 64 * ((para_num + 64 - 1) / 64);
          space_need_matmul_tmp =
              ((align_M * 2 > align_K) ? (align_M * 2) : align_K) * align_N *
              2 * TYPE_SIZE;
        } else {
          para_num = butterfly_num * section_num;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = 64 * ((para_num + 64 - 1) / 64);

          space_need_matmul_tmp = 0;
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (para_num * radix * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_K * 4 * align_N * TYPE_SIZE);
        }

        space_need_matmul = (space_need_matmul > space_need_matmul_tmp)
                                ? space_need_matmul
                                : space_need_matmul_tmp;
      }

      nram_space_need_tw = _n * 2 * TYPE_SIZE;  // complex
      const int nram_space_remain =
          (nram_space_size - nram_space_need_tw - nram_space_need_dftmtx);
      parallel_num_lb =
          (nram_space_remain <= 0)
              ? 0
              : nram_space_remain / (nram_space_need + space_need_matmul);
    }; break;

    case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT: {
      TYPE_SIZE = 4;
      K_num = 64 / TYPE_SIZE;

      if (stage == 1) {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex

      } else {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // nram_para_load_tw
        nram_space_need += _n * 2 * TYPE_SIZE;  // complex
        // // _nram_tw
        nram_space_need += (!is_row_major) ? (_n * 2 * TYPE_SIZE) : 0;
      }

      space_need_matmul = 0;
      if (stage != 1) {
        space_need_matmul = _n * 6 * TYPE_SIZE;
      }
      for (int small_stage_id = 1; small_stage_id <= small_stage_num;
           small_stage_id++) {
        radix = facbuf[small_stage_id * 4 + 0];
        section_num = facbuf[small_stage_id * 4 + 1];
        butterfly_num = facbuf[small_stage_id * 4 + 2];
        if (small_stage_id == 1) {
          para_num = section_num * 2;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = 64 * ((para_num + 64 - 1) / 64);
          space_need_matmul_tmp =
              ((align_M * 2 > align_K) ? (align_M * 2) : align_K) * align_N *
              2 * TYPE_SIZE;
        } else {
          para_num = butterfly_num * section_num;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = 64 * ((para_num + 64 - 1) / 64);

          space_need_matmul_tmp = 0;
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (para_num * radix * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_K * 4 * align_N * TYPE_SIZE);
        }

        space_need_matmul = (space_need_matmul > space_need_matmul_tmp)
                                ? space_need_matmul
                                : space_need_matmul_tmp;
      }

      nram_space_need_tw = _n * 2 * TYPE_SIZE;  // complex
      const int nram_space_remain =
          (nram_space_size - nram_space_need_tw - nram_space_need_dftmtx);
      parallel_num_lb =
          (nram_space_remain <= 0)
              ? 0
              : nram_space_remain / (nram_space_need + space_need_matmul);
    }; break;
  }

  // return status;
  return MLUOP_STATUS_SUCCESS;
}

mluOpStatus_t MLUOP_WIN_API setMaxParallelNum(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan,
                                              int *facbuf, const int stage,
                                              const int large_radix,
                                              const int is_row_major) {
  const std::string make_plan_api = "[setMaxParallelNum]";

  const size_t nram_space_size =
      (handle->nram_size + REM_FOR_STACK - 32 * 1024 - FFT_MAXFACTORS * 4);
  size_t workspace_size = 0;
  size_t reservespace_size = 0;
  const int max_radix = 64;
  size_t TYPE_SIZE = 0;
  int max_parallel_num = 0;
  size_t nram_space_need = 0;
  int nram_space_need_tw = 0;
  int nram_space_need_dftmtx = (stage == 1)
                                   ? max_radix * max_radix * 2 * 2 * 4
                                   : max_radix * max_radix * 2 * 4;  // complex
  size_t space_need_matmul = 0;
  size_t space_need_matmul_tmp = 0;
  int small_stage_num = facbuf[0];
  int radix = 0;
  int section_num = 0;
  int butterfly_num = 0;
  int para_num = 0;
  int K_num = 0;
  int align_M = 0;
  int align_K = 0;
  int align_N = 0;

  mluOpStatus_t status;
  // space(large_radix) * para_num > space(para_num * large_radix)
  switch (fft_plan->fft_type) {
    // r2c
    case CNFFT_COMPLEX_HALF2HALF:
    case CNFFT_COMPLEX_FLOAT2FLOAT:
    case CNFFT_HALF2COMPLEX_HALF:
    case CNFFT_FLOAT2COMPLEX_FLOAT: {
      TYPE_SIZE = 4;
      K_num = 64 / TYPE_SIZE;

      if (stage == 1) {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_in/out_r/i
        nram_space_need += large_radix * 5 * TYPE_SIZE;  // complex

      } else {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_load_tw
        nram_space_need += large_radix * 4 * TYPE_SIZE;  // complex
        // _nram_tw
        nram_space_need += large_radix * 5 * TYPE_SIZE;  // complex
      }

      space_need_matmul = 0;
      if (stage != 1) {
        space_need_matmul = large_radix * 6 * TYPE_SIZE;
      }
      for (int small_stage_id = 1; small_stage_id <= small_stage_num;
           small_stage_id++) {
        radix = facbuf[small_stage_id * 4 + 0];
        section_num = facbuf[small_stage_id * 4 + 1];
        butterfly_num = facbuf[small_stage_id * 4 + 2];
        if (small_stage_id == 1) {
          para_num = section_num * 2;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = para_num;

          space_need_matmul_tmp =
              ((align_M * 2 > align_K) ? (align_M * 2) : align_K) * align_N *
              2 * TYPE_SIZE;
        } else {
          para_num = butterfly_num * section_num;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = para_num;

          space_need_matmul_tmp = 0;
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (para_num * radix * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_K * 4 * align_N * TYPE_SIZE);
        }

        space_need_matmul = (space_need_matmul > space_need_matmul_tmp)
                                ? space_need_matmul
                                : space_need_matmul_tmp;
      }

      nram_space_need_tw = large_radix * 2 * TYPE_SIZE;  // complex
      const size_t nram_space_remain =
          (nram_space_size - nram_space_need_tw - nram_space_need_dftmtx);
      max_parallel_num =
          nram_space_remain / (nram_space_need + space_need_matmul);

      while (1) {
        space_need_matmul = 0;

        if (stage != 1) {
          space_need_matmul = large_radix * 6 * TYPE_SIZE * max_parallel_num;
        }
        for (int small_stage_id = 1; small_stage_id <= small_stage_num;
             small_stage_id++) {
          radix = facbuf[small_stage_id * 4 + 0];
          section_num = facbuf[small_stage_id * 4 + 1];
          butterfly_num = facbuf[small_stage_id * 4 + 2];
          if (small_stage_id == 1) {
            para_num = section_num * 2 * max_parallel_num;
            align_M = radix;
            align_K = K_num * ((radix + K_num - 1) / K_num);
            align_N = 64 * ((para_num + 64 - 1) / 64);

            space_need_matmul_tmp =
                ((align_M * 2 > align_K) ? (align_M * 2) : align_K) * align_N *
                2 * TYPE_SIZE;

          } else {
            para_num = butterfly_num * section_num * max_parallel_num;
            align_M = radix;
            align_K = K_num * ((radix + K_num - 1) / K_num);
            align_N = 64 * ((para_num + 64 - 1) / 64);

            space_need_matmul_tmp = 0;
            space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
            space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
            space_need_matmul_tmp += (para_num * radix * 2 * TYPE_SIZE);
            space_need_matmul_tmp += (align_K * 4 * align_N * TYPE_SIZE);
          }

          space_need_matmul = (space_need_matmul > space_need_matmul_tmp)
                                  ? space_need_matmul
                                  : space_need_matmul_tmp;
        }
        if (nram_space_remain >
            (nram_space_need * max_parallel_num + space_need_matmul)) {
          break;
        } else {
          max_parallel_num--;
        }
      }
    }; break;
    case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT: {
      TYPE_SIZE = 4;
      K_num = 64 / TYPE_SIZE;

      if (stage == 1) {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex

      } else {
        nram_space_need = 0;
        // nram_para_load_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_load_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_ping
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_store_pong
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // nram_para_load_tw
        nram_space_need += large_radix * 2 * TYPE_SIZE;  // complex
        // // _nram_tw
        // nram_space_need += large_radix* 2 * TYPE_SIZE;  // complex
        nram_space_need += (!is_row_major) ? (large_radix * 2 * TYPE_SIZE) : 0;
      }

      space_need_matmul = 0;
      if (stage != 1) {
        // space_need_matmul = large_radix * 4 * TYPE_SIZE;
        space_need_matmul =
            large_radix * 4 * TYPE_SIZE + large_radix * 2 * TYPE_SIZE;
      }
      for (int small_stage_id = 1; small_stage_id <= small_stage_num;
           small_stage_id++) {
        radix = facbuf[small_stage_id * 4 + 0];
        section_num = facbuf[small_stage_id * 4 + 1];
        butterfly_num = facbuf[small_stage_id * 4 + 2];
        if (small_stage_id == 1) {
          para_num = section_num * 2;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = para_num;

          space_need_matmul_tmp =
              ((align_M * 2 > align_K) ? (align_M * 2) : align_K) * align_N *
              2 * TYPE_SIZE;
        } else {
          para_num = butterfly_num * section_num;
          align_M = radix;
          align_K = K_num * ((radix + K_num - 1) / K_num);
          align_N = para_num;

          space_need_matmul_tmp = 0;
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (para_num * radix * 2 * TYPE_SIZE);
          space_need_matmul_tmp += (align_K * 4 * align_N * TYPE_SIZE);
        }

        space_need_matmul = (space_need_matmul > space_need_matmul_tmp)
                                ? space_need_matmul
                                : space_need_matmul_tmp;
      }

      nram_space_need_tw = large_radix * 2 * TYPE_SIZE;  // complex
      const int nram_space_remain =
          (nram_space_size - nram_space_need_tw - nram_space_need_dftmtx);
      max_parallel_num =
          nram_space_remain / (nram_space_need + space_need_matmul);

      while (1) {
        space_need_matmul = 0;

        if (stage != 1) {
          // space_need_matmul = large_radix * 4 * TYPE_SIZE;
          space_need_matmul = large_radix * 6 * TYPE_SIZE * max_parallel_num;
        }
        for (int small_stage_id = 1; small_stage_id <= small_stage_num;
             small_stage_id++) {
          radix = facbuf[small_stage_id * 4 + 0];
          section_num = facbuf[small_stage_id * 4 + 1];
          butterfly_num = facbuf[small_stage_id * 4 + 2];
          if (small_stage_id == 1) {
            para_num = section_num * 2 * max_parallel_num;
            align_M = radix;
            align_K = K_num * ((radix + K_num - 1) / K_num);
            align_N = 64 * ((para_num + 64 - 1) / 64);

            space_need_matmul_tmp =
                ((align_M * 2 > align_K) ? (align_M * 2) : align_K) * align_N *
                2 * TYPE_SIZE;

          } else {
            para_num = butterfly_num * section_num * max_parallel_num;
            align_M = radix;
            align_K = K_num * ((radix + K_num - 1) / K_num);
            align_N = 64 * ((para_num + 64 - 1) / 64);

            space_need_matmul_tmp = 0;
            space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
            space_need_matmul_tmp += (align_N * align_K * 2 * TYPE_SIZE);
            space_need_matmul_tmp += (para_num * radix * 2 * TYPE_SIZE);
            space_need_matmul_tmp += (align_K * 4 * align_N * TYPE_SIZE);
          }

          space_need_matmul = (space_need_matmul > space_need_matmul_tmp)
                                  ? space_need_matmul
                                  : space_need_matmul_tmp;
        }
        if (nram_space_remain >
            (nram_space_need * max_parallel_num + space_need_matmul)) {
          break;
        } else {
          max_parallel_num--;
        }
      }
    }; break;
  }
  if (max_parallel_num <= 0) {
    status = MLUOP_STATUS_ALLOC_FAILED;
  } else {
    facbuf[3] = max_parallel_num;
    status = MLUOP_STATUS_SUCCESS;
  }
  return status;
}

static mluOpStatus_t computeC2C1DButterflyResourceSize(
    mluOpHandle_t handle, mluOpFFTPlan_t fft_plan, const int nfft) {
  size_t workspace_size = 0;
  size_t reservespace_size = 0;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;

  size_t buffer_size = batch * in_c_dtype_size * nfft;

  workspace_size = buffer_size * 2;
  workspace_size +=
      ((fft_plan->is_input_contiguous &&
        fft_plan->inembed[0] <= fft_plan->n[0]) ||
       (fft_plan->is_batch_contiguous && !fft_plan->bluestein_fft))
          ? 0
          : buffer_size;
  workspace_size +=
      ((fft_plan->is_output_contiguous &&
        fft_plan->n[0] <= fft_plan->onembed[0]) ||
       (fft_plan->is_batch_contiguous && !fft_plan->bluestein_fft))
          ? 0
          : buffer_size;
  if (fft_plan->n[0] > fft_plan->inembed[0]) {
    workspace_size += buffer_size;
  }
  size_t twiddles_size = in_c_dtype_size * nfft * 2;
  reservespace_size = sizeof(int) * (FFT_MAXFACTORS) + twiddles_size * 2 +
                      FFT_DFT_GDRAM_BYTES * 2;

  if (fft_plan->bluestein_fft) {
    size_t chirpz_size = in_c_dtype_size * nfft;
    workspace_size += chirpz_size;
    size_t aux_signal_size = chirpz_size;
    workspace_size += aux_signal_size;
    size_t bs_input_size = batch * in_c_dtype_size * nfft;
    workspace_size += bs_input_size;
    size_t bs_output_size = bs_input_size;
    workspace_size += bs_output_size;
  }

  fft_plan->workspace_size = workspace_size;
  fft_plan->reservespace_size = reservespace_size;

  return MLUOP_STATUS_SUCCESS;
}

static mluOpStatus_t computeR2C1DButterflyResourceSize(
    mluOpHandle_t handle, mluOpFFTPlan_t fft_plan, const int nfft) {
  size_t workspace_size = 0;
  size_t reservespace_size = 0;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;

  size_t buffer_size = batch * in_c_dtype_size * nfft * 2;

  workspace_size = buffer_size * 2;
  workspace_size += (fft_plan->is_input_contiguous &&
                     fft_plan->inembed[0] <= fft_plan->n[0])
                        ? 0
                        : buffer_size;
  workspace_size += ((fft_plan->is_output_contiguous &&
                      fft_plan->n[0] / 2 + 1 <= fft_plan->onembed[0]) ||
                     fft_plan->is_batch_contiguous)
                        ? 0
                        : buffer_size;

  size_t twiddles_size = in_c_dtype_size * nfft * 2;
  reservespace_size = sizeof(int) * (FFT_MAXFACTORS) + twiddles_size * 2 +
                      FFT_DFT_GDRAM_BYTES * 2;

  if (fft_plan->n[0] > fft_plan->inembed[0]) {
    workspace_size += buffer_size;  // input_pad_addr
  }
  fft_plan->workspace_size = workspace_size;
  fft_plan->reservespace_size = reservespace_size;

  return MLUOP_STATUS_SUCCESS;
}

static mluOpStatus_t compute2DMatmulWorkspaceSize(mluOpHandle_t handle,
                                                  mluOpFFTPlan_t fft_plan,
                                                  int row_m, int row_k,
                                                  int64_t row_n,
                                                  int64_t column_n) {
  const std::string api = "[mluOpMakeFFTPlanMany]";
  // Zero-batch execution is skipped, and BatchMatMul requires positive batch.
  if (fft_plan->batch == 0) {
    return MLUOP_STATUS_SUCCESS;
  }
  if (row_n > std::numeric_limits<int>::max() ||
      column_n > std::numeric_limits<int>::max()) {
    LOG(ERROR) << api << ": expanded MatMul column count exceeds int range.";
    return MLUOP_STATUS_NOT_SUPPORTED;
  }
  const int n0 = fft_plan->n[0];
  size_t row_bytes = 0, column_bytes = 0;
  CHECK_RETURN(api,
               fftGet2dMatMulWorkspaceSize(handle, row_bytes, row_m, row_k,
                                           static_cast<int>(row_n), n0,
                                           fft_plan->execution_dtype, api));
  CHECK_RETURN(api,
               fftGet2dMatMulWorkspaceSize(handle, column_bytes, n0 * 2, n0,
                                           static_cast<int>(column_n), 0,
                                           fft_plan->execution_dtype, api));
  fft_plan->matmul_addrs.internal_workspace_size =
      std::max(row_bytes, column_bytes);
  return MLUOP_STATUS_SUCCESS;
}

static mluOpStatus_t computeC2C2DResourceSize(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan) {
  size_t workspace_size = 0;
  size_t reservespace_size = 0;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;
  int n0_ori = fft_plan->n[0];
  int n1_ori = fft_plan->n[1];
  if (fft_plan->bluestein_2d_column) {
    n0_ori = fft_plan->PAD_N0;
  }
  if (fft_plan->bluestein_2d_row) {
    n1_ori = fft_plan->PAD_N1;
  }

  const size_t size_limit = std::numeric_limits<size_t>::max();
  const auto checked_multiply = [size_limit](size_t &value, size_t factor) {
    if (factor != 0 && value > size_limit / factor) return false;
    value *= factor;
    return true;
  };
  size_t buffer_size = batch;
  if (!checked_multiply(buffer_size, in_c_dtype_size) ||
      !checked_multiply(buffer_size, n0_ori) ||
      !checked_multiply(buffer_size, n1_ori)) {
    return MLUOP_STATUS_NOT_SUPPORTED;
  }
  size_t buffer_count = 0;

  const size_t twiddles_size = fft_plan->twiddles_used_bytes;
  const size_t twiddles_size_2d = fft_plan->twiddles_2d_used_bytes;

  if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    const int n1 = fft_plan->n[1];
    CHECK_RETURN("[mluOpMakeFFTPlanMany]",
                 compute2DMatmulWorkspaceSize(handle, fft_plan, n1 * 2, n1,
                                              int64_t(batch) * 2,
                                              int64_t(n1) * 2 * batch));
    reservespace_size = (in_c_dtype_size * n0_ori * n0_ori +
                         in_c_dtype_size * n1_ori * n1_ori) *
                        2; /* DFT matrix */
    buffer_count = 6;
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    reservespace_size = sizeof(int) * FFT_MAXFACTORS * 2 +
                        (twiddles_size + twiddles_size_2d) * 2 +
                        FFT_DFT_GDRAM_BYTES * 4;
    buffer_count = 2;
    buffer_count += (fft_plan->is_input_contiguous &&
                     fft_plan->inembed[0] <= fft_plan->n[0] &&
                     fft_plan->inembed[1] <= fft_plan->n[1])
                        ? 0
                        : 1;
    buffer_count += fft_plan->is_output_contiguous ? 0 : 1;
  }

  if (fft_plan->n[0] > fft_plan->inembed[0] ||
      fft_plan->n[1] > fft_plan->inembed[1]) {
    ++buffer_count;  // input_pad_addr
  }

  workspace_size = buffer_size;
  if (!checked_multiply(workspace_size, buffer_count)) {
    return MLUOP_STATUS_NOT_SUPPORTED;
  }

  if (fft_plan->bluestein_fft) {
    // Widen before adding the two int lengths; then check byte counts and
    // accumulation independently of the execution-time tensor element limit.
    size_t chirpz_size =
        size_t(fft_plan->PAD_N0) + size_t(fft_plan->PAD_N1);
    size_t bs_input_size = fft_plan->PAD_N0;
    if (!checked_multiply(chirpz_size, in_c_dtype_size) ||
        !checked_multiply(bs_input_size, fft_plan->PAD_N1) ||
        !checked_multiply(bs_input_size, in_c_dtype_size)) {
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
    // Chirp and auxiliary signal have equal sizes, as do the two FFT buffers.
    for (const size_t bytes : {chirpz_size, chirpz_size, bs_input_size,
                               bs_input_size}) {
      if (bytes > size_limit - workspace_size) {
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
      workspace_size += bytes;
    }
  }
  fft_plan->workspace_size = workspace_size;
  fft_plan->reservespace_size = reservespace_size;

  return MLUOP_STATUS_SUCCESS;
}

static mluOpStatus_t computeC2R1DButterflyResourceSize(
    mluOpHandle_t handle, mluOpFFTPlan_t fft_plan, const int nfft) {
  size_t workspace_size = 0;
  size_t reservespace_size = 0;

  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  size_t in_c_dtype_size = mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;

  size_t buffer_size = batch * in_c_dtype_size * nfft;

  workspace_size = buffer_size * 2;
  workspace_size += (fft_plan->is_input_contiguous &&
                     fft_plan->inembed[0] <= FFT_HALF(nfft))
                        ? 0
                        : buffer_size;
  workspace_size +=
      (fft_plan->is_output_contiguous && fft_plan->n[0] <= fft_plan->onembed[0])
          ? 0
          : buffer_size;

  size_t twiddles_size = in_c_dtype_size * nfft * 2;
  reservespace_size = sizeof(int) * (FFT_MAXFACTORS) + twiddles_size * 2 +
                      FFT_DFT_GDRAM_BYTES * 2;

  if (fft_plan->inembed[0] < FFT_HALF(nfft)) {
    workspace_size += buffer_size;  // input_pad_addr
  }
  fft_plan->workspace_size = workspace_size;
  fft_plan->reservespace_size = reservespace_size;

  return MLUOP_STATUS_SUCCESS;
}
static mluOpStatus_t computeC2R2DResourceSize(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan,
                                              const int n0_ori,
                                              const int n1_ori) {
  size_t workspace_size = 0, reservespace_size = 0;

  mluOpDataType_t out_c_dtype = fft_plan->output_dtype;
  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  size_t complex_dtype_size =
      (mluOpDataTypeBytes(out_c_dtype) > mluOpDataTypeBytes(in_c_dtype))
          ? mluOpDataTypeBytes(out_c_dtype)
          : mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;
  size_t buffer_size = batch * complex_dtype_size * n0_ori * n1_ori;

  const size_t twiddles_size = fft_plan->twiddles_used_bytes;
  const size_t twiddles_size_2d = fft_plan->twiddles_2d_used_bytes;

  if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    const int width = FFT_HALF(n1_ori) * 2;
    CHECK_RETURN("[mluOpMakeFFTPlanMany]",
                 compute2DMatmulWorkspaceSize(handle, fft_plan, n1_ori, width,
                                              batch, int64_t(width) * batch));
    reservespace_size =
        complex_dtype_size * n0_ori * n0_ori * 2 +
        complex_dtype_size * n1_ori * n1_ori * 2; /* DFT matrix */
    workspace_size = complex_dtype_size * n1_ori * n0_ori * batch * 6;
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    reservespace_size = sizeof(int) * FFT_MAXFACTORS * 2 + twiddles_size +
                        twiddles_size_2d + FFT_DFT_GDRAM_BYTES * 2;
    workspace_size = buffer_size * 2;
    workspace_size += (fft_plan->is_input_contiguous &&
                       fft_plan->inembed[0] <= fft_plan->n[0] &&
                       fft_plan->inembed[1] <= fft_plan->n[1] / 2 + 1)
                          ? 0
                          : buffer_size;
    workspace_size += (fft_plan->is_output_contiguous) ? 0 : buffer_size;
    workspace_size += buffer_size;
  }

  if (fft_plan->n[0] > fft_plan->inembed[0] ||
      FFT_HALF(fft_plan->n[1]) > fft_plan->inembed[1]) {
    workspace_size += buffer_size;
  }
  fft_plan->workspace_size = workspace_size;
  fft_plan->reservespace_size = reservespace_size;

  return MLUOP_STATUS_SUCCESS;
}
static mluOpStatus_t computeR2C2DResourceSize(mluOpHandle_t handle,
                                              mluOpFFTPlan_t fft_plan,
                                              const int n0_ori,
                                              const int n1_ori) {
  size_t workspace_size = 0, reservespace_size = 0;

  mluOpDataType_t out_c_dtype = fft_plan->output_dtype;
  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  size_t complex_dtype_size =
      (mluOpDataTypeBytes(out_c_dtype) > mluOpDataTypeBytes(in_c_dtype))
          ? mluOpDataTypeBytes(out_c_dtype)
          : mluOpDataTypeBytes(in_c_dtype);

  int batch = fft_plan->batch;
  size_t buffer_size = batch * complex_dtype_size * n0_ori * n1_ori;

  const size_t twiddles_size = fft_plan->twiddles_used_bytes;
  const size_t twiddles_size_2d = fft_plan->twiddles_2d_used_bytes;

  if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    const int width = FFT_HALF(n1_ori) * 2;
    CHECK_RETURN("[mluOpMakeFFTPlanMany]",
                 compute2DMatmulWorkspaceSize(handle, fft_plan, width, n1_ori,
                                              batch, int64_t(width) * batch));
    reservespace_size =
        complex_dtype_size * n0_ori * n0_ori * 2 +
        complex_dtype_size * n1_ori * n1_ori * 2; /* DFT matrix */
    workspace_size = complex_dtype_size * n1_ori * n0_ori * batch * 6;
  } else if (fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    reservespace_size = sizeof(int) * FFT_MAXFACTORS * 2 + twiddles_size +
                        twiddles_size_2d + FFT_DFT_GDRAM_BYTES * 2;
    workspace_size = buffer_size * 2;
    workspace_size += (fft_plan->is_input_contiguous &&
                       fft_plan->inembed[0] <= fft_plan->n[0] &&
                       fft_plan->inembed[1] <= fft_plan->n[1])
                          ? 0
                          : buffer_size;
    workspace_size += (fft_plan->is_output_contiguous) ? 0 : buffer_size;
  }

  if (fft_plan->n[0] > fft_plan->inembed[0] ||
      fft_plan->n[1] > fft_plan->inembed[1]) {
    workspace_size += buffer_size;
  }
  fft_plan->workspace_size = workspace_size;
  fft_plan->reservespace_size = reservespace_size;

  return MLUOP_STATUS_SUCCESS;
}

mluOpStatus_t checkAndSetFFTPara(
    mluOpHandle_t handle, mluOpFFTPlan_t fft_plan,
    mluOpTensorDescriptor_t input_desc, mluOpTensorDescriptor_t output_desc,
    const int rank, const int *n, size_t *reservespace_size,
    size_t *workspace_size) {
  // bad param check
  const std::string api = "[mluOpMakeFFTPlanMany]";
  PARAM_CHECK_NE(api, handle, nullptr);
  if (fft_plan == nullptr) {
    LOG(ERROR) << api + ": plan is not allocated.";
    return MLUOP_STATUS_NOT_INITIALIZED;
  }
  PARAM_CHECK_NE(api, input_desc, nullptr);
  PARAM_CHECK_NE(api, output_desc, nullptr);
  PARAM_CHECK_NE(api, n, nullptr);
  PARAM_CHECK_NE(api, reservespace_size, nullptr);
  PARAM_CHECK_NE(api, workspace_size, nullptr);

  // plan rank can only be 1, 2, 3
  if (rank < 1 || rank > FFT_DIM_MAX) {
    LOG(ERROR) << api + ": invalid rank, should be 1, 2 or 3. Now is "
               << rank << ".";
    return MLUOP_STATUS_BAD_PARAM;
  }
  for (auto i = 0; i < rank; i++) {
    if (n[i] <= 0) {
      LOG(ERROR)
          << api +
                 ": fourier transform length should be greater than 0. Now n["
          << i << "] is " << n[i] << ".";
      return MLUOP_STATUS_BAD_PARAM;
    }
  }
  fft_plan->rank = rank;
  for (auto i = 0; i < rank; i++) {
    fft_plan->n[i] = n[i];
  }

  // dimension check
  fft_plan->idim = input_desc->getDim();
  fft_plan->odim = output_desc->getDim();
  fft_plan->inum = mluOpGetTensorElementNum(input_desc);
  fft_plan->onum = mluOpGetTensorElementNum(output_desc);
  PARAM_CHECK_GT(api, input_desc->getDim(), 0);
  PARAM_CHECK_EQ(api, fft_plan->idim, fft_plan->odim,
                 ": input and output dimension mismatch.");

  if (!(fft_plan->idim == rank || fft_plan->idim == rank + 1)) {
    LOG(ERROR) << api << ": invalid input dimension, should be "
               << rank << " or " << rank + 1 << ". Now is " << fft_plan->idim
               << ".";
    return MLUOP_STATUS_BAD_PARAM;
  }

  // Plan dimensions are int; validate before narrowing, without imposing
  // limits for expansions that the selected execution path may never perform.
  for (const auto desc : {input_desc, output_desc}) {
    for (int i = 0; i < desc->getDim(); ++i) {
      if (desc->getDimIndex(i) > std::numeric_limits<int>::max()) {
        LOG(ERROR) << api << ": FFT dimension exceeds int range.";
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
    }
  }

  // batch check
  if (fft_plan->idim == rank) {
    fft_plan->batch = 1;
  } else {  // idim == rank + 1
    fft_plan->batch = input_desc->getDimIndex(0);
    PARAM_CHECK_EQ(api, fft_plan->batch, output_desc->getDimIndex(0),
                   ": batch size mismatch.");
  }

  // The FFT Struct is designed after cufftXtMakePlanMany.
  // An element of coordinates [z, y, x] in signal number b in the batch will
  // be associated with the following addresses in the memory
  // 1-D:
  //   input[b * idist + x * istride]
  //   output[b * odist + x * ostride]
  // 2-D:
  //   input[b * idist + (x * inembed[1] + y) * istride]
  //   output[b * odist + (x * onembed[1] + y) * istride]
  // 3-D:
  //   input[b * idist + ((x * inembed[1] + y) * inembed[2] + z) * istride]
  //   output[b * odist + ((x * onembed[1] + y) * onembed[2] + z) * ostride]
  // Thus, cufft and fftw advanced data layout is a subset of mluOp advanced
  // data layout with tensor dim strides. 2-D and 3-D should pay attention.
  // stride check, if an in-place fft is adopted check, `istride` should be
  // equal to `ostride`.
  // Plan stride fields are int; validate before narrowing descriptor values.
  for (const auto desc : {input_desc, output_desc}) {
    for (int i = 0; i < desc->getDim(); ++i) {
      const int64_t stride = desc->getStrideIndex(i);
      if (stride < std::numeric_limits<int>::min() ||
          stride > std::numeric_limits<int>::max()) {
        LOG(ERROR) << api << ": tensor stride exceeds the FFT int range.";
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
    }
  }
  fft_plan->istride = input_desc->getStrideIndex(fft_plan->idim - 1);
  fft_plan->ostride = output_desc->getStrideIndex(fft_plan->odim - 1);

  PARAM_CHECK_GE(api, fft_plan->istride, 0,
                 ": input stride should be greater than or equal to 0.");
  PARAM_CHECK_GE(api, fft_plan->ostride, 0,
                 ": output stride should be greater than or equal to 0.");

  for (auto i = 0; i < fft_plan->rank; i++) {
    fft_plan->inembed[i] = input_desc->getDimIndex(fft_plan->idim - rank + i);
    fft_plan->onembed[i] = output_desc->getDimIndex(fft_plan->odim - rank + i);
  }
  for (auto i = 0; i < fft_plan->idim; i++) {
    fft_plan->in_stride[i] = input_desc->getStrideIndex(i);
  }
  for (auto i = 0; i < fft_plan->odim; i++) {
    fft_plan->out_stride[i] = output_desc->getStrideIndex(i);
  }
  if (fft_plan->idim == rank + 1) {
    fft_plan->idist = input_desc->getStrideIndex(0);
    fft_plan->odist = output_desc->getStrideIndex(0);
  } else {  // batch == 1
    if (mluOpGetTensorElementNum(input_desc) >
            static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        mluOpGetTensorElementNum(output_desc) >
            static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      LOG(ERROR) << api
                 << ": implicit batch distance exceeds the FFT int range.";
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
    fft_plan->idist = mluOpGetTensorElementNum(input_desc) / fft_plan->batch;
    fft_plan->odist = mluOpGetTensorElementNum(output_desc) / fft_plan->batch;
  }
  fft_plan->is_input_contiguous = !mluop::ifNeedTensorStrideProcess(input_desc);
  fft_plan->is_output_contiguous =
      !mluop::ifNeedTensorStrideProcess(output_desc);

  // dtype check
  mluOpDataType_t input_dtype = input_desc->getDtype();
  mluOpDataType_t output_dtype = output_desc->getDtype();
  const mluOpDataType_t f_c_dtype = MLUOP_DTYPE_COMPLEX_FLOAT;
  const mluOpDataType_t f_r_dtype = MLUOP_DTYPE_FLOAT;
  const mluOpDataType_t hf_c_dtype = MLUOP_DTYPE_COMPLEX_HALF;
  const mluOpDataType_t hf_r_dtype = MLUOP_DTYPE_HALF;
  if (input_dtype == hf_r_dtype && output_dtype == hf_c_dtype) {
    fft_plan->fft_type = CNFFT_HALF2COMPLEX_HALF;
  } else if (input_dtype == hf_c_dtype && output_dtype == hf_c_dtype) {
    fft_plan->fft_type = CNFFT_COMPLEX_HALF2COMPLEX_HALF;
  } else if (input_dtype == hf_c_dtype && output_dtype == hf_r_dtype) {
    fft_plan->fft_type = CNFFT_COMPLEX_HALF2HALF;
  } else if (input_dtype == f_r_dtype && output_dtype == f_c_dtype) {
    fft_plan->fft_type = CNFFT_FLOAT2COMPLEX_FLOAT;
  } else if (input_dtype == f_c_dtype && output_dtype == f_c_dtype) {
    fft_plan->fft_type = CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT;
  } else if (input_dtype == f_c_dtype && output_dtype == f_r_dtype) {
    fft_plan->fft_type = CNFFT_COMPLEX_FLOAT2FLOAT;
  } else {
    LOG(ERROR) << api
               << ": invalid data type combination. Now input data type is "
               << mluOpGetNameOfDataType(input_dtype)
               << ", and output data type is "
               << mluOpGetNameOfDataType(output_dtype) << ".";
    return MLUOP_STATUS_BAD_PARAM;
  }

  fft_plan->input_dtype = input_desc->getDtype();
  fft_plan->output_dtype = output_desc->getDtype();
  fft_plan->execution_dtype = input_desc->getOnchipDtype();

  VLOG(5) << "input data type: "
          << mluOpGetNameOfDataType(fft_plan->input_dtype);
  VLOG(5) << "output data type: "
          << mluOpGetNameOfDataType(fft_plan->output_dtype);
  VLOG(5) << "execution data type: "
          << mluOpGetNameOfDataType(fft_plan->execution_dtype);

  // Only the R2C last dimension is reduced; all preceding output dimensions
  // must match the requested transform, regardless of the execution strategy.
  for (int dim = 0; dim < rank - 1; ++dim) {
    PARAM_CHECK_EQ(api, fft_plan->n[dim], fft_plan->onembed[dim],
                   ": output transform dimension does not match FFT length.");
  }

  switch (fft_plan->fft_type) {
    // r2c
    case CNFFT_HALF2COMPLEX_HALF:
    case CNFFT_FLOAT2COMPLEX_FLOAT: {
      PARAM_CHECK_EQ(api, fft_plan->n[rank - 1] / 2 + 1,
                     fft_plan->onembed[rank - 1],
                     ": the signal lengths of fft and output last dimention "
                     "mismatch in R2C.");
    }; break;
    // c2c
    case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT: {
      PARAM_CHECK_EQ(api, fft_plan->n[rank - 1],
                     fft_plan->onembed[rank - 1],
                     ": the signal lengths of fft and output last dimention "
                     "mismatch in C2C.");
    }; break;
    // c2r
    case CNFFT_COMPLEX_HALF2HALF:
    case CNFFT_COMPLEX_FLOAT2FLOAT: {
      PARAM_CHECK_EQ(api, fft_plan->n[rank - 1],
                     fft_plan->onembed[rank - 1],
                     ": the signal lengths of fft and output last dimention "
                     "mismatch in C2R.");
    }; break;
    default: {
      LOG(ERROR) << api << ": invalid fft type.";
      return MLUOP_STATUS_BAD_PARAM;
    }
  }

  mluOpDataType_t execution_dtype = fft_plan->execution_dtype;
  switch (fft_plan->fft_type) {
    // half
    case CNFFT_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_HALF2HALF: {
      if (supportFloatConv(handle)) {
        if (!(execution_dtype == hf_r_dtype ||
              execution_dtype == MLUOP_DTYPE_INT16)) {
          LOG(ERROR) << api << ": invalid execution dtype "
                     << mluOpGetNameOfDataType(fft_plan->execution_dtype)
                     << ".";
          return MLUOP_STATUS_BAD_PARAM;
        }
      } else {
        if (!(execution_dtype == MLUOP_DTYPE_INT16)) {
          LOG(ERROR) << api << ": invalid execution dtype "
                     << mluOpGetNameOfDataType(fft_plan->execution_dtype)
                     << ".";
          return MLUOP_STATUS_BAD_PARAM;
        }
      }
    }; break;
    // float
    case CNFFT_FLOAT2COMPLEX_FLOAT:
    case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT:
    case CNFFT_COMPLEX_FLOAT2FLOAT: {
      if (supportFloatConv(handle)) {
        if (!(execution_dtype == f_r_dtype ||
              execution_dtype == MLUOP_DTYPE_INT31)) {
          LOG(ERROR) << api << ": invalid execution dtype "
                     << mluOpGetNameOfDataType(fft_plan->execution_dtype)
                     << ".";
          return MLUOP_STATUS_BAD_PARAM;
        }
      } else {
        if (!(execution_dtype == MLUOP_DTYPE_INT31)) {
          LOG(ERROR) << api << ": invalid execution dtype "
                     << mluOpGetNameOfDataType(fft_plan->execution_dtype)
                     << ".";
          return MLUOP_STATUS_BAD_PARAM;
        }
      }
    }; break;
    default: {
      LOG(ERROR) << api << ": invalid execution dtype.";
      return MLUOP_STATUS_BAD_PARAM;
    }
  }

  // unsupported param
  if (fft_plan->rank != 1 && fft_plan->rank != 2) {
    LOG(ERROR) << api
               << ": 3-dimensional FFT are not supported currently.";
    return MLUOP_STATUS_NOT_SUPPORTED;
  }

  if (fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF ||
      fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF ||
      fft_plan->fft_type == CNFFT_COMPLEX_HALF2COMPLEX_HALF) {
    if ((n[rank - 1] & (n[rank - 1] - 1)) != 0) {
      LOG(ERROR) << api
                 << ": the signal lengths of half-precision FFT are"
                 << " restriced to power of two only, but now is " << n[0]
                 << ".";
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
  }

  VLOG(5) << api << " Finished checking and setting FFT parameters.";
  return MLUOP_STATUS_SUCCESS;
}

mluOpStatus_t getFFTGenCaseDesc(mluOpFFTPlan_t fft_plan,
                                mluOpTensorDescriptor_t input_desc,
                                mluOpTensorDescriptor_t output_desc) {
  // create input and output descriptor for gen_case
  // because mluOpExecFFT don't have input and output descriptor
  const std::string api = "[mluOpMakeFFTPlanMany]";
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      fft_input_desc;
  FFTScopedResource<mluOpTensorDescriptor_t, mluOpDestroyTensorDescriptor>
      fft_output_desc;
  CHECK_RETURN(api, mluOpCreateTensorDescriptor(fft_input_desc.getAddress()));
  CHECK_RETURN(api, mluOpCreateTensorDescriptor(fft_output_desc.getAddress()));
  CHECK_RETURN(api,
               mluOpSetTensorDescriptorEx_v2(
                   fft_input_desc, input_desc->getLayout(),
                   input_desc->getDtype(), input_desc->getDim(),
                   input_desc->getDims(), input_desc->getStrides()));
  CHECK_RETURN(api,
               mluOpSetTensorDescriptorOnchipDataType(
                   fft_input_desc, input_desc->getOnchipDtype()));
  CHECK_RETURN(api,
               mluOpSetTensorDescriptorEx_v2(
                   fft_output_desc, output_desc->getLayout(),
                   output_desc->getDtype(), output_desc->getDim(),
                   output_desc->getDims(), output_desc->getStrides()));
  if (fft_plan->input_desc) {
    CHECK_RETURN(api, mluOpDestroyTensorDescriptor(fft_plan->input_desc));
    fft_plan->input_desc = nullptr;
  }
  if (fft_plan->output_desc) {
    CHECK_RETURN(api, mluOpDestroyTensorDescriptor(fft_plan->output_desc));
    fft_plan->output_desc = nullptr;
  }
  fft_plan->input_desc = fft_input_desc.release();
  fft_plan->output_desc = fft_output_desc.release();

  return MLUOP_STATUS_SUCCESS;
}

// Return the remainder that cannot be decomposed into radices in [2, 64].
// Keep the descending radix order used by the original planner.
static int getFFTUnsupportedFactor(int length) {
  while (length > 1) {
    int radix = 64;
    for (; radix > 1; --radix) {
      if (length % radix == 0) {
        length /= radix;
        break;
      }
    }
    if (radix == 1) {
      return length;
    }
  }
  return 0;
}

mluOpStatus_t getFFTStrategy(mluOpHandle_t handle, mluOpFFTPlan_t fft_plan,
                             const int rank, const int *n) {
  const std::string api = "[mluOpMakeFFTPlanMany]";

  // 1. Detect unsupported factors. For 2D, the row remainder takes precedence.
  fft_plan->prime = getFFTUnsupportedFactor(n[0]);
  if (rank != 1) {
    if (fft_plan->prime) {
      fft_plan->bluestein_2d_column = true;
    }
    const int row_factor = getFFTUnsupportedFactor(n[1]);
    if (row_factor) {
      fft_plan->prime = row_factor;
      fft_plan->bluestein_2d_row = true;
    }
  }

  if (fft_plan->prime && rank == 2 &&
      fft_plan->fft_type != CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT) {
    LOG(ERROR) << api << ": Only supports FFT2d sizes with factors"
               << " decomposed within the range of 2 to 64.";
    return MLUOP_STATUS_NOT_SUPPORTED;
  }

  // 2. Select Bluestein when the original C2C path cannot handle the length.
  if (fft_plan->prime && rank == 1 &&
      fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT) {
    selectFFTStrategy(handle, fft_plan, api);
    const int matmul_limit = handle->arch > MLUOP_MLU370
                                 ? FFT_L_LIMIT_MATMUL_500
                                 : FFT_L_LIMIT_MATMUL_300;
    if ((fft_plan->fft_strategy == CNFFT_FUNC_MATMUL &&
         fft_plan->n[0] > matmul_limit) ||
        fft_plan->L > FFT_L_LIMIT) {
      fft_plan->bluestein_fft = true;
    }
  }
  if (fft_plan->prime && rank == 2 &&
      (fft_plan->bluestein_2d_column || fft_plan->bluestein_2d_row)) {
    fft_plan->bluestein_fft = true;
  }

  // 3. Set padding before applying the legacy policy overrides below.
  if (fft_plan->bluestein_fft) {
    if (rank == 1) {
      const int64_t pad_n = getPadN(fft_plan->n[0]);
      if (pad_n > std::numeric_limits<int>::max()) {
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
      fft_plan->PAD_N0 = static_cast<int>(pad_n);
      fft_plan->PAD_N1 = 0;
    } else if (rank == 2 &&
               (fft_plan->bluestein_2d_column || fft_plan->bluestein_2d_row)) {
      const int64_t pad_n0 = fft_plan->bluestein_2d_column
                                ? getPadN(fft_plan->n[0])
                                : fft_plan->n[0];
      const int64_t pad_n1 = fft_plan->bluestein_2d_row
                                ? getPadN(fft_plan->n[1])
                                : fft_plan->n[1];
      if (pad_n0 > std::numeric_limits<int>::max() ||
          pad_n1 > std::numeric_limits<int>::max()) {
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
      fft_plan->PAD_N0 = static_cast<int>(pad_n0);
      fft_plan->PAD_N1 = static_cast<int>(pad_n1);
    }
  }

  // 4. prime is ultimately a policy flag, not the unsupported factor itself.
  const bool is_half = fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF ||
                       fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF ||
                       fft_plan->fft_type == CNFFT_COMPLEX_HALF2COMPLEX_HALF;
  const bool is_real_float = fft_plan->fft_type == CNFFT_FLOAT2COMPLEX_FLOAT ||
                             fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2FLOAT;
  if (is_half || n[0] == 1) {
    fft_plan->prime = 1;
  }
  if (is_real_float && rank == 1 && n[0] < 512) {
    fft_plan->prime = 1;
  }
  fft_plan->prime =
      fft_plan->prime ||
      (rank == 1 && (n[0] <= 2 || n[0] == 400 || n[0] == 512 || n[0] == 48000));
  // 5. Finalize the strategy consumed by the plan builders. The small-radix
  // 1D path is selected by prime == 0 (or C2C Bluestein), not fft_strategy.
  if (rank == 1 && fft_plan->prime &&
      !((fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT ||
         fft_plan->fft_type == CNFFT_COMPLEX_HALF2COMPLEX_HALF) &&
        fft_plan->bluestein_fft)) {
    // Keep the selection formerly performed by the 1D policies,
    // including its updates to m, L, s and L_sub.
    CHECK_RETURN(api,
                 selectFFTStrategy(handle, fft_plan, api));
    const int matmul_limit = handle->arch > MLUOP_MLU370
                                 ? FFT_L_LIMIT_MATMUL_500
                                 : FFT_L_LIMIT_MATMUL_300;
    switch (fft_plan->fft_strategy) {
      case CNFFT_FUNC_MATMUL:
        if (fft_plan->n[0] > matmul_limit) {
          LOG(ERROR) << api << ": FFT1d CNFFT_FUNC_MATMUL length > "
                     << matmul_limit << " is not supported currently.";
          return MLUOP_STATUS_NOT_SUPPORTED;
        }
        break;
      case CNFFT_FUNC_COOLEY_TUKEY:
      case CNFFT_FUNC_STOCKHAM:
        if (fft_plan->L > FFT_L_LIMIT) {
          LOG(ERROR)
              << api
              << ": FFT1d n = L * 2^m and L > 4096 is not supported currently.";
          return MLUOP_STATUS_NOT_SUPPORTED;
        }
        break;
      default:
        return MLUOP_STATUS_NOT_SUPPORTED;
    }
  } else if (rank == 2) {
    fft_plan->is_batch_contiguous =
        (fft_plan->idist == 1 && fft_plan->odist == 1);
    const bool is_r2c = fft_plan->fft_type == CNFFT_FLOAT2COMPLEX_FLOAT ||
                        fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF;
    const bool is_c2r = fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2FLOAT ||
                        fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF;
    const int input_width = is_c2r ? fft_plan->n[1] / 2 + 1 : fft_plan->n[1];
    const int output_width = is_r2c ? fft_plan->n[1] / 2 + 1 : fft_plan->n[1];
    // Matmul consumes physical [row][column][batch] storage directly.
    // Ignore unused singleton-axis strides, but check both transform axes
    // independently for input and output (their real-FFT widths differ).
    const auto has_many_dist1_layout = [](const int *strides, int dims,
                                          int rows, int width, int batch) {
      return (rows == 1 ||
              strides[dims - 2] == static_cast<int64_t>(width) * batch) &&
             (width == 1 || strides[dims - 1] == batch);
    };
    const bool use_many_dist1 =
        fft_plan->is_batch_contiguous && fft_plan->istride == fft_plan->batch &&
        fft_plan->inembed[0] == fft_plan->n[0] &&
        fft_plan->onembed[0] == fft_plan->n[0] &&
        fft_plan->inembed[1] == input_width &&
        fft_plan->onembed[1] == output_width &&
        has_many_dist1_layout(fft_plan->in_stride, fft_plan->idim,
                              fft_plan->n[0], input_width, fft_plan->batch) &&
        has_many_dist1_layout(fft_plan->out_stride, fft_plan->odim,
                              fft_plan->n[0], output_width, fft_plan->batch) &&
        fft_plan->n[0] < 200 && fft_plan->n[1] < 200;
    fft_plan->fft_strategy = use_many_dist1 ? CNFFT_FUNC_MANY_DIST1_2D
                                            : CNFFT_FUNC_TWO_LEVEL_STOCKHAM;
    // MANY_DIST1_2D passes execution_dtype as the tensor storage type to
    // MatMul and to the merge kernels. Quantized types cannot reinterpret the
    // existing half/float input and DFT tables without a conversion path.
    if (fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
      const auto storage_dtype = is_half ? MLUOP_DTYPE_HALF : MLUOP_DTYPE_FLOAT;
      if (fft_plan->execution_dtype != storage_dtype) {
        LOG(ERROR)
            << api
            << ": MANY_DIST1_2D requires execution dtype to match the "
               "real input storage type; quantized 2D FFT is not supported.";
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
    }
    // Only the two-level butterfly path interprets half data as float.
    // Keep the MANY_DIST1_2D half path for layouts accepted above.
    if (is_half && fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
      LOG(ERROR) << api
                 << ": half-precision 2D FFT with TWO_LEVEL_STOCKHAM is not "
                    "supported.";
      return MLUOP_STATUS_NOT_SUPPORTED;
    }
  }
  return MLUOP_STATUS_SUCCESS;
}

// Preserve the factor metadata previously filled by the host twiddle builders.
// Compute offsets without allocating or generating the twiddle table.
static mluOpStatus_t computeFFTTwiddleLayout(int *factors, bool is_r2c,
                                             bool is_c2r, size_t &bytes) {
  int64_t offset = 0;  // complex elements
  for (int stage = 2; stage <= factors[0]; ++stage) {
    const int butterflies = factors[5 * stage + 2];
    const int count = is_r2c ? butterflies / 2 + 1
                             : (is_c2r ? butterflies / 2 + 1 : butterflies);
    offset += static_cast<int64_t>(count) * (factors[5 * stage] - 1);
  }
  for (int stage = 1; stage <= factors[0]; ++stage) {
    const int small_offset = factors[5 * stage + 4];
    // Factors retain int offsets in complex elements and int byte counts.
    if (offset > std::numeric_limits<int>::max())
      return MLUOP_STATUS_NOT_SUPPORTED;
    factors[small_offset + 1] = static_cast<int>(offset);
    for (int small_stage = 2; small_stage <= factors[small_offset];
         ++small_stage) {
      const int radix = factors[small_offset + 4 * small_stage];
      const int butterflies = factors[small_offset + 4 * small_stage + 2];
      const int count =
          is_r2c && stage == 1 ? butterflies / 2 + 1 : butterflies;
      offset += static_cast<int64_t>(count) * (radix - 1);
    }
    const int64_t stage_bytes =
        (offset - factors[small_offset + 1]) * sizeof(float) * 2;
    if (stage_bytes > std::numeric_limits<int>::max())
      return MLUOP_STATUS_NOT_SUPPORTED;
    factors[small_offset + 2] = static_cast<int>(stage_bytes);
  }
  bytes = static_cast<size_t>(offset) * sizeof(float) * 2;
  return MLUOP_STATUS_SUCCESS;
}

// Check the original DFT table support limits once, after factorization.
static mluOpStatus_t checkFFTDftFactors(const int *factors) {
  bool seen[FFT_MAX_SMALL_RADIX + 1] = {};
  int count = 0;
  for (int large = 1; large <= factors[0]; ++large) {
    const int start = factors[5 * large + 4];
    for (int small = 1; small <= factors[start]; ++small) {
      const int radix = factors[start + 4 * small];
      if (radix < 1 || radix > FFT_MAX_SMALL_RADIX)
        return MLUOP_STATUS_NOT_SUPPORTED;
      if (!seen[radix]) {
        seen[radix] = true;
        if (++count >= MAX_DFT_MATRIX_NR) return MLUOP_STATUS_NOT_SUPPORTED;
      }
    }
  }
  return MLUOP_STATUS_SUCCESS;
}

// Compute sizes and host factors. Device kernels generate twiddles and DFTs.
mluOpStatus_t computeResourceByStrategy(mluOpHandle_t handle,
                                        mluOpFFTPlan_t fft_plan, const int rank,
                                        const int *n) {
  const std::string api = "[mluOpMakeFFTPlanMany]";
  fft_plan->matmul_addrs.internal_workspace_size = 0;
  fft_plan->matmul_addrs.internal_workspace_addr = nullptr;
  fft_plan->matmul_addrs.internal_workspace_offset = 0;
  const bool is_r2c = fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF ||
                      fft_plan->fft_type == CNFFT_FLOAT2COMPLEX_FLOAT;
  const bool is_c2r = fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF ||
                      fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2FLOAT;
  const bool is_c2c = !is_r2c && !is_c2r;
  const bool use_butterfly =
      rank == 1 && (!fft_plan->prime || (is_c2c && fft_plan->bluestein_fft));
  const bool need_factors =
      use_butterfly ||
      (rank == 2 && fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM);

  if (use_butterfly && is_c2c) {
    fft_plan->is_batch_contiguous = fft_plan->idist == 1 &&
                                    fft_plan->odist == 1 &&
                                    fft_plan->inembed[0] == fft_plan->n[0] &&
                                    fft_plan->onembed[0] == fft_plan->n[0] &&
                                    fft_plan->istride == fft_plan->batch &&
                                    fft_plan->ostride == fft_plan->batch;
  }

  if (need_factors) {
    if (fft_plan->factors == nullptr) {
      int *factors = new (std::nothrow) int[FFT_MAXFACTORS]();
      PARAM_CHECK_NE(api, factors, nullptr);
      fft_plan->factors = factors;
    }

    if (rank == 1) {
      const int length =
          is_c2c && fft_plan->bluestein_fft ? fft_plan->PAD_N0 : n[0];
      const int row_major =
          !is_c2c || fft_plan->bluestein_fft || !fft_plan->is_batch_contiguous;
      CHECK_RETURN(api,
                   fftTwoStepFactor(handle, fft_plan, length, fft_plan->factors,
                                    row_major, fft_plan->fft_type));
    } else {
      if (fft_plan->factors_2d == nullptr) {
        int *factors_2d = new (std::nothrow) int[FFT_MAXFACTORS]();
        PARAM_CHECK_NE(api, factors_2d, nullptr);
        fft_plan->factors_2d = factors_2d;
      }
      const int rows =
          is_c2c && fft_plan->bluestein_2d_column ? fft_plan->PAD_N0 : n[0];
      const int columns =
          is_c2c && fft_plan->bluestein_2d_row ? fft_plan->PAD_N1 : n[1];
      const int column_type =
          is_c2c ? fft_plan->fft_type : CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT;
      CHECK_RETURN(
          api, fftTwoStepFactor(handle, fft_plan, columns, fft_plan->factors, 1,
                                fft_plan->fft_type));
      CHECK_RETURN(api, fftTwoStepFactor(handle, fft_plan, rows,
                                         fft_plan->factors_2d, 0, column_type));
    }
    CHECK_RETURN(api, checkFFTDftFactors(fft_plan->factors));
    if (rank == 2) {
      CHECK_RETURN(api, checkFFTDftFactors(fft_plan->factors_2d));
      CHECK_RETURN(api,
                   computeFFTTwiddleLayout(fft_plan->factors_2d, false, false,
                                           fft_plan->twiddles_2d_used_bytes));
    }
    CHECK_RETURN(api, computeFFTTwiddleLayout(fft_plan->factors, is_r2c, is_c2r,
                                              fft_plan->twiddles_used_bytes));
  }

  const auto compute_sizes = [&]() -> mluOpStatus_t {
    if (rank == 1) {
      if (use_butterfly) {
        const int length =
            is_c2c && fft_plan->bluestein_fft ? fft_plan->PAD_N0 : n[0];
        if (is_r2c) {
          return computeR2C1DButterflyResourceSize(handle, fft_plan, length);
        }
        if (is_c2r) {
          return computeC2R1DButterflyResourceSize(handle, fft_plan, length);
        }
        return computeC2C1DButterflyResourceSize(handle, fft_plan, length);
      }
      // MatMul's flattened batch dimension is still an int parameter.
      if (fft_plan->fft_strategy == CNFFT_FUNC_COOLEY_TUKEY &&
          int64_t(fft_plan->batch) * (int64_t(1) << fft_plan->m) >
              std::numeric_limits<int>::max()) {
        return MLUOP_STATUS_NOT_SUPPORTED;
      }
      if (is_r2c) {
        return computeR2C1DMatmulResourceSize(handle, fft_plan);
      }
      if (is_c2r) {
        return computeC2R1DMatmulResourceSize(handle, fft_plan);
      }
      return computeC2C1DMatmulResourceSize(handle, fft_plan);
    }
    if (is_r2c) {
      return computeR2C2DResourceSize(handle, fft_plan, n[0], n[1]);
    }
    if (is_c2r) {
      return computeC2R2DResourceSize(handle, fft_plan, n[0], n[1]);
    }
    return computeC2C2DResourceSize(handle, fft_plan);
  };
  CHECK_RETURN(api, compute_sizes());

  // Sequential sub-operators share one aligned scratch region in reserve space.
  const size_t scratch = fft_plan->matmul_addrs.internal_workspace_size;
  if (scratch != 0) {
    const size_t offset = PAD_UP(fft_plan->reservespace_size, NFU_ALIGN_SIZE);
    fft_plan->matmul_addrs.internal_workspace_offset = offset;
    fft_plan->reservespace_size = offset + scratch;
  }
  return MLUOP_STATUS_SUCCESS;
}

/**
 * Validate parameters, select the FFT strategy, prepare its resources, and
 * return the required reserve-space and workspace sizes.
 */
mluOpStatus_t MLUOP_WIN_API mluOpMakeFFTPlanMany(
    mluOpHandle_t handle, mluOpFFTPlan_t fft_plan,
    mluOpTensorDescriptor_t input_desc, mluOpTensorDescriptor_t output_desc,
    const int rank, const int *n, size_t *reservespace_size,
    size_t *workspace_size) {
  const std::string api = "[mluOpMakeFFTPlanMany]";
  CHECK_RETURN(
      api, checkAndSetFFTPara(handle, fft_plan, input_desc, output_desc, rank,
                              n, reservespace_size, workspace_size));
  CHECK_RETURN(api, getFFTGenCaseDesc(fft_plan, input_desc, output_desc));
  CHECK_RETURN(api, getFFTStrategy(handle, fft_plan, rank, n));
  CHECK_RETURN(api, computeResourceByStrategy(handle, fft_plan, rank, n));

  *reservespace_size = fft_plan->reservespace_size;
  *workspace_size = fft_plan->workspace_size;

  VLOG(5) << api << " finished";

  return MLUOP_STATUS_SUCCESS;
}

mluOpStatus_t MLUOP_WIN_API mluOpDestroyFFTPlan(mluOpFFTPlan_t fft_plan) {
  const std::string destroy_api = "[mluOpDestroyFFTPlan]";
  PARAM_CHECK_NE(destroy_api, fft_plan, nullptr);
  if (fft_plan->input_desc) {
    CHECK_RETURN(destroy_api,
                 mluOpDestroyTensorDescriptor(fft_plan->input_desc));
    fft_plan->input_desc = nullptr;
  }
  if (fft_plan->output_desc) {
    CHECK_RETURN(destroy_api,
                 mluOpDestroyTensorDescriptor(fft_plan->output_desc));
    fft_plan->output_desc = nullptr;
  }
  delete[] fft_plan->factors;
  delete[] fft_plan->factors_2d;
  fft_plan->factors = nullptr;
  fft_plan->factors_2d = nullptr;
  delete fft_plan;
  return MLUOP_STATUS_SUCCESS;
}

static mluOpStatus_t configureFFTReserveArea(mluOpHandle_t handle,
                                             mluOpFFTPlan_t fft_plan,
                                             void *reservespace) {
  const std::string api = "[mluOpSetFFTReserveArea]";
  fft_plan->reservespace_addr = reservespace;
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  switch (fft_plan->fft_type) {
    // r2c
    case CNFFT_HALF2COMPLEX_HALF:
    case CNFFT_FLOAT2COMPLEX_FLOAT: {
      if (fft_plan->rank == 1) {
        status = setRFFT1dReserveArea(handle, fft_plan, api);
      } else if (fft_plan->rank == 2) {
        status = setFFT2dReserveArea(handle, fft_plan, api);
      } else {
        status = MLUOP_STATUS_NOT_SUPPORTED;
      }
    }; break;
    // c2c
    case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT: {
      if (fft_plan->rank == 1) {
        status = setFFT1dReserveArea(handle, fft_plan, api);

      } else if (fft_plan->rank == 2) {
        status = setFFT2dReserveArea(handle, fft_plan, api);
      } else {
        status = MLUOP_STATUS_NOT_SUPPORTED;
      }
    }; break;
    // c2r
    case CNFFT_COMPLEX_HALF2HALF:
    case CNFFT_COMPLEX_FLOAT2FLOAT: {
      if (fft_plan->rank == 1) {
        status = setIRFFT1dReserveArea(handle, fft_plan, api);
      } else if (fft_plan->rank == 2) {
        status = setFFT2dReserveArea(handle, fft_plan, api);
      } else {
        status = MLUOP_STATUS_NOT_SUPPORTED;
      }
    }; break;
  }
  if (status == MLUOP_STATUS_SUCCESS) {
    fft_plan->matmul_addrs.internal_workspace_addr =
        fft_plan->matmul_addrs.internal_workspace_size == 0
            ? nullptr
            : static_cast<uint8_t *>(reservespace) +
                  fft_plan->matmul_addrs.internal_workspace_offset;
  }
  return status;
}

static mluOpStatus_t generateFFTTables(mluOpHandle_t handle,
                                       mluOpFFTPlan_t fft_plan) {
  if (fft_plan->batch == 0) {
    return MLUOP_STATUS_SUCCESS;
  }
  CHECK_RETURN("[mluOpSetFFTReserveArea]", generateTwiddles(handle, fft_plan));
  return generateDftMatrix(handle, fft_plan);
}

mluOpStatus_t MLUOP_WIN_API mluOpSetFFTReserveArea(mluOpHandle_t handle,
                                                   mluOpFFTPlan_t fft_plan,
                                                   void *reservespace) {
  const std::string api = "[mluOpSetFFTReserveArea]";
  PARAM_CHECK_NE(api, handle, nullptr);
  PARAM_CHECK_NE(api, fft_plan, nullptr);
  PARAM_CHECK_NE(api, reservespace, nullptr);

  CHECK_RETURN(api, configureFFTReserveArea(handle, fft_plan, reservespace));
  return generateFFTTables(handle, fft_plan);
}

mluOpStatus_t generateTwiddles(mluOpHandle_t handle, mluOpFFTPlan_t fft_plan) {
  const std::string api = "[mluOpSetFFTReserveArea]";
  const bool is_r2c = fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF ||
                      fft_plan->fft_type == CNFFT_FLOAT2COMPLEX_FLOAT;
  const bool is_c2r = fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF ||
                      fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2FLOAT;
  const bool is_c2c = !is_r2c && !is_c2r;
  if (fft_plan->rank == 1) {
    if (fft_plan->prime && !(is_c2c && fft_plan->bluestein_fft)) {
      return MLUOP_STATUS_SUCCESS;
    }
  } else if (fft_plan->fft_strategy != CNFFT_FUNC_TWO_LEVEL_STOCKHAM) {
    return MLUOP_STATUS_SUCCESS;
  }

  // Port of fftGenerateR2CTwiddles/fftGenerateTwiddlesC2R/fftGenerateTwiddles;
  // batch-contiguous C2C1D uses fftGenerateTwiddlesColumn's large-stage layout.
  const bool row_is_column = fft_plan->rank == 1 && is_c2c &&
                             fft_plan->is_batch_contiguous &&
                             !fft_plan->bluestein_fft;
  const int direction = is_c2r ? FFT_BACKWARD : FFT_FORWARD;
  const auto &addrs = fft_plan->mlu_addrs;
  if (fft_plan->twiddles_used_bytes != 0) {
    CHECK_RETURN(api, kernelGenerateTwiddles(
                          handle, fft_plan->factors, addrs.twiddles, is_r2c,
                          is_c2r, row_is_column, direction,
                          is_c2c ? addrs.twiddles_inv : nullptr));
  }
  if (fft_plan->rank == 2 && fft_plan->twiddles_2d_used_bytes != 0) {
    // Column transforms always use full complex butterflies.
    void *column = is_c2r ? addrs.twiddles_inv_2d : addrs.twiddles_2d;
    CHECK_RETURN(api, kernelGenerateTwiddles(
                          handle, fft_plan->factors_2d, column, false, false,
                          true, direction,
                          is_c2c ? addrs.twiddles_inv_2d : nullptr));
  }
  return MLUOP_STATUS_SUCCESS;
}

// Existing 1D device generators, moved verbatim out of set*ReserveArea.
// Preserve launch arguments and propagate kernel launch errors.
static mluOpStatus_t generateC2C1DMatmulDftMatrix(mluOpHandle_t handle,
                                                  mluOpFFTPlan_t fft_plan) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  const int n = fft_plan->n[0];
  const int dft_mat_times =
      DIRECTION *
      COMPLEX;  // forward real, forward imag, backward real, backward imag

  const unsigned int cluster_number =
      mluop::runtime::getClusterLimitCapability(handle);
  const unsigned int core_dim = handle->core_num_per_cluster;
  cnrtDim3_t k_dim = {core_dim, cluster_number, 1};
  cnrtFunctionType_t k_type = cnrtFuncTypeBlock;

  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Matrix : 2 * 2 * [n, n] (forward and backward)
      int dft_mat_num = dft_mat_times * n * n;
      CHECK_RETURN("[mluOpSetFFTReserveArea]",
                   kernelC2CFFTDFTMatrix(k_dim, k_type, handle->queue, fft_plan,
                                         in_r_dtype, n));
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY:
    case CNFFT_FUNC_STOCKHAM: {
      // Matmul Matrix : 2 * 2 * [L, L] (forward and backward)
      int L = fft_plan->L;
      int dft_mat_num = dft_mat_times * L * L;
      CHECK_RETURN("[mluOpSetFFTReserveArea]",
                   kernelC2CFFTDFTMatrix(k_dim, k_type, handle->queue, fft_plan,
                                         in_r_dtype, L));
    }; break;
    default: {
      status = MLUOP_STATUS_NOT_SUPPORTED;
    }
  }
  return status;
}

static mluOpStatus_t generateR2C1DMatmulDftMatrix(mluOpHandle_t handle,
                                                  mluOpFFTPlan_t fft_plan) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  mluOpDataType_t in_r_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int n = fft_plan->n[0];

  const unsigned int cluster_number =
      mluop::runtime::getClusterLimitCapability(handle);
  const unsigned int core_dim = handle->core_num_per_cluster;
  cnrtDim3_t k_dim = {core_dim, cluster_number, 1};
  cnrtFunctionType_t k_type = cnrtFuncTypeBlock;

  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Matrix : [(n / 2 + 1), 2, n]
      int dim0 = FFT_HALF(n);
      int dim1 = COMPLEX;
      int dim2 = n;
      int dft_mat_num = dim0 * dim1 * dim2;
      CHECK_RETURN("[mluOpSetFFTReserveArea]",
                   kernelGenerateRFFTHalfDFTMatrix(k_dim, k_type, handle->queue,
                                                   fft_plan, in_r_dtype, n));
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY: {
      // Matmul Matrix : 2 * [L, L]
      int L = fft_plan->L;
      int dft_mat_times = COMPLEX;
      int dft_mat_num = dft_mat_times * L * L;
      CHECK_RETURN("[mluOpSetFFTReserveArea]",
                   kernelGenerateRFFTFullDFTMatrix(k_dim, k_type, handle->queue,
                                                   fft_plan, in_r_dtype, L, L));
    }; break;
    case CNFFT_FUNC_STOCKHAM: {
      // Matmul Matrix : 2 * [L, L]
      int L = fft_plan->L;
      int row = stockhamRFFTDataRowNum(L, fft_plan->L_sub);
      int dft_mat_times = COMPLEX;
      int dft_mat_num = dft_mat_times * L * L;
      VLOG(5) << "[mluOpSetFFTReserveArea] Generate Stockham RFFT DFT matrix";
      CHECK_RETURN(
          "[mluOpSetFFTReserveArea]",
          kernelGenerateRFFTFullDFTMatrix(k_dim, k_type, handle->queue,
                                          fft_plan, in_r_dtype, row, L));
    }; break;
    default: {
      status = MLUOP_STATUS_NOT_SUPPORTED;
    }
  }
  return status;
}

static mluOpStatus_t generateC2R1DMatmulDftMatrix(mluOpHandle_t handle,
                                                  mluOpFFTPlan_t fft_plan) {
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;
  mluOpDataType_t in_c_dtype = fft_plan->input_dtype;
  mluOpDataType_t in_r_dtype = (in_c_dtype == MLUOP_DTYPE_COMPLEX_HALF)
                                   ? MLUOP_DTYPE_HALF
                                   : MLUOP_DTYPE_FLOAT;
  mluOpDataType_t in_e_dtype = fft_plan->execution_dtype;
  int n = fft_plan->n[0];
  const int dft_mat_times = COMPLEX;

  const unsigned int cluster_number =
      mluop::runtime::getClusterLimitCapability(handle);
  const unsigned int core_dim = handle->core_num_per_cluster;
  cnrtDim3_t k_dim = {core_dim, cluster_number, 1};
  cnrtFunctionType_t k_type = cnrtFuncTypeBlock;

  switch (fft_plan->fft_strategy) {
    case CNFFT_FUNC_MATMUL: {
      // Matmul Matrix : [n, (n / 2 + 1) * 2]
      int dim0 = n;
      int dim1 = (n / 2 + 1) * dft_mat_times;
      int dft_mat_num = dim0 * dim1;
      CHECK_RETURN("[mluOpSetFFTReserveArea]",
                   kernelGenerateIRFFTHalfDFTMatrix(
                       k_dim, k_type, handle->queue, fft_plan, in_r_dtype, n));
    }; break;
    case CNFFT_FUNC_COOLEY_TUKEY:
    case CNFFT_FUNC_STOCKHAM: {
      // Matmul Matrix : 2 * [L, L]
      int L = fft_plan->L;
      int dim0 = L;
      int dim1 = L;
      int dft_mat_num = dft_mat_times * dim0 * dim1;
      CHECK_RETURN("[mluOpSetFFTReserveArea]",
                   kernelGenerateIRFFTFullDFTMatrix(
                       k_dim, k_type, handle->queue, fft_plan, in_r_dtype, L));
    }; break;
    default: {
      status = MLUOP_STATUS_NOT_SUPPORTED;
    }
  }
  return status;
}

// Generate all DFT matrices on the FFT execution queue.
mluOpStatus_t generateDftMatrix(mluOpHandle_t handle, mluOpFFTPlan_t fft_plan) {
  const std::string api = "[mluOpSetFFTReserveArea]";
  const bool is_r2c = fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF ||
                      fft_plan->fft_type == CNFFT_FLOAT2COMPLEX_FLOAT;
  const bool is_c2r = fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF ||
                      fft_plan->fft_type == CNFFT_COMPLEX_FLOAT2FLOAT;
  const bool is_c2c = !is_r2c && !is_c2r;
  const int direction = is_c2r ? FFT_BACKWARD : FFT_FORWARD;
  const bool butterfly =
      (fft_plan->rank == 1 &&
       (!fft_plan->prime || (is_c2c && fft_plan->bluestein_fft))) ||
      (fft_plan->rank == 2 &&
       fft_plan->fft_strategy == CNFFT_FUNC_TWO_LEVEL_STOCKHAM);
  if (fft_plan->rank == 1 && !butterfly) {
    if (is_r2c) return generateR2C1DMatmulDftMatrix(handle, fft_plan);
    if (is_c2r) return generateC2R1DMatmulDftMatrix(handle, fft_plan);
    return generateC2C1DMatmulDftMatrix(handle, fft_plan);
  }
  if (butterfly) {
    const auto &addrs = fft_plan->mlu_addrs;
    CHECK_RETURN(api, kernelGenerateDftTable(
                          handle, fft_plan->factors, addrs.dft_matrix,
                          direction, is_c2c ? addrs.idft_matrix : nullptr));
    if (fft_plan->rank == 2) {
      void *column = is_c2r ? addrs.idft_matrix_2d : addrs.dft_matrix_2d;
      CHECK_RETURN(api, kernelGenerateDftTable(
                            handle, fft_plan->factors_2d, column, direction,
                            is_c2c ? addrs.idft_matrix_2d : nullptr));
    }
  } else if (fft_plan->rank == 2 &&
             fft_plan->fft_strategy == CNFFT_FUNC_MANY_DIST1_2D) {
    // The dense matrix storage follows the reserve area's real element type.
    const bool is_half = fft_plan->fft_type == CNFFT_HALF2COMPLEX_HALF ||
                         fft_plan->fft_type == CNFFT_COMPLEX_HALF2HALF ||
                         fft_plan->fft_type == CNFFT_COMPLEX_HALF2COMPLEX_HALF;
    const mluOpDataType_t dtype =
        is_half ? MLUOP_DTYPE_HALF : MLUOP_DTYPE_FLOAT;
    const FFTDftMatrixMode mode =
        is_r2c ? FFT_DFT_R2C : (is_c2r ? FFT_DFT_C2R : FFT_DFT_FULL);
    // Original fftGenerateDftMatrixKernelNoPad / HalfDftMatrixKernelNoPad /
    // C2RDftMatrixKernelNoPad, preserving the different row layouts.
    CHECK_RETURN(api,
                 kernelGenerateDenseDft(handle, fft_plan->n[1], mode, direction,
                                        dtype, fft_plan->mlu_addrs.dft_matrix));
    CHECK_RETURN(api, kernelGenerateDenseDft(
                          handle, fft_plan->n[0], FFT_DFT_FULL, direction,
                          dtype, fft_plan->mlu_addrs.dft_matrix_2d));
    if (is_c2c) {
      CHECK_RETURN(api, kernelGenerateDenseDft(
                            handle, fft_plan->n[1], FFT_DFT_FULL, FFT_BACKWARD,
                            dtype, fft_plan->mlu_addrs.idft_matrix));
      CHECK_RETURN(api, kernelGenerateDenseDft(
                            handle, fft_plan->n[0], FFT_DFT_FULL, FFT_BACKWARD,
                            dtype, fft_plan->mlu_addrs.idft_matrix_2d));
    }
  }
  return MLUOP_STATUS_SUCCESS;
}

mluOpStatus_t MLUOP_WIN_API mluOpExecFFT(mluOpHandle_t handle,
                                         const mluOpFFTPlan_t fft_plan,
                                         const void *input,
                                         const float scale_factor,
                                         void *workspace, void *output,
                                         const int direction) {
  const std::string exec_api = "[mluOpExecFFT]";
  PARAM_CHECK_NE(exec_api, handle, nullptr);
  PARAM_CHECK_NE(exec_api, fft_plan, nullptr);
  VLOG(5) << "input contiguous ? " << fft_plan->is_input_contiguous;
  VLOG(5) << "output contiguous ? " << fft_plan->is_output_contiguous;

  if (fft_plan->batch == 0) {
    VLOG(5) << "[mluOpExecFFT] Skip zero element tensor";
    return MLUOP_STATUS_SUCCESS;
  }

  {
    TENSOR_NUM_CHECK("[mluOpFft]",
                     mluOpGetTensorElementNum(fft_plan->input_desc),
                     LARGE_TENSOR_NUM, "");
    TENSOR_NUM_CHECK("[mluOpFft]",
                     mluOpGetTensorElementNum(fft_plan->output_desc),
                     LARGE_TENSOR_NUM, "");
  }

  // generate mluOpFFTExec prototxt start!
  if (MLUOP_GEN_CASE_ON_NEW) {
    GEN_CASE_START("fft", "FFT");
    GEN_CASE_HANDLE(handle);
    GEN_CASE_DATA(true, "input", input, fft_plan->input_desc, 1, 0);
    GEN_CASE_DATA(false, "output", output, fft_plan->output_desc, 0, 0);
    GEN_CASE_OP_PARAM_SINGLE(0, "fft", "rank", fft_plan->rank);
    GEN_CASE_OP_PARAM_ARRAY(1, "fft", "n", fft_plan->n, fft_plan->rank);
    GEN_CASE_OP_PARAM_SINGLE(1, "fft", "direction", direction);
    GEN_CASE_OP_PARAM_SINGLE(2, "fft", "scale_factor", scale_factor);
    GEN_CASE_TEST_PARAM_NEW(true, true, false, 0.003, 0.003, 0);
  }

  if (fft_plan->workspace_size > 0) {
    PARAM_CHECK_NE(exec_api, workspace, nullptr);
  }
  if (fft_plan->inum > 0) {
    PARAM_CHECK_NE(exec_api, input, nullptr);
  }
  PARAM_CHECK_NE(exec_api, output, nullptr);
  mluOpStatus_t status = MLUOP_STATUS_SUCCESS;

  bool is_in_place = (input == output);
  VLOG(5) << exec_api << ": in place ? " << is_in_place;

  if (fft_plan->rank == 2 &&
      (mluop::strideCaseWithNotConsistentDense(1, fft_plan->input_desc) ||
       mluop::strideCaseWithNotConsistentDense(1, fft_plan->output_desc))) {
    LOG(ERROR)
        << exec_api
        << ": 2d stride case with not consistent dense is not supported now.";
    status = MLUOP_STATUS_BAD_PARAM;
    GEN_CASE_END();
    return status;
  }
  switch (fft_plan->fft_type) {
    // r2c
    case CNFFT_HALF2COMPLEX_HALF:
    case CNFFT_FLOAT2COMPLEX_FLOAT: {
      if (is_in_place && fft_plan->idist < int64_t(2) * fft_plan->odist) {
        LOG(ERROR)
            << exec_api
            << ": output overwritten may occur during an in-place "
               "real-to-complex fft "
               "execution, input needs to be slightly padding. Please refer to "
               "mluOpExecFFT document for detail.";
        status = MLUOP_STATUS_BAD_PARAM;
      }
      if (fft_plan->rank == 1) {
        status = execRFFT1d(handle, fft_plan, input, scale_factor, workspace,
                            output);
      } else if (fft_plan->rank == 2) {
        if (fft_plan->inembed[1] > fft_plan->n[1]) {
          LOG(ERROR) << exec_api
                     << ": inembed[1] > fft_plan->n[1] is not supported now";
          status = MLUOP_STATUS_BAD_PARAM;

        } else {
          status = execRFFT2d(handle, fft_plan, input, scale_factor, workspace,
                              output);
        }
      } else if (fft_plan->rank == 3) {
        // TODO(who)
        status = MLUOP_STATUS_NOT_SUPPORTED;
      }
    }; break;
    // c2c
    case CNFFT_COMPLEX_HALF2COMPLEX_HALF:
    case CNFFT_COMPLEX_FLOAT2COMPLEX_FLOAT: {
      if ((fft_plan->idist < fft_plan->odist) && is_in_place) {
        LOG(ERROR)
            << exec_api
            << ": output overwritten may occur during an in-place "
               "complex-to-complex fft "
               "execution, input needs to be slightly padding. Please refer to "
               "mluOpExecFFT document for detail.";
        status = MLUOP_STATUS_BAD_PARAM;
      }
      if (fft_plan->rank == 1) {
        status = execFFT1d(handle, fft_plan, input, scale_factor, workspace,
                           output, direction);
      } else if (fft_plan->rank == 2) {
        if (fft_plan->inembed[1] > fft_plan->n[1]) {
          LOG(ERROR) << exec_api
                     << ": inembed[1] > fft_plan->n[1] is not supported now";
          status = MLUOP_STATUS_BAD_PARAM;

        } else {
          status = execFFT2d(handle, fft_plan, input, scale_factor, workspace,
                             output, direction);
        }
      } else if (fft_plan->rank == 3) {
        // TODO(who)
        status = MLUOP_STATUS_NOT_SUPPORTED;
      }
    }; break;
    // c2r
    case CNFFT_COMPLEX_HALF2HALF:
    case CNFFT_COMPLEX_FLOAT2FLOAT: {
      if (is_in_place && int64_t(2) * fft_plan->idist > fft_plan->odist) {
        LOG(ERROR)
            << exec_api
            << ": output overwritten may occur during an in-place "
               "complex-to-real fft "
               "execution, input needs to be slightly padding. Please refer to "
               "mluOpExecFFT document for detail.";
        status = MLUOP_STATUS_BAD_PARAM;
      }
      if (fft_plan->rank == 1) {
        status = execIRFFT1d(handle, fft_plan, input, scale_factor, workspace,
                             output);
      } else if (fft_plan->rank == 2) {
        if (fft_plan->inembed[1] > (fft_plan->n[1] / 2 + 1)) {
          LOG(ERROR) << exec_api
                     << ": inembed[1] > fft_plan->n[1] is not supported now";
          status = MLUOP_STATUS_BAD_PARAM;

        } else {
          status = execIRFFT2d(handle, fft_plan, input, scale_factor, workspace,
                               output);
        }
      } else if (fft_plan->rank == 3) {
        // TODO(who)
        status = MLUOP_STATUS_NOT_SUPPORTED;
      }
    }; break;
  }

  GEN_CASE_END();
  return status;
}
