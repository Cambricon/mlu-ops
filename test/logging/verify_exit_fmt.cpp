/*************************************************************************
 * Copyright (C) [2026] by Cambricon, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the
 * following conditions:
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
// 回调和 fmt 格式化分进程测试，确保每次只有一条在途日志持有引擎。
#include <unistd.h>

#include <chrono>  // NOLINT(build/c++11)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>  // NOLINT(build/c++11)
#include <iterator>
#include <string>
#include <thread>  // NOLINT(build/c++11)

#include "core/logging.h"
#include "fmt/ostream.h"

namespace {

using mluop::log::LogModule;
char log_path[] = "/tmp/verify_exit_fmt.XXXXXX";

void waitFor(std::future<void>& signal) {
  if (signal.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    std::abort();
  }
}

void checkClosed() {
  // 入口关闭后，fmt 宏应跳过格式串和实参的求值。
  int args = 0;
  int formats = 0;
  auto format = [&] {
    ++formats;
    return "exit-period {}";
  };
  LOG_ERROR(format(), ++args);
  LOG_ERROR(LogModule::GenCase, format(), ++args);
  LOG_INFO(format(), ++args);
  LOG_INFO(LogModule::GenCase, format(), ++args);
  LOG_DEBUG1(format(), ++args);
  LOG_DEBUG1(LogModule::GenCase, format(), ++args);
  if (args != 0 || formats != 0) {
    std::abort();
  }

  // 入口关闭后，流式实参仍会求值，消息不会写入文件。
  int stream_args = 0;
  LOG(ERROR) << "exit-period-stream " << ++stream_args;
  VLOG(1) << "exit-period-vlog " << ++stream_args;
  if (stream_args != 2) {
    std::abort();
  }
  if (mluop::log::logEngineAlive()) {
    std::abort();
  }
}

void expectStatus(const char* operation, mluOpStatus_t actual,
                  mluOpStatus_t expected = MLUOP_STATUS_SUCCESS) {
  if (actual != expected) {
    std::fprintf(stderr, "%s returned %d, expected %d\n", operation, actual,
                 expected);
    std::abort();
  }
}

struct EarlyLogger {
  enum class Mode {
    kCallback,
    kNoCallback,
    kFilteredOnly,
    kDisableFileOnly,
    kClearCallbackOnly,
    kColorOnly,
  };

  std::promise<void> entered;
  std::promise<void> resume;
  std::future<void> entered_future;
  std::future<void> resume_future;
  std::thread worker;
  Mode mode = Mode::kCallback;
  int callbacks = 0;

  bool hasWorker() const {
    return mode == Mode::kCallback || mode == Mode::kNoCallback;
  }

  bool expectsNoEngine() const {
    return mode == Mode::kFilteredOnly || mode == Mode::kDisableFileOnly ||
           mode == Mode::kClearCallbackOnly;
  }

  void pause() {
    entered.set_value();
    waitFor(resume_future);
  }

  ~EarlyLogger() {
    // 此时入口应已关闭（在途模式下工作线程仍持有引擎）。
    checkClosed();
    if (hasWorker()) {
      resume.set_value();
      worker.join();
    } else if (mluop::log::LogEngine::acquire() != nullptr ||
               mluop::log::LogEngine::tryAcquireExisting() != nullptr) {
      std::fputs("LogEngine was created or still accessible after shutdown\n",
                 stderr);
      std::abort();
    }

    // 配置调用应被忽略，保留原文件内容和日志等级。
    expectStatus("disable log file", mluOpSetLogFile(nullptr));
    expectStatus("reopen log file", mluOpSetLogFile(log_path));
    expectStatus("empty log filename", mluOpSetLogFile(""),
                 MLUOP_STATUS_BAD_PARAM);
    expectStatus("disable color", mluOpSetLogColorPrint(0));
    expectStatus("clear callback", mluOpSetLogCallback(nullptr));
    const MluOpLogLevel expected_level =
        hasWorker() ? MLUOP_LOG_LEVEL_DEBUG4 : MLUOP_LOG_LEVEL_ERROR;
    const MluOpLogLevel new_level =
        hasWorker() ? MLUOP_LOG_LEVEL_ERROR : MLUOP_LOG_LEVEL_DEBUG4;
    expectStatus("set max level", mluOpSetMaxLogLevel(new_level));
    if (mluop::log::LogEngine::maxLogLevel() != expected_level) {
      std::fputs("Log level changed after shutdown\n", stderr);
      std::abort();
    }
    checkClosed();

    std::ifstream file(log_path);
    const std::string actual((std::istreambuf_iterator<char>(file)), {});
    std::remove(log_path);
    const char* expected = "";
    int expected_callbacks = 0;
    if (mode == Mode::kCallback) {
      expected = "main-log-hello\nin-flight callback 42\n";
      expected_callbacks = 1;
    } else if (mode == Mode::kNoCallback) {
      expected = "main-log-hello\nin-flight fmt 7\n";
    }
    if (actual != expected || callbacks != expected_callbacks) {
      std::fprintf(stderr, "Callbacks: %d, unexpected log contents: %s\n",
                   callbacks, actual.c_str());
      std::abort();
    }
  }
};

// 比引擎先构造，确保单例释放引用后才恢复工作线程。
EarlyLogger early;

struct DelayedValue {};
std::ostream& operator<<(std::ostream& out, DelayedValue) {
  early.pause();
  return out << 7;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--no-callback") == 0) {
    early.mode = EarlyLogger::Mode::kNoCallback;
  } else if (argc == 2 && std::strcmp(argv[1], "--filtered-only") == 0) {
    early.mode = EarlyLogger::Mode::kFilteredOnly;
  } else if (argc == 2 && std::strcmp(argv[1], "--disable-file-only") == 0) {
    early.mode = EarlyLogger::Mode::kDisableFileOnly;
  } else if (argc == 2 && std::strcmp(argv[1], "--clear-callback-only") == 0) {
    early.mode = EarlyLogger::Mode::kClearCallbackOnly;
  } else if (argc == 2 && std::strcmp(argv[1], "--color-only") == 0) {
    early.mode = EarlyLogger::Mode::kColorOnly;
  } else if (argc != 1) {
    std::abort();
  }
  if (setenv("MLUOP_LOG_ONLY_SHOW", "1", 1) != 0 ||
      setenv("MLUOP_MIN_VLOG_LEVEL", "1", 1) != 0) {
    std::abort();
  }
  const int fd = mkstemp(log_path);
  if (fd == -1) std::abort();
  close(fd);
  if (!early.hasWorker()) {
    if (setenv("MLUOP_LOG_MAX_LEVEL", "ERROR", 1) != 0) {
      std::abort();
    }
    if (early.mode == EarlyLogger::Mode::kFilteredOnly) {
      // 仅触发被过滤的流式/fmt 日志，运行期不应构造 LogEngine，
      // 但退出守卫须生效。
      LOG(INFO) << "filtered-stream";
      LOG_INFO("filtered-fmt {}", 1);
    } else if (early.mode == EarlyLogger::Mode::kDisableFileOnly) {
      expectStatus("disable log file", mluOpSetLogFile(nullptr));
    } else if (early.mode == EarlyLogger::Mode::kClearCallbackOnly) {
      expectStatus("clear callback", mluOpSetLogCallback(nullptr));
    } else if (early.mode == EarlyLogger::Mode::kColorOnly) {
      // 仅创建引擎、不初始化日志等级；退出期 LOG_INFO/maxLogLevel 不得触发 UB。
      expectStatus("disable color", mluOpSetLogColorPrint(0));
    }
    if (early.expectsNoEngine() &&
        mluop::log::LogEngine::tryAcquireExisting() != nullptr) {
      std::fputs("LogEngine unexpectedly initialized\n", stderr);
      std::abort();
    }
    return 0;
  }
  early.entered_future = early.entered.get_future();
  early.resume_future = early.resume.get_future();
  // 放行所有等级，确保退出期消息只因入口关闭而被跳过。
  mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_DEBUG4);
  mluOpSetLogFile(log_path);
  LOG_ERROR("main-log-hello");

  if (early.mode == EarlyLogger::Mode::kCallback) {
    mluOpSetLogCallback([](int level, const char*, const char* body) {
      if (level != MLUOP_LOG_LEVEL_ERROR ||
          std::strcmp(body, "in-flight callback 42") != 0) {
        std::abort();
      }
      ++early.callbacks;
      early.pause();
    });
    early.worker = std::thread([] { LOG_ERROR("in-flight callback {}", 42); });
  } else {
    early.worker = std::thread([] {
      LOG_INFO(LogModule::GenCase, "in-flight fmt {}",
               fmt::streamed(DelayedValue{}));
    });
  }
  waitFor(early.entered_future);
  return 0;
}
