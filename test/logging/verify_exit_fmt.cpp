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
// 默认停在用户回调，--no-callback 停在 spdlog 格式化阶段。
// 分进程验证，避免两个在途调用互相延长引擎寿命，掩盖其中一条路径的问题。
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <string>
#include <thread>

#include "core/logging.h"
#include "fmt/ostream.h"

namespace {

using mluop::log::LogModule;
char log_path[] = "verify_exit_fmt.XXXXXX";

// 等待同步点：上限 10s，防止实现错误把整个回归卡死，超时按失败处理。
void waitFor(std::promise<void>& signal) {
  if (signal.get_future().wait_for(std::chrono::seconds(10)) !=
      std::future_status::ready) {
    std::abort();
  }
}

// 全局等级放行所有消息：只有入口关闭才能阻止格式串与实参求值、写入。
void checkClosed() {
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
  if (args != 0 || formats != 0 || mluop::log::logEngineAlive()) {
    std::abort();
  }
}

struct EarlyLogger {
  std::promise<void> entered;
  std::promise<void> resume;
  std::thread worker;
  bool use_callback = true;
  int callbacks = 0;

  void pause() {
    entered.set_value();
    waitFor(resume);
  }

  ~EarlyLogger() {
    // 入口必须先关闭，即使工作线程仍持有引擎，也不能接受新日志。
    checkClosed();
    resume.set_value();
    worker.join();
    checkClosed();

    std::ifstream file(log_path);
    const std::string actual((std::istreambuf_iterator<char>(file)), {});
    std::remove(log_path);
    const char* expected = use_callback
                               ? "main-log-hello\nin-flight callback 42\n"
                               : "main-log-hello\nin-flight fmt 7\n";
    if (actual != expected || callbacks != (use_callback ? 1 : 0)) {
      std::fprintf(stderr, "Callbacks: %d, unexpected log contents: %s\n",
                   callbacks, actual.c_str());
      std::abort();
    }
  }
};

// 在 main 前构造，按逆序在单例释放引用后才恢复工作线程。
EarlyLogger early;

struct DelayedValue {};
std::ostream& operator<<(std::ostream& out, DelayedValue) {
  early.pause();
  return out << 7;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--no-callback") == 0) {
    early.use_callback = false;
  } else if (argc != 1) {
    std::abort();
  }
  // 固定环境：不受运行目录外部的 MLUOP_LOG_* 干扰。
  setenv("MLUOP_LOG_ONLY_SHOW", "1", 1);
  setenv("MLUOP_LOG_MODULE_LEVELS", "gen_case=INFO", 1);
  const int fd = mkstemp(log_path);
  if (fd == -1) std::abort();
  close(fd);
  mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_DEBUG4);
  mluOpSetLogFile(log_path);
  LOG_ERROR("main-log-hello");

  if (early.use_callback) {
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
  waitFor(early.entered);
  return 0;
}
