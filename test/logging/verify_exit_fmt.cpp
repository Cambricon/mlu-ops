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
// 放 /tmp：即使用例失败退出也不弄脏工作目录。
char log_path[] = "/tmp/verify_exit_fmt.XXXXXX";

// 等待同步点：上限 10s，防止实现错误把整个回归卡死，超时按失败处理。
// future 由 main 在线程启动前预取，避免 get_future 与 set_value 跨线程并发。
void waitFor(std::future<void>& signal) {
  if (signal.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    std::abort();
  }
}

// 全局等级放行所有消息：只有入口关闭才能阻止发射。
void checkClosed() {
  // fmt 路径：宏在调用 EmitFmt 前已用 logEngineAlive() 短路，格式串与实参
  // 都不应求值。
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

  // 流式路径：LOG()/VLOG() 的实参按设计总会被求值（先流入 stringstream），
  // 唯一的关闭防线是 LogMessage::~LogMessage 里 acquire() 返回空指针。这里
  // 必须走到 acquire()，否则该分支无人覆盖。用计数器证明实参确实被求值，
  // 未发射由 ~EarlyLogger 的落盘内容精确比对兜底。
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
  std::promise<void> entered;
  std::promise<void> resume;
  std::future<void> entered_future;
  std::future<void> resume_future;
  std::thread worker;
  bool use_callback = true;
  int callbacks = 0;

  void pause() {
    entered.set_value();
    waitFor(resume_future);
  }

  ~EarlyLogger() {
    // 入口必须先关闭，即使工作线程仍持有引擎，也不能接受新日志。
    checkClosed();
    resume.set_value();
    worker.join();

    // 此时最后一个在途引用已释放；重新指定同一文件也应保留已写入的两行。
    expectStatus("disable log file", mluOpSetLogFile(nullptr));
    expectStatus("reopen log file", mluOpSetLogFile(log_path));
    expectStatus("empty log filename", mluOpSetLogFile(""),
                 MLUOP_STATUS_BAD_PARAM);
    expectStatus("disable color", mluOpSetLogColorPrint(0));
    expectStatus("clear callback", mluOpSetLogCallback(nullptr));
    expectStatus("set max level", mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR));
    if (mluop::log::LogEngine::maxLogLevel() != MLUOP_LOG_LEVEL_DEBUG4) {
      std::fputs("Log level changed after shutdown\n", stderr);
      std::abort();
    }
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
  // 固定环境：不受外部 MLUOP_LOG_* 干扰。模块阈值（gen_case）不在此用例
  // 覆盖范围内：全局 DEBUG4 下 shouldLog(sev) 恒真，模块表不会被查询。
  if (setenv("MLUOP_LOG_ONLY_SHOW", "1", 1) != 0 ||
      setenv("MLUOP_MIN_VLOG_LEVEL", "1", 1) != 0) {
    std::abort();
  }
  const int fd = mkstemp(log_path);
  if (fd == -1) std::abort();
  close(fd);
  // 预取 future：所有 get_future 在线程启动前完成。
  early.entered_future = early.entered.get_future();
  early.resume_future = early.resume.get_future();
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
  waitFor(early.entered_future);
  return 0;
}
