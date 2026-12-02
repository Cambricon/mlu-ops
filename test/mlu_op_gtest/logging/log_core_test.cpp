/*************************************************************************
 * Copyright (C) [2022] by Cambricon, Inc.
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
//
// 新引擎（spdlog 后端）gtest。
//
// 直接调用 mluop::log 命名空间下的 LogEngine / Severity / severityEnabled /
// parseMaxLogLevelValue，验证纯逻辑：枚举取值、MAX 阈值过滤、环境变量值解析、
// set/get 往返、越界钳制，以及回调 functionName（暂固定传空指针，见 §12.17）。
//
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unistd.h>

#include "core/gen_case.h"
#include "core/logging.h"
#include "gtest/gtest.h"
#include "log_header_probe.h"

namespace mluop {
namespace log {
namespace {

// 回调捕获的 functionName（匿名命名空间静态字符数组，测试进程内唯一）。
char g_captured_function_name[64] = {0};

void CaptureCallback(int /*severity*/, const char* function_name,
                     const char* /*message*/) {
  snprintf(g_captured_function_name, sizeof(g_captured_function_name), "%s",
           function_name != nullptr ? function_name : "");
}

void ThrowingCallback(int /*severity*/, const char* /*function_name*/,
                      const char* /*message*/) {
  throw std::runtime_error("callback failure");
}

TEST(LogEngineTest, SeverityValues) {
  EXPECT_EQ(static_cast<int>(Severity::kError), 0);
  EXPECT_EQ(static_cast<int>(Severity::kWarning), 1);
  EXPECT_EQ(static_cast<int>(Severity::kCnpapi), 2);
  EXPECT_EQ(static_cast<int>(Severity::kInfo), 3);
  EXPECT_EQ(static_cast<int>(Severity::kDebug1), 4);
  EXPECT_EQ(static_cast<int>(Severity::kDebug2), 5);
  EXPECT_EQ(static_cast<int>(Severity::kDebug3), 6);
  EXPECT_EQ(static_cast<int>(Severity::kDebug4), 7);
  // EXPECT_EQ(static_cast<int>(Severity::kFatal),
  // static_cast<int>(Severity::kError));
  EXPECT_EQ(static_cast<int>(Severity::kVlog),
            static_cast<int>(Severity::kDebug1));
}

TEST(LogEngineTest, SeverityEnabledFiltering) {
  // MAX 阈值语义：severity <= max_level 才允许打印。
  EXPECT_TRUE(severityEnabled(0, 0));
  EXPECT_FALSE(severityEnabled(1, 0));
  EXPECT_TRUE(severityEnabled(2, 7));
  EXPECT_FALSE(severityEnabled(7, 6));
  EXPECT_TRUE(severityEnabled(7, 7));
}

TEST(LogEngineTest, ParseMaxLogLevelValue) {
  // 数字映射：0..7。
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("0", -1), 0);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("1", -1), 1);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("2", -1), 2);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("3", -1), 3);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("4", -1), 4);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("5", -1), 5);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("6", -1), 6);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("7", -1), 7);
  // 命名映射（大小写不敏感；DEBUG 别名：DEBUG=DEBUG1，DEBUG-n/DEBUG_n 与 DEBUGn
  // 同义）。
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("error", -1), 0);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("WARNING", -1), 1);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("api_trace", -1), 2);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("INFO", -1), 3);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("debug", 9), 4);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("DEBUG1", -1), 4);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("debug-1", -1), 4);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("debug_2", -1), 5);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("DEBUG3", -1), 6);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("debug-4", -1), 7);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("debug_4", -1), 7);
  // 非法值回落默认。
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("nonsense", -1), -1);
  EXPECT_EQ(LogEngine::parseMaxLogLevelValue("", 42), 42);
}

// 在独立进程中读取配置，避免测试顺序影响结果。
TEST(LogModuleDeathTest, ExplicitThresholdAndLazyArguments) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        setenv(kEnvModuleLevels,
               "unknown=7,gen_case=0, gen_case = info ,gen_case=invalid", 1);
        LogEngine::setMaxLogLevel(0);
        int module_calls = 0;
        int format_calls = 0;
        int arg_calls = 0;
        auto module = [&] {
          ++module_calls;
          return LogModule::GenCase;
        };
        auto format = [&] {
          ++format_calls;
          return "{}";
        };
        auto callback = [](int severity, const char*, const char* message) {
          const bool info = severity == static_cast<int>(Severity::kInfo) &&
                            std::string(message) == "1";
          const bool debug = severity == static_cast<int>(Severity::kDebug1) &&
                             std::string(message) == "2";
          if (!info && !debug) std::_Exit(2);
          std::fputs("received", stderr);
        };
        LogEngine::instance().setLogCallback(callback);
        LOG_INFO(format(), ++arg_calls);
        LOG_DEBUG1(module(), format(), ++arg_calls);
        LOG_INFO(module(), format(), ++arg_calls);
        LogEngine::setMaxLogLevel(7);
        LOG_DEBUG1(module(), format(), ++arg_calls);
        std::_Exit(
            module_calls == 3 && format_calls == 2 && arg_calls == 2 ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "received");
}

TEST(LogModuleDeathTest, ProjectDefaultFollowsHigherGlobalLevel) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        unsetenv(kEnvModuleLevels);
        unsetenv(kEnvMaxLogLevel);
        EXPECT_FALSE(LogEngine::shouldLog(Severity::kInfo));
        EXPECT_TRUE(LogEngine::shouldLog(LogModule::GenCase, Severity::kInfo));
        EXPECT_FALSE(LogEngine::shouldLog(LogModule::GenCase, Severity::kDebug1));
        LogEngine::setMaxLogLevel(static_cast<int>(Severity::kDebug1));
        EXPECT_TRUE(LogEngine::shouldLog(LogModule::GenCase, Severity::kDebug1));
        std::_Exit(HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LogModuleDeathTest, GlobalLevelCanReopenAndCloseModuleLogs) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        setenv(kEnvModuleLevels, "gen_case=ERROR", 1);
        int emitted = 0;
        auto debug = [&] { LOG_DEBUG1(LogModule::GenCase, "{}", ++emitted); };
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR);
        LOG_INFO(LogModule::GenCase, "{}", ++emitted);
        debug();
        EXPECT_EQ(0, emitted);
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_DEBUG1);
        debug();
        EXPECT_EQ(1, emitted);
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR);
        debug();
        EXPECT_EQ(1, emitted);
        std::_Exit(HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LogModuleDeathTest, GlobalPassSkipsModuleConfiguration) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        setenv(kEnvModuleLevels, "gen_case=ERROR", 1);
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_DEBUG1);
        int emitted = 0;
        auto debug = [&] { LOG_DEBUG1(LogModule::GenCase, "{}", ++emitted); };
        debug();
        // 全局放行的调用不会初始化模块表，首次回退应读到新配置。
        setenv(kEnvModuleLevels, "gen_case=DEBUG1", 1);
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR);
        debug();
        std::_Exit(emitted == 2 ? 0 : 1);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LogModuleDeathTest, AutomaticFileModules) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        setenv(kEnvModuleLevels,
               "log_core_test=ERROR,log_core_test=INFO,log_core_test=bad,"
               "log_header_probe=DEBUG1,gen_case=ERROR",
               1);
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR);
        static std::string received;
        mluOpSetLogCallback([](int, const char*, const char* body) {
          received += std::string(body) + "|";
        });
        int args = 0;
        auto debug = [&] { LOG_DEBUG1("source debug {}", ++args); };
        LOG_INFO("source info {}", ++args);
        debug();
        LOG_INFO(LogModule::GenCase, "explicit {}", ++args);
        logFromHeaderForTest();
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_DEBUG1);
        debug();
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR);
        debug();
        EXPECT_EQ(2, args);
        EXPECT_EQ("source info 1|header fmt|source debug 2|", received);
        EXPECT_TRUE(LogEngine::fileModuleAllows("a/log_core_test.part.cpp",
                                                Severity::kInfo));
        EXPECT_TRUE(LogEngine::fileModuleAllows("dir\\log_header_probe.h",
                                                Severity::kDebug1));
        EXPECT_FALSE(LogEngine::fileModuleAllows("other.cpp", Severity::kInfo));
        std::_Exit(HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LogModuleDeathTest, GenCaseCallbackCanChangeMode) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        unsetenv(kEnvModuleLevels);
        mluOpSetMaxLogLevel(MLUOP_LOG_LEVEL_ERROR);
        mluOpSetGenCaseMode(3);
        mluOpSetLogCallback([](int, const char*, const char*) {
          mluOpSetGenCaseMode(0);
        });
        alarm(5);  // 回调死锁时让测试超时失败。
        // 未配对的结束操作触发 WARNING，回调关闭采集。
        gen_case::genCaseModeRestore();
        EXPECT_FALSE(gen_case::isGenCaseOn());
        // 切换模式触发 INFO，回调再次关闭采集。
        mluOpSetGenCaseMode(3);
        EXPECT_FALSE(gen_case::isGenCaseOn());
        std::_Exit(HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(LogEngineTest, SetGetRoundTrip) {
  LogEngine& engine = LogEngine::instance();
  engine.setMaxLogLevel(static_cast<int>(Severity::kInfo));
  EXPECT_EQ(engine.maxLogLevel(), 3);
  EXPECT_TRUE(engine.shouldLog(Severity::kInfo));
  EXPECT_FALSE(engine.shouldLog(Severity::kDebug1));
  // 还原，避免影响后续用例。
  engine.setMaxLogLevel(static_cast<int>(Severity::kError));
}

TEST(LogEngineTest, ClampOutOfRange) {
  LogEngine& engine = LogEngine::instance();
  engine.setMaxLogLevel(100);
  EXPECT_EQ(engine.maxLogLevel(), kMaxSeverity);
  engine.setMaxLogLevel(-5);
  EXPECT_EQ(engine.maxLogLevel(), kMinSeverity);
  // 还原。
  engine.setMaxLogLevel(static_cast<int>(Severity::kError));
}

TEST(LogEngineTest, CallbackFunctionName) {
  LogEngine& engine = LogEngine::instance();
  // 确保 kError（severity 0）放行，触发真实 Emit → callback sink。
  engine.setMaxLogLevel(static_cast<int>(Severity::kError));

  g_captured_function_name[0] = '\0';
  engine.setLogCallback(CaptureCallback);

  // 构造 LogMessage 触发真实 Emit → callback sink。
  LogMessage(__FILE__, __LINE__, Severity::kError).stream()
      << "callback functionName probe";

  // 清理回调，避免影响后续用例。
  engine.setLogCallback(nullptr);

  // functionName 暂固定传空指针（栈回溯解析暂缓，见 §12.17），回调收到空串。
  EXPECT_STREQ(g_captured_function_name, "")
      << "actual functionName=[" << g_captured_function_name << "]";
}

TEST(LogEngineTest, CallbackExceptionsAreContained) {
  LogEngine& engine = LogEngine::instance();
  engine.setMaxLogLevel(static_cast<int>(Severity::kError));
  engine.setLogCallback(ThrowingCallback);

  testing::internal::CaptureStderr();
  EXPECT_NO_THROW({
    LogMessage(__FILE__, __LINE__, Severity::kError).stream()
        << "stream callback exception probe";
  });
  EXPECT_NO_THROW(engine.EmitFmt(Severity::kError, __FILE__, __LINE__,
                                 "fmt callback exception probe"));
  const std::string error_output = testing::internal::GetCapturedStderr();
  EXPECT_NE(error_output.find("callback failure"), std::string::npos);

  engine.setLogCallback(nullptr);
}

}  // namespace
}  // namespace log
}  // namespace mluop
