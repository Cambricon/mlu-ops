/*************************************************************************
 * Copyright (C) [2026] by Cambricon, Inc.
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
#ifndef CORE_LOG_CORE_LOG_ENGINE_H_
#define CORE_LOG_CORE_LOG_ENGINE_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "core/log_core/fmt_config.h"

#include <spdlog/logger.h>  // NOLINT(build/include_order)

#include "core/log_core/log_project.h"

// 单一 fmt 来源护栏：经本头的 TU 必须命中 third_party/fmt（FMT_VERSION 与
// fmt_config.h 的 MLUOP_EXPECTED_FMT_VERSION 一致）。编译命令漏配
// third_party/fmt/include 时会静默漂到系统 fmt（版本可能不同），在此编译期
// 报错，而不是留到链期弱符号混链。
static_assert(FMT_VERSION == MLUOP_EXPECTED_FMT_VERSION,
              "fmt version mismatch with third_party/fmt: check that "
              "-I third_party/fmt/include is present, or update "
              "MLUOP_EXPECTED_FMT_VERSION in core/log_core/fmt_config.h "
              "after upgrading third_party/fmt");

namespace spdlog {
class logger;
}

BEGIN_LOG_NAMESPACE

class FileSink;

// 日志等级：值越小越严重，越大越丰富（0..7）。
enum class Severity : int {
  kError = 0,
  kWarning = 1,
  kCnpapi = 2,
  kInfo = 3,
  kDebug1 = 4,
  kDebug2 = 5,
  kDebug3 = 6,
  kDebug4 = 7,
  // kFatal = kError,
  kVlog = kDebug1,
};

inline constexpr int kMinSeverity = static_cast<int>(Severity::kError);
inline constexpr int kMaxSeverity = static_cast<int>(Severity::kDebug4);

constexpr bool severityEnabled(int severity, int max_level) {
  return severity <= max_level;
}

// -1 表示全局阈值尚未设置，maxLogLevel() 首次读取时从环境变量初始化。
inline constexpr int kMaxLogLevelUnset = -1;
inline std::atomic<int> g_max_log_level{kMaxLogLevelUnset};

// 入口关闭后，已持有引擎引用的调用仍可完成写入。
inline constexpr int kLogEngineAliveMagic = 1;
inline std::atomic<int> g_log_engine_alive_flag{kLogEngineAliveMagic};

// callback 重入守卫：callback 所在线程的深度计数。重入（>0）时发射入口跳过
// callback 再调用，防 callback 内调日志接口递归（FMT 无限递归 / 流式自死锁）。
inline int &callbackDepth() {
  static thread_local int depth = 0;
  return depth;
}
inline bool inCallback() { return callbackDepth() > 0; }
struct CallbackDepthGuard {
  CallbackDepthGuard() { ++callbackDepth(); }
  ~CallbackDepthGuard() { --callbackDepth(); }
  CallbackDepthGuard(const CallbackDepthGuard &) = delete;
  CallbackDepthGuard &operator=(const CallbackDepthGuard &) = delete;
};

inline bool logEngineAlive() {
  return g_log_engine_alive_flag.load(std::memory_order_relaxed) ==
         kLogEngineAliveMagic;
}

// 用户回调签名：`severity` 为原始 Severity 数值；`function_name`
// 暂固定传空指针； `message` 为格式化后的消息正文（body，无 head）。与 C API 的
// MluOpLogCallback 布局一致（void(int,const char*,const char*)
// 函数指针），可安全 reinterpret_cast
// 互转。回调内可再调日志接口：重入的日志直接交 sink，不再回调（无死锁/递归）。
using LogCallback = void (*)(int severity, const char *function_name,
                             const char *message);

// 首次读取模块配置前，快速检查允许所有等级进入完整判断。
struct ModuleGateCeiling {
  std::atomic<int> level{kMaxSeverity};
};
inline std::array<ModuleGateCeiling, static_cast<std::size_t>(LogModule::Count)>
    g_module_ceiling{};

class LogMessage {
 public:
  LogMessage(std::string file, int line, Severity severity);
  ~LogMessage();
  std::stringstream &stream();

 private:
  std::string file_;
  int line_;
  Severity severity_;
  std::stringstream stream_;
};

// 日志引擎单例
class LogEngine {
 public:
  struct Releaser {
    void operator()(LogEngine *engine) const noexcept;
  };
  using Lease = std::unique_ptr<LogEngine, Releaser>;

  // 返回引擎的活跃租约，入口关闭后返回空指针。
  static Lease acquire();
  // 仅当引擎已初始化且入口未关闭时返回租约，否则返回空指针（不触发初始化）。
  static Lease tryAcquireExisting();
  // 注册退出期关闭守卫，不构造引擎、不读取日志环境变量。
  static void registerShutdown();
  // 禁用日志文件落盘；入口已关闭或引擎未初始化时不构造引擎。
  static void disableLogFileConfig();
  // 清空日志回调；入口已关闭或引擎未初始化时不构造引擎。
  static void clearLogCallbackConfig();

  LogEngine(const LogEngine &) = delete;
  LogEngine &operator=(const LogEngine &) = delete;

  static inline int maxLogLevel() {
    const int level = g_max_log_level.load(std::memory_order_relaxed);
    if (LOG_PREDICT_FALSE(level == kMaxLogLevelUnset)) {
      return initGlobalFromEnv();
    }
    return level;
  }

  static inline void setMaxLogLevel(int level) {
    registerShutdown();
    if (LOG_PREDICT_FALSE(level < kMinSeverity)) {
      level = kMinSeverity;
    } else if (LOG_PREDICT_FALSE(level > kMaxSeverity)) {
      level = kMaxSeverity;
    }
    g_max_log_level.store(level, std::memory_order_relaxed);
  }

  static inline bool shouldLog(Severity severity) {
    return severityEnabled(static_cast<int>(severity), maxLogLevel());
  }

  static inline bool shouldLog(LogModule module, Severity severity) {
    if (shouldLog(severity)) return true;
    if (module == LogModule::Default) return false;
    // 全局未放行时，才读取模块的补充阈值。
    static const ModuleLevels levels = initModuleLevels();
    const auto index = static_cast<std::size_t>(module);
    return index < levels.size() &&
           severityEnabled(static_cast<int>(severity), levels[index]);
  }

  // -1 表示全局阈值尚未初始化，转为无符号后会进入完整判断。
  static inline bool globalMayPass(Severity severity) {
    const int level = g_max_log_level.load(std::memory_order_relaxed);
    return static_cast<unsigned>(severity) <= static_cast<unsigned>(level);
  }

  template <typename First>
  static inline bool mayPass(const First& first, Severity severity) {
    if constexpr (std::is_same_v<First, LogModule>) {
      if (globalMayPass(severity)) return true;
      const auto i = static_cast<std::size_t>(first);
      if (i >= g_module_ceiling.size()) return true;
      return static_cast<int>(severity) <=
             g_module_ceiling[i].level.load(std::memory_order_relaxed);
    }
    return true;
  }

  // 带模块的日志在计算格式化参数前完成过滤。
  template <typename First>
  static bool moduleGate(const First& first, Severity severity) {
    if constexpr (std::is_same_v<First, LogModule>) {
      return shouldLog(first, severity);
    }
    return true;
  }

  // 流式日志入口（LOG()/VLOG() 走这里）
  void Emit(Severity severity, const std::string &file, int line,
            const std::string &message);

  // 普通 fmt 日志按全局和模块阈值过滤。
  template <typename... Args>
  static void EmitFmt(Severity severity, const char* file, int line,
                      fmt::string_view fmt, Args&&... args) {
    EmitFmt(severity, file, line, LogModule::Default, fmt, args...);
  }

  template <typename... Args>
  [[gnu::noinline]] static void EmitFmt(Severity severity, const char* file,
                                       int line, LogModule module,
                                       fmt::string_view fmt, Args&&... args) {
    if (!shouldLog(module, severity)) return;
    if (auto engine = acquire()) {
      engine->WriteFmt(severity, file, line, fmt, args...);
    }
  }

  // ERROR 支持模块标签，直接输出。
  template <typename... Args>
  static void EmitErrorFmt(const char* file, int line, fmt::string_view fmt,
                           Args&&... args) {
    if (auto engine = acquire()) {
      engine->WriteFmt(Severity::kError, file, line, fmt, args...);
    }
  }

  template <typename... Args>
  static void EmitErrorFmt(const char* file, int line, LogModule,
                           fmt::string_view fmt, Args&&... args) {
    EmitErrorFmt(file, line, fmt, args...);
  }

  bool colorPrint() const;
  void setColorPrint(bool color_print);

  std::string logFile() const;
  void setLogFile(const std::string &file_name);
  void disableLogFile();

  void setLogCallback(LogCallback callback);

  static int parseMaxLogLevelValue(const std::string &value, int default_para);

 private:
  template <typename... Args>
  void WriteFmt(Severity severity, const char* file, int line,
                fmt::string_view fmt, Args&... args) {
    const spdlog::source_loc loc{file, line, nullptr};
    const auto lvl = cvtSeverityToSpdlog(severity);
    LogCallback callback = callback_.load(std::memory_order_relaxed);
    if (LOG_PREDICT_FALSE(callback != nullptr)) {
      // 有回调：body 手动格式化一次，既给回调又给 spdlog（string
      // 版不重格式化）。 fmt::format 包 try/catch 防坏格式串跨 C ABI 逃逸。
      std::string body;
      try {
        body = fmt::format(fmt, args...);
      } catch (...) {
        return;
      }
      // 重入（callback 内又打日志）时跳过 callback，日志仍交 sink。
      if (!inCallback()) {
        CallbackDepthGuard guard;
        try {
          callback(static_cast<int>(severity), /*function_name=*/nullptr,
                   body.c_str());
        } catch (const std::exception &e) {
          std::cerr << "[MLU-OPS][ERROR] log callback threw an exception: "
                    << e.what() << '\n';
        } catch (...) {
          std::cerr
              << "[MLU-OPS][ERROR] log callback threw an unknown exception\n";
        }
      }
      logger_->log(loc, lvl, spdlog::string_view_t(body.data(), body.size()));
      return;
    }
    // 无回调：参数以裸左值传递（不 std::forward）
    logger_->log(loc, lvl, fmt, args...);
  }

  using ModuleLevels =
      std::array<int, static_cast<std::size_t>(LogModule::Count)>;
  static int initGlobalFromEnv();
  static ModuleLevels readModuleLevels();
  static ModuleLevels initModuleLevels();

  LogEngine();
  ~LogEngine() = default;

  static void releaseGateRef() noexcept;
  static void closeAcquisition() noexcept;

  // severity -> spdlog level（仅 spdlog 语义用，显示不走 %L）。
  static spdlog::level::level_enum cvtSeverityToSpdlog(Severity severity);

  std::atomic<bool> color_print_;
  std::shared_ptr<spdlog::logger> logger_;
  std::shared_ptr<FileSink> file_sink_;
  std::atomic<LogCallback> callback_{nullptr};
};

// 枚举成员是右值。检查限定名以排除同样返回枚举右值的调用和表达式。
template <typename First>
constexpr bool isDirectLogModule(const char* spelling) {
  if (std::is_lvalue_reference_v<First>) return false;
  bool qualified = false;
  for (; *spelling; ++spelling) {
    const char c = *spelling;
    if (c == ':' && spelling[1] == ':') {
      qualified = true;
      ++spelling;
    } else if (!(c == ' ' || c == '_' || (c >= '0' && c <= '9') ||
                 (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
      return false;
    }
  }
  return qualified;
}

END_LOG_NAMESPACE

// 用 lambda 在编译期校验首参，兼容 C++17，推导时不求值。
#define LOG_CORE_CHECK_MODULE_ARG(first)                                    \
  auto log_core_arg_type = [&] { return std::forward_as_tuple((first)); };  \
  using LogCoreFirstArg =                                                   \
      std::tuple_element_t<0, decltype(log_core_arg_type())>;               \
  constexpr bool log_core_has_module =                                      \
      std::is_same_v<std::decay_t<LogCoreFirstArg>,                         \
                     ::LOG_CORE_NAMESPACE::LogModule>;                      \
  static_assert(!log_core_has_module ||                                     \
                    ::LOG_CORE_NAMESPACE::isDirectLogModule<                \
                        LogCoreFirstArg>(#first),                           \
                "Pass a LogModule enumerator directly, e.g. "               \
                "LogModule::GenCase")

// 日志通过过滤后才在调用处计算格式串和参数，保留 __func__ 的含义。
#define LOG_CORE_FMT(sev, first, ...)                                        \
  ({                                                                         \
    constexpr auto log_core_sev = ::LOG_CORE_NAMESPACE::Severity::sev;       \
    LOG_CORE_CHECK_MODULE_ARG(first);                                        \
    if constexpr (log_core_has_module) {                                     \
      if (LOG_PREDICT_FALSE(::LOG_CORE_NAMESPACE::LogEngine::mayPass(        \
              (first), log_core_sev)) &&                                     \
          ::LOG_CORE_NAMESPACE::logEngineAlive()) {                          \
        const auto& log_core_module = (first);                               \
        if (::LOG_CORE_NAMESPACE::LogEngine::moduleGate(log_core_module,     \
                                                        log_core_sev)) {     \
          ::LOG_CORE_NAMESPACE::LogEngine::EmitFmt(                          \
              log_core_sev, __FILE__, __LINE__, log_core_module,             \
              ##__VA_ARGS__);                                                \
        }                                                                    \
      }                                                                      \
    } else if ((log_core_sev < ::LOG_CORE_NAMESPACE::Severity::kDebug1 ||    \
                LOG_PREDICT_FALSE(                                           \
                    ::LOG_CORE_NAMESPACE::LogEngine::globalMayPass(          \
                        log_core_sev))) &&                                   \
               ::LOG_CORE_NAMESPACE::logEngineAlive() &&                     \
               ::LOG_CORE_NAMESPACE::LogEngine::shouldLog(log_core_sev)) {   \
      ::LOG_CORE_NAMESPACE::LogEngine::EmitFmt(                              \
          log_core_sev, __FILE__, __LINE__, first, ##__VA_ARGS__);           \
    }                                                                        \
  })

#define LOG_CORE_ERROR_FMT(first, ...)                                       \
  ({                                                                         \
    LOG_CORE_CHECK_MODULE_ARG(first);                                        \
    if (::LOG_CORE_NAMESPACE::logEngineAlive()) {                            \
      ::LOG_CORE_NAMESPACE::LogEngine::EmitErrorFmt(                         \
          __FILE__, __LINE__, first, ##__VA_ARGS__);                         \
    }                                                                        \
  })

#endif  // CORE_LOG_CORE_LOG_ENGINE_H_
