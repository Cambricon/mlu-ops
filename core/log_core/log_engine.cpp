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
#include "core/log_core/log_engine.h"

#if defined(WINDOWS) || defined(WIN32)  // used in windows
#include <windows.h>
#include <process.h>
#include <processthreadsapi.h>
#include <io.h>
#else
#include <time.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <fmt/chrono.h>
#include <fmt/color.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <new>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "core/tool.h"

BEGIN_LOG_NAMESPACE

namespace {

// 无锁引用计数门状态字：
// - bit 63: 入口关闭位（1 表示已进入退出清理，拒绝新的租约获取）。
// - bits 0..62: 活跃租约计数（持有引擎或正在执行初次构造的调用数）。
constexpr std::uint64_t kGateClosedBit = std::uint64_t{1} << 63;
constexpr std::uint64_t kGateRefMask = kGateClosedBit - 1;

// 常量初始化且平凡析构，退出期任意阶段访问均安全。
std::atomic<std::uint64_t> g_gate_state{0};
std::atomic<LogEngine*> g_engine{nullptr};
std::atomic<bool> g_default_log_file_disabled{false};
std::atomic<bool> g_shutdown_registered{false};

// 仅用于冷路径同步首次引擎构造/发布与未初始化禁用落盘；热路径完全无锁。
std::mutex& initMutex() {
  alignas(std::mutex) static std::byte storage[sizeof(std::mutex)];
  static std::mutex* const mutex = ::new (storage) std::mutex();
  return *mutex;
}

constexpr auto kLogModules = projectLogModules<Severity>();

static_assert([] {
  for (std::size_t i = 0; i < kLogModules.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      if (kLogModules[i].name == kLogModules[j].name) return false;
    }
  }
  return true;
}(), "Log module names in MLUOP_LOG_MODULE_LEVELS must be unique");

std::string_view trim(std::string_view value) {
  const auto begin = value.find_first_not_of(" \t\r\n");
  if (begin == std::string_view::npos) return {};
  return value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
}

bool isPrintToScreen() { return isatty(fileno(stdout)); }

void clearEnter(std::string* ss) {
  for (std::string::iterator it = (*ss).begin(); it != (*ss).end(); it++) {
    if (*it == '\n') {
      *it = ' ';
    }
  }
}

class ConsoleSink final : public spdlog::sinks::base_sink<std::mutex> {
 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    spdlog::memory_buf_t formatted;
    formatter_->format(msg, formatted);
    // formatter 已追加 eol（\n），这里只写、不再 put('\n')，否则双换行。
    std::cout.write(formatted.data(),
                    static_cast<std::streamsize>(formatted.size()));
    std::cout.flush();
  }
  void flush_() override { std::cout.flush(); }
};

// 自定义 pattern flag %k：Card 卡号（cnrtGetDevice）。
class CardFlag final : public spdlog::custom_flag_formatter {
 public:
  void format(const spdlog::details::log_msg&, const std::tm&,
              spdlog::memory_buf_t& dest) override {
    int dev_index = -1;
    cnrtGetDevice(&dev_index);
    auto sv = std::to_string(dev_index);
    dest.append(sv.data(), sv.data() + sv.size());
  }
  std::unique_ptr<spdlog::custom_flag_formatter> clone() const override {
    return std::make_unique<CardFlag>();
  }
};

// 自定义 pattern flag %K：模块名（kProjectDisplayName），color_print_
// 时加粗黄。
class ModuleFlag final : public spdlog::custom_flag_formatter {
 public:
  explicit ModuleFlag(const LogEngine& engine) : engine_(engine) {}

  void format(const spdlog::details::log_msg&, const std::tm&,
              spdlog::memory_buf_t& dest) override {
    const char* module = kProjectDisplayName;
    if (engine_.colorPrint()) {
      // memory_buf_t 属 bundled fmt，外层 fmt 写不进去：先在栈 buffer
      // 格式化再拷贝。
      fmt::memory_buffer tmp;
      fmt::format_to(
          std::back_inserter(tmp), "{}",
          fmt::styled(module, fmt::emphasis::bold |
                                  fmt::fg(fmt::terminal_color::yellow)));
      dest.append(tmp.data(), tmp.data() + tmp.size());
    } else {
      dest.append(module, module + strlen(module));
    }
  }
  std::unique_ptr<spdlog::custom_flag_formatter> clone() const override {
    return std::make_unique<ModuleFlag>(engine_);
  }

 private:
  const LogEngine& engine_;
};

// 自定义 pattern flag %c：等级名（按 cvtSeverityToSpdlog 塌缩到 spdlog 级），
// color_print_ 时按等级配色。
class LevelFlag final : public spdlog::custom_flag_formatter {
 public:
  explicit LevelFlag(const LogEngine& engine) : engine_(engine) {}

  void format(const spdlog::details::log_msg& msg, const std::tm&,
              spdlog::memory_buf_t& dest) override {
    // 等级名大写。
    const char* name = "UNKNOWN";
    switch (msg.level) {
      case spdlog::level::err: {
        name = "ERROR";
        break;
      }
      case spdlog::level::warn: {
        name = "WARNING";
        break;
      }
      case spdlog::level::info: {
        name = "INFO";
        break;
      }
      case spdlog::level::trace: {
        name = "TRACE";
        break;
      }
      case spdlog::level::debug: {
        name = "DEBUG";
        break;
      }
      case spdlog::level::critical: {
        name = "CRITICAL";
        break;
      }
      default: {
        break;
      }
    }
    if (engine_.colorPrint()) {
      auto color = fmt::terminal_color::white;
      switch (msg.level) {
        case spdlog::level::err: {
          color = fmt::terminal_color::red;
          break;
        }
        case spdlog::level::warn: {
          color = fmt::terminal_color::magenta;
          break;
        }
        case spdlog::level::info: {
          color = fmt::terminal_color::green;
          break;
        }
        case spdlog::level::trace: {
          color = fmt::terminal_color::blue;
          break;
        }
        case spdlog::level::debug: {
          color = fmt::terminal_color::cyan;
          break;
        }
        default: {
          break;
        }
      }
      fmt::memory_buffer tmp;
      fmt::format_to(std::back_inserter(tmp), "{}",
                     fmt::styled(name, fmt::fg(color) | fmt::emphasis::bold));
      dest.append(tmp.data(), tmp.data() + tmp.size());
    } else {
      dest.append(name, name + strlen(name));
    }
  }
  std::unique_ptr<spdlog::custom_flag_formatter> clone() const override {
    return std::make_unique<LevelFlag>(engine_);
  }

 private:
  const LogEngine& engine_;
};

// 屏幕用的带 head pattern formatter（时间/模块/等级/pid/Card，Debug 下
// 追加 file:line tail）。
std::unique_ptr<spdlog::pattern_formatter> makeConsoleFormatter(
    const LogEngine& engine) {
  auto formatter = std::make_unique<spdlog::pattern_formatter>();
  formatter->add_flag<CardFlag>('k');
  formatter->add_flag<ModuleFlag>('K', engine);
  formatter->add_flag<LevelFlag>('c', engine);
#ifdef NDEBUG
  formatter->set_pattern("[%Y-%m-%d %H:%M:%S.%f][%K][%c][%P][Card:%k]: %v");
#else
  formatter->set_pattern(
      "[%Y-%m-%d %H:%M:%S.%f][%K][%c][%P][Card:%k]: %v  [%s:%#  pid:%P]");
#endif
  return formatter;
}

}  // namespace

// 文件 sink：pattern 为 %v（无 head），写到自己持有的 ofstream。
// - 自管流与文件名：setLogFile 在锁内关旧开新，总是 trunc 重写。
// - only_show 映射到 sink level（off/trace）：off 时 logger
// 分发直接跳过，零落盘
//   开销；disable 关流释放文件句柄。
// - sink_it_ 在 base_sink::log 的 mutex_ 内执行，与 setLogFile/disable 互斥。
class FileSink final : public spdlog::sinks::base_sink<std::mutex> {
 public:
  explicit FileSink(std::string file_name, bool enabled)
      : file_name_(std::move(file_name)) {
    if (enabled) {
      reopen();  // 启动打开默认文件：trunc
    }
    this->level_.store(enabled ? spdlog::level::trace : spdlog::level::off,
                       std::memory_order_relaxed);
  }

  std::string logFile() {
    std::lock_guard<std::mutex> lock(this->mutex_);
    return file_name_;
  }

  // 启用落盘并切换到 file_name：总是关旧流、trunc 开新流。
  void setLogFile(std::string file_name) {
    std::lock_guard<std::mutex> lock(this->mutex_);
    file_name_ = std::move(file_name);
    reopen();
    this->level_.store(spdlog::level::trace, std::memory_order_relaxed);
  }

  // 关闭落盘并关流（释放句柄）。
  void disable() {
    std::lock_guard<std::mutex> lock(this->mutex_);
    this->level_.store(spdlog::level::off, std::memory_order_relaxed);
    stream_.close();
  }

 protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    if (!stream_.is_open()) {
      return;
    }
    spdlog::memory_buf_t formatted;
    formatter_->format(msg, formatted);
    stream_.write(formatted.data(),
                  static_cast<std::streamsize>(formatted.size()));
    stream_.flush();
  }
  void flush_() override {
    if (stream_.is_open()) {
      stream_.flush();
    }
  }

 private:
  void reopen() {
    stream_.close();
    stream_.open(file_name_, std::ios::out | std::ios::trunc);
    if (!stream_.is_open()) {
      std::cerr << "can't init Log, open file failed! " << file_name_
                << std::endl;
    }
  }

  std::string file_name_;
  std::ofstream stream_;
};

void LogEngine::releaseGateRef() noexcept {
  const std::uint64_t prev =
      g_gate_state.fetch_sub(1, std::memory_order_acq_rel);
  if (LOG_PREDICT_FALSE((prev & kGateClosedBit) != 0 &&
                        (prev & kGateRefMask) == 1)) {
    delete g_engine.exchange(nullptr, std::memory_order_acq_rel);
  }
}

void LogEngine::closeAcquisition() noexcept {
  // 先清宏层存活标志并标记守卫已关闭，再原子置关闭位：
  // acquire() 读到关闭位返回空后，同一线程再读存活标志必为 0。
  g_shutdown_registered.store(true, std::memory_order_release);
  g_log_engine_alive_flag.store(0, std::memory_order_relaxed);
  const std::uint64_t prev =
      g_gate_state.fetch_or(kGateClosedBit, std::memory_order_acq_rel);
  if ((prev & kGateClosedBit) == 0 && (prev & kGateRefMask) == 0) {
    delete g_engine.exchange(nullptr, std::memory_order_acq_rel);
  }
}

void LogEngine::Releaser::operator()(LogEngine* engine) const noexcept {
  if (engine != nullptr) {
    LogEngine::releaseGateRef();
  }
}

void LogEngine::registerShutdown() {
  // 守卫已注册或入口已关闭时直接返回，避免退出期间控制流再次经过已析构的
  // 块级静态对象（C++17 [basic.start.term]/4 未定义行为）。
  if (g_shutdown_registered.load(std::memory_order_acquire) ||
      (g_gate_state.load(std::memory_order_acquire) & kGateClosedBit) != 0) {
    return;
  }
  struct StopLogAcquisition {
    ~StopLogAcquisition() noexcept { LogEngine::closeAcquisition(); }
  };
  static StopLogAcquisition stop;
  (void)stop;
  g_shutdown_registered.store(true, std::memory_order_release);
}

LogEngine::Lease LogEngine::acquire() {
  const std::uint64_t prev =
      g_gate_state.fetch_add(1, std::memory_order_acquire);
  if (LOG_PREDICT_FALSE((prev & kGateClosedBit) != 0)) {
    releaseGateRef();
    return nullptr;
  }
  LogEngine* engine = g_engine.load(std::memory_order_acquire);
  if (LOG_PREDICT_FALSE(engine == nullptr)) {
    try {
      registerShutdown();
      std::lock_guard<std::mutex> lock(initMutex());
      engine = g_engine.load(std::memory_order_relaxed);
      if (engine == nullptr) {
        auto* created = new LogEngine();
        g_engine.store(created, std::memory_order_release);
        engine = created;
      }
    } catch (...) {
      releaseGateRef();
      throw;
    }
  }
  return Lease(engine);
}

LogEngine::Lease LogEngine::tryAcquireExisting() {
  const std::uint64_t prev =
      g_gate_state.fetch_add(1, std::memory_order_acquire);
  if (LOG_PREDICT_FALSE((prev & kGateClosedBit) != 0)) {
    releaseGateRef();
    return nullptr;
  }
  LogEngine* engine = g_engine.load(std::memory_order_acquire);
  if (engine == nullptr) {
    releaseGateRef();
    return nullptr;
  }
  return Lease(engine);
}

void LogEngine::disableLogFileConfig() {
  const std::uint64_t prev =
      g_gate_state.fetch_add(1, std::memory_order_acquire);
  if (LOG_PREDICT_FALSE((prev & kGateClosedBit) != 0)) {
    releaseGateRef();
    return;
  }
  registerShutdown();
  LogEngine* engine = g_engine.load(std::memory_order_acquire);
  if (engine == nullptr) {
    // 与首次引擎构造/发布互斥，防止返回成功后才发布已启用落盘的引擎。
    std::lock_guard<std::mutex> lock(initMutex());
    g_default_log_file_disabled.store(true, std::memory_order_release);
    engine = g_engine.load(std::memory_order_relaxed);
  }
  if (engine != nullptr) {
    engine->disableLogFile();
  }
  releaseGateRef();
}

void LogEngine::clearLogCallbackConfig() {
  const std::uint64_t prev =
      g_gate_state.fetch_add(1, std::memory_order_acquire);
  if (LOG_PREDICT_FALSE((prev & kGateClosedBit) != 0)) {
    releaseGateRef();
    return;
  }
  registerShutdown();
  if (LogEngine* engine = g_engine.load(std::memory_order_acquire)) {
    engine->setLogCallback(nullptr);
  }
  releaseGateRef();
}

LogEngine::LogEngine() : color_print_(getBoolEnvVar(kEnvColorPrint, true)) {
  const bool only_show =
      g_default_log_file_disabled.load(std::memory_order_acquire) ||
      getBoolEnvVar(kEnvOnlyShow, true);
  if (color_print_.load(std::memory_order_relaxed)) {
    color_print_.store(isPrintToScreen(), std::memory_order_relaxed);
  }

  // 单 logger_ 挂 Console/File 两 sink，各自独立 formatter。
  auto console_sink = std::make_shared<ConsoleSink>();
  auto file_sink = std::make_shared<FileSink>(kLogFileName, !only_show);
  file_sink_ = file_sink;
  logger_ = std::make_shared<spdlog::logger>(
      kProjectDisplayName, spdlog::sinks_init_list{console_sink, file_sink});
  logger_->set_level(spdlog::level::trace);

  // 逐 sink 设 formatter（logger_->set_formatter 会把同一实例 clone 给所有
  // sink）。
  // 同步格式化期间，当前写入持有引擎引用。
  console_sink->set_formatter(makeConsoleFormatter(*this));
  file_sink->set_formatter(std::make_unique<spdlog::pattern_formatter>("%v"));
}

bool LogEngine::colorPrint() const {
  return color_print_.load(std::memory_order_relaxed);
}

void LogEngine::setColorPrint(bool color_print) {
  color_print_.store(color_print, std::memory_order_relaxed);
}

std::string LogEngine::logFile() const {
  return file_sink_ != nullptr ? file_sink_->logFile() : kLogFileName;
}

void LogEngine::setLogFile(const std::string& file_name) {
  if (file_sink_ != nullptr) {
    file_sink_->setLogFile(file_name);
  }
}

void LogEngine::disableLogFile() {
  if (file_sink_ != nullptr) {
    file_sink_->disable();
  }
}

void LogEngine::setLogCallback(LogCallback callback) {
  // 原子函数指针 store：零锁，与 EmitFmt/Emit 的 relaxed load 无数据竞争。
  callback_.store(callback, std::memory_order_relaxed);
}

int LogEngine::initGlobalFromEnv() {
  registerShutdown();
  const char* env = std::getenv(kEnvMaxLogLevel);
  const int initial = env ? parseMaxLogLevelValue(env, 0) : 0;
  int expected = kMaxLogLevelUnset;
  // 仅在等级仍未初始化时写入。若其他线程已设置等级，CAS 会将该值写回 expected。
  if (g_max_log_level.compare_exchange_strong(expected, initial,
                                              std::memory_order_relaxed)) {
    return initial;
  }
  return expected;
}

LogEngine::ModuleLevels LogEngine::initModuleLevels() {
  auto levels = readModuleLevels();
  for (std::size_t i = 0; i < levels.size(); ++i) {
    g_module_ceiling[i].level.store(levels[i], std::memory_order_relaxed);
  }
  return levels;
}

LogEngine::ModuleLevels LogEngine::readModuleLevels() {
  ModuleLevels levels{};
  for (const auto& module : kLogModules) {
    levels[static_cast<std::size_t>(module.id)] =
        static_cast<int>(module.default_level);
  }
  const char* env = std::getenv(kEnvModuleLevels);
  if (!env) return levels;

  std::istringstream entries(env);
  std::string entry;
  while (std::getline(entries, entry, ',')) {
    const auto equal = entry.find('=');
    if (equal == std::string::npos) continue;
    const std::string_view item(entry);
    const auto name = trim(item.substr(0, equal));
    for (const auto& module : kLogModules) {
      if (module.id != LogModule::Default && name == module.name) {
        auto& level = levels[static_cast<std::size_t>(module.id)];
        level = LogEngine::parseMaxLogLevelValue(
            std::string(trim(item.substr(equal + 1))), level);
        break;
      }
    }
  }
  return levels;
}

int LogEngine::parseMaxLogLevelValue(const std::string& value,
                                     int default_para) {
  std::string env_var = value;
  // 转大写后匹配。
  std::transform(
      env_var.begin(), env_var.end(), env_var.begin(),
      [](unsigned char c) { return static_cast<char>(::toupper(c)); });
  if (env_var == "0" || env_var == "ERROR") {
    return 0;
  } else if (env_var == "1" || env_var == "WARNING") {
    return 1;
  } else if (env_var == "2" || env_var == "API_TRACE") {
    return 2;
  } else if (env_var == "3" || env_var == "INFO") {
    return 3;
  } else if (env_var == "4" || env_var == "DEBUG" || env_var == "DEBUG1" ||
             env_var == "DEBUG-1" || env_var == "DEBUG_1") {
    return 4;
  } else if (env_var == "5" || env_var == "DEBUG2" || env_var == "DEBUG-2" ||
             env_var == "DEBUG_2") {
    return 5;
  } else if (env_var == "6" || env_var == "DEBUG3" || env_var == "DEBUG-3" ||
             env_var == "DEBUG_3") {
    return 6;
  } else if (env_var == "7" || env_var == "DEBUG4" || env_var == "DEBUG-4" ||
             env_var == "DEBUG_4") {
    return 7;
  }
  return default_para;
}

LogMessage::LogMessage(std::string file, int line, Severity severity)
    : file_(file), line_(line), severity_(severity) {}

LogMessage::~LogMessage() {
  // 退出期入口已关闭时直接返回；运行期按全局等级提前过滤，跳过 acquire()
  // 和正文复制。
  if (LOG_PREDICT_FALSE(!logEngineAlive())) {
    return;
  }
  if (!LogEngine::shouldLog(severity_)) {
    return;
  }
  if (auto engine = LogEngine::acquire()) {
    engine->Emit(severity_, file_, line_, stream_.str());
  }
}

std::stringstream& LogMessage::stream() { return stream_; }

// 流式日志入口（LOG()/VLOG() 走这里）
void LogEngine::Emit(Severity severity, const std::string& file, int line,
                     const std::string& message) {
  if (!LogEngine::shouldLog(severity)) {
    return;
  }

  std::string body = message;
  clearEnter(&body);

  const auto lvl = cvtSeverityToSpdlog(severity);
  const spdlog::source_loc loc{file.c_str(), line, nullptr};

  // 重入（callback 内又打日志）：不取锁、不调 callback，直接交 sink。
  if (inCallback()) {
    logger_->log(loc, lvl, spdlog::string_view_t(body.data(), body.size()));
    return;
  }

  LogCallback callback = callback_.load(std::memory_order_relaxed);
  if (LOG_PREDICT_FALSE(callback != nullptr)) {
    CallbackDepthGuard guard;
    try {
      callback(static_cast<int>(severity), /*function_name=*/nullptr,
               body.c_str());
    } catch (const std::exception& e) {
      std::cerr << "[MLU-OPS][ERROR] log callback threw an exception: "
                << e.what() << '\n';
    } catch (...) {
      std::cerr << "[MLU-OPS][ERROR] log callback threw an unknown exception\n";
    }
  }
  logger_->log(loc, lvl, spdlog::string_view_t(body.data(), body.size()));
}
END_LOG_NAMESPACE

// severity -> spdlog level。显示不走 %L（head 里已有名字），仅 spdlog 语义用。
BEGIN_LOG_NAMESPACE
spdlog::level::level_enum LogEngine::cvtSeverityToSpdlog(Severity severity) {
  switch (severity) {
    case Severity::kError: {
      return spdlog::level::err;
    }
    case Severity::kWarning: {
      return spdlog::level::warn;
    }
    case Severity::kCnpapi: {
      return spdlog::level::trace;
    }
    case Severity::kInfo: {
      return spdlog::level::info;
    }
    case Severity::kDebug1:
    case Severity::kDebug2:
    case Severity::kDebug3:
    case Severity::kDebug4: {
      return spdlog::level::debug;
    }
  }
  return spdlog::level::debug;
}
END_LOG_NAMESPACE
