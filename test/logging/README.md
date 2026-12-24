# 日志引擎功能回归（CPU-only，无需 MLU 卡）

三个独立的断言式回归程序，覆盖日志引擎关键路径（fmt 格式化、spdlog sink、
env 读取、文件 IO、退出期生命周期）。修改 log_core 或升级 third_party 依赖后
应跑一遍。全部 exit=0 即通过。

| 程序 | 验证内容 |
|---|---|
| `smoke_log` | 综合冒烟：屏幕打印带 head；callback 收到 body（无 head）+ 原始 severity；默认不落盘；setLogFile 后启用落盘 |
| `verify_logfile` | 落盘语义 14 断言：新文件/同名/默认文件 trunc；改名切换；disable 释放 fd（/proc/self/fd，仅 Linux）；re-enable；空串返回 BAD_PARAM |
| `verify_exit_fmt` | 退出期生命周期：单例释放引用后，已进入回调 / fmt 格式化中的在途日志仍完整写入；入口关闭后新日志被跳过（fmt 路径格式串与实参均不求值；流式 `LOG()/VLOG()` 实参按设计求值但不发射），落盘内容逐字节比对、回调次数精确匹配 |

## 构建（在仓库根目录下，需 neuware 环境）

```bash
cd open_mlu_ops
# 本机 neuware 不一定在 /usr/local/neuware，按实际路径设置：
NEUWARE=${NEUWARE_HOME:-/usr/local/neuware}
for t in smoke_log verify_logfile verify_exit_fmt; do
  g++ -std=c++17 -O2 -DFMT_HEADER_ONLY \
    -I . \
    -I third_party/fmt/include \
    -I third_party/spdlog/include \
    -I $NEUWARE/include \
    test/logging/$t.cpp \
    core/log_core/log_engine.cpp \
    core/logging_api.cpp \
    core/logging.cpp \
    core/tool.cpp \
    -L $NEUWARE/lib64 -lcnrt -Wl,-rpath,$NEUWARE/lib64 -lpthread \
    -o /tmp/$t
done
```

（`core/logging.cpp` 提供 `VLOG` 的等级门实现，`verify_exit_fmt` 覆盖 VLOG 路径需要它。）

## 运行

```bash
# 必须：libcnrt 运行时会 dlopen libcndrv.so，-rpath 不作用于该传递依赖；
# 未设置时第一条日志即 SIGSEGV(139)，会被误认为用例失败。
export LD_LIBRARY_PATH=$NEUWARE/lib64:$LD_LIBRARY_PATH

cd /tmp   # verify_logfile 会在 cwd 生成 mlu_op_auto_log，建议临时目录
/tmp/smoke_log        # 期望结尾 ALL PASS，exit=0
/tmp/verify_logfile   # 期望 14 条 PASS + ALL PASS，exit=0
/tmp/verify_exit_fmt                # 回调路径：exit=0；stdout 含 main-log-hello 与
                                    # in-flight callback 42 各一行，无 exit-period
/tmp/verify_exit_fmt --no-callback  # fmt 格式化路径：exit=0；同样两行，无 exit-period
```

`verify_exit_fmt` 的真正判据在程序内部：退出期读取临时日志文件，与
`main-log-hello` + 在途消息逐字节比对，并核对回调次数（回调模式 1、无回调 0）；
任一不符即 `abort()`（非零退出）。stdout 里“无 exit-period”是给人看的冗余检查。
工作线程退出后，用例还会调用四个日志配置接口，检查返回值、原日志文件内容和原日志等级。

## 备注

- `verify_logfile` 的 fd 检查依赖 Linux `/proc/self/fd`；本目录程序均为开发期
  回归工具，不接入仓库 CMake 主构建。
- 无 neuware 的纯 CPU 环境：可自备 cnrt 头文件桩（`cnrtGetDevice` 返回 -1）
  替换 `$NEUWARE/include` 与 `-lcnrt` 即可编译运行（断言不涉及卡号）。
- 建议在 CI 中以 `-fsanitize=address` 再跑一遍 `verify_exit_fmt`：未修复实现
  在 ASAN 下稳定报 heap-use-after-free，定位比仅靠崩溃更直接。
