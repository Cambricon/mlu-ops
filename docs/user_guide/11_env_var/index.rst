.. _环境变量:

Cambricon MLU-OPS 库环境变量
================================


本章介绍 Cambricon MLU-OPS 库环境变量。

.. _MLUOP_BUILD_GTEST:
 
MLUOP_BUILD_GTEST
######################

**功能描述**

编译 MLU-OPS 的GTEST。

**使用方法**

- export MLUOP_BUILD_GTEST=ON。

在build脚本中默认设为ON。设置为OFF时，不再使用此环境变量。

.. _MLUOP_GTEST_DUMP_DATA:
 
MLUOP_GTEST_DUMP_DATA
######################

**功能描述**

将 MLU-OPS的GTEST的输入输出数据打印至文件中。

**使用方法**

- export MLUOP_GTEST_DUMP_DATA=ON： 保存 GTEST 测试过程中用到的输入输出数据。

默认不设置该环境变量。不再使用此环境变量时，需要unset环境变量，或者设置为OFF。

.. _MLUOP_GEN_CASE:
 
MLUOP_GEN_CASE 
######################

**功能描述**

运行前设置，设置gen_case工具功能等级。

**使用方法**

- export MLUOP_GEN_CASE=0：关闭 gen_case 模块功能。
- export MLUOP_GEN_CASE=1：生成 prototxt，输入输出只保留 shape 等信息。
- export MLUOP_GEN_CASE=2：生成 prototxt，并保留输入真实值。
- export MLUOP_GEN_CASE=3：不生成 prototxt，只在屏幕上打印输入输出的 shape 等信息。gen_case 默认允许输出 INFO 级别的日志。

更详细请参见 `MLU-OPS GEN_CASE 使用指南 <https://github.com/Cambricon/mlu-ops/blob/master/docs/Gencase-User-Guide-zh.md>`_ 。

.. _MLUOP_GEN_CASE_DIR:

MLUOP_GEN_CASE_DIR
######################

**功能描述**

用于指定 :ref:`MLUOP_GEN_CASE` 功能生成的目录所在的根目录。默认在当前目录下生成。

**使用方法**

- export MLUOP_GEN_CASE_DIR={path}: 通过环境变量设置，只在初始化阶段生效。

- 在程序运行过程中也可以调用 ``mluOpSetGenCaseDirectory()`` 和 ``mluOpGetGenCaseDirectory()`` 来动态设置和获取此环境变量的值。更多内容，参见《Cambricon MLU-OPS Developer Guide》。

.. _MLUOP_LOG_MAX_LEVEL:

MLUOP_LOG_MAX_LEVEL
####################

**功能描述**

设置全局日志阈值。以下示例适用于使用全局阈值的日志。各模块的有效阈值见 :ref:`MLUOP_LOG_MODULE_LEVELS`。

**使用方法**

- export MLUOP_LOG_MAX_LEVEL=0：只显示 ERROR 级别日志。

- export MLUOP_LOG_MAX_LEVEL=1：显示 ERROR 和 WARNING 级别日志。

- export MLUOP_LOG_MAX_LEVEL=2：显示 ERROR、WARNING 和 APICALL 级别日志。

- export MLUOP_LOG_MAX_LEVEL=3：显示 ERROR、WARNING、APICALL 和 INFO 级别日志。

- export MLUOP_LOG_MAX_LEVEL=4/5/6/7：在上述级别基础上依次显示 DEBUG1/DEBUG2/DEBUG3/DEBUG4。

也支持使用 ``ERROR``、``WARNING``、``API_TRACE``、``INFO``、``DEBUG1`` 到 ``DEBUG4`` 等名称，名称不区分大小写。未设置或设置非法值时默认为 0（ERROR）。

旧的 ``MLUOP_MIN_LOG_LEVEL`` 和 ``MLUOP_LOG_PRINT`` 已废弃，不再生效；``MLUOP_MIN_VLOG_LEVEL`` 仍用于兼容现有 ``VLOG(n)`` 日志语句。

.. _MLUOP_LOG_MODULE_LEVELS:

MLUOP_LOG_MODULE_LEVELS
#######################

运行前可用逗号分隔的 ``模块名=等级`` 为指定模块设置阈值，等级取值与 :ref:`MLUOP_LOG_MAX_LEVEL` 相同。
fmt 日志宏默认按调用点的文件名匹配模块，取最后一个目录分隔符之后、第一个点号之前的部分，区分大小写。
例如 ``core/gen_case.cpp`` 与 ``core/gen_case.h`` 都属于 ``gen_case``，定义在头文件中的日志按该头文件归类。
任意源文件或头文件都可按名称配置。显式传入 ``LogModule`` 的调用使用指定模块。
gen_case 默认补充放行 INFO。全局阈值为 ERROR 时，以下配置让 gen_case 只输出 ERROR，同时允许 tensor 的 DEBUG1：

.. code-block:: bash

   export MLUOP_LOG_MODULE_LEVELS='gen_case=ERROR,tensor=DEBUG1'

全局阈值先行判断，只有未被全局放行的日志才检查模块阈值。模块阈值取显式配置值，未设置时取项目默认值。
例如，全局设为 DEBUG1 时，即使设置了 ``gen_case=ERROR``，gen_case 的 DEBUG1 仍会输出。
``mluOpSetMaxLogLevel()`` 动态调整全局阈值，对所有模块生效。未配置且没有项目默认值的文件使用全局阈值。无效条目会被忽略，同一模块以最后一个有效值为准。

.. _MLUOP_MIN_VLOG_LEVEL:

MLUOP_MIN_VLOG_LEVEL
####################

**功能描述**

控制当前仍在使用的旧式 ``VLOG(n) << ...`` 调试日志。对于 ``VLOG(n)``，当 ``n <= MLUOP_MIN_VLOG_LEVEL`` 时输出。

**使用方法**

- export MLUOP_MIN_VLOG_LEVEL=0：不输出 VLOG 调试日志。
- export MLUOP_MIN_VLOG_LEVEL=2：输出 VLOG(1) 和 VLOG(2)。
- export MLUOP_MIN_VLOG_LEVEL=7：输出 VLOG(1) 到 VLOG(7)。

默认值为 0。该变量用于兼容现有 VLOG 语句；VLOG 实际输出还会受到 :ref:`MLUOP_LOG_MAX_LEVEL` 的日志引擎等级过滤。新增日志代码应优先使用 ``LOG_ERROR``、``LOG_WARNING``、``LOG_INFO`` 和 ``LOG_DEBUG1`` 等 fmt 风格宏，并通过 :ref:`MLUOP_LOG_MAX_LEVEL` 控制输出。

.. _MLUOP_LOG_ONLY_SHOW:

MLUOP_LOG_ONLY_SHOW
####################

**功能描述**

设置将日志信息打印到屏幕上和生成日志文件。

**使用方法**

- export MLUOP_LOG_ONLY_SHOW=ON：只打印日志信息到屏幕上而不会生成日志文件。

- export MLUOP_LOG_ONLY_SHOW=OFF：打印日志信息到屏幕上并且生成日志文件。日志文件名为 ``mluop_auto_log`` ，默认保存在程序运行目录下。不支持更改文件存放路径。

默认值为ON。也可以通过 ``mluOpSetLogFile()`` 在运行时启用、切换或关闭日志文件。

.. _MLUOP_LOG_COLOR_PRINT:

MLUOP_LOG_COLOR_PRINT
######################

**功能描述**

设置打印日志时是否开启颜色字体特效。该环境变量仅用于打印日志信息到屏幕。生产的日志文件不会有颜色字体特性。

**使用方法**

- export MLUOP_LOG_COLOR_PRINT=ON：打印日志时开启颜色字体特效。

- export MLUOP_LOG_COLOR_PRINT=OFF：打印日志时不开启颜色字体特效。

默认值为ON。也可以通过 ``mluOpSetLogColorPrint()`` 在运行时修改。


.. _MLUOP_BUILD_ASAN_CHECK:
 
MLUOP_BUILD_ASAN_CHECK
#######################

**功能描述**

在编译的时候设置是否打开ASAN内存检查。

**使用方法**

- export MLUOP_BUILD_ASAN_CHECK=ON： 表示编译ASAN内存检查。

默认不开启。该工具仅在Ubuntu上与Debian上有效。无论环境变量如何设置，Centos上都不会编译该工具。如果没有检测到内存问题，运行算子case时将不会输出任何内容; 若检测到内存问题，运行算子case时将输出错误内容。

.. _MLUOP_SET_JOB_LIMIT_CAPABILITY:

MLUOP_SET_JOB_LIMIT_CAPABILITY
################################

**功能描述**

设置最大JOB限制数量，默认不设置。

**使用方法**

- export MLUOP_SET_JOB_LIMIT_CAPABILITY=1：CN_KERNEL_CLASS_UNION1。
- export MLUOP_SET_JOB_LIMIT_CAPABILITY=2：CN_KERNEL_CLASS_UNION2。
- export MLUOP_SET_JOB_LIMIT_CAPABILITY=3：CN_KERNEL_CLASS_UNION4。
- export MLUOP_SET_JOB_LIMIT_CAPABILITY=4：CN_KERNEL_CLASS_UNION8。
- export MLUOP_SET_JOB_LIMIT_CAPABILITY=5：CN_KERNEL_CLASS_UNION16。
- export MLUOP_SET_JOB_LIMIT_CAPABILITY=6：CN_KERNEL_CLASS_BLOCK不使用。
- export MLUOP_SET_JOB_LIMIT_CAPABILITY=7：CN_KERNEL_CLASS_NONE不使用。

JOB_LIMIT和CLUSTER_LIMIT需要同时设置来保证合法性，CN_KERNEL_CLASS_XXX代表任务类型。

.. _MLUOP_SET_CLUSTER_LIMIT_CAPABILITY:

MLUOP_SET_CLUSTER_LIMIT_CAPABILITY
######################################

**功能描述**

设置最大JOB限制数量，默认不设置。

**使用方法**

- export MLUOP_SET_CLUSTER_LIMIT_CAPABILITY=1：1cluster。
- export MLUOP_SET_CLUSTER_LIMIT_CAPABILITY=3：2cluster。
- export MLUOP_SET_CLUSTER_LIMIT_CAPABILITY=7：3cluster。
- export MLUOP_SET_CLUSTER_LIMIT_CAPABILITY=15：4cluster。
- export MLUOP_SET_CLUSTER_LIMIT_CAPABILITY=...：从右往左，每多一个连续的1表示1个cluster。

JOB_LIMIT 和CLUSTER_LIMIT 需要同时设置来保证合法性。原理是：1的二进制是0000,0001: 1号cluster可用; 3的二进制是0000,0011: 1号和2好cluster可用; 如果有特殊需求，如只想用2号cluster:设置为2: 0000,0010。

.. _MLUOP_GTEST_SET_GDRAM:

MLUOP_GTEST_SET_GDRAM
#######################

**功能描述**

作用是在GDRAM前后刷NAN/INF。

**使用方法**

- export MLUOP_GTEST_SET_GDRAM=NAN：在GDRAM前后刷NAN。
- export MLUOP_GTEST_SET_GDRAM=INF：在GDRAM前后刷INF。

若不设置则根据日期，偶数天刷NAN，奇数天刷INF。

.. _MLUOP_GTEST_UNALIGNED_ADDRESS_RANDOM:

MLUOP_GTEST_UNALIGNED_ADDRESS_RANDOM
#####################################

**功能描述**

设置在GDRAM上申请的空间地址是非64 bytes对齐的，偏移量为1~63的随机值。

**使用方法**

- export MLUOP_GTEST_UNALIGNED_ADDRESS_RANDOM=ON。
- export MLUOP_GTEST_UNALIGNED_ADDRESS_RANDOM=OFF。

.. _MLUOP_GTEST_UNALIGNED_ADDRESS_SET:

MLUOP_GTEST_UNALIGNED_ADDRESS_SET
#####################################

**功能描述**

设置在GDRAM上申请的空间地址是64 bytes对齐的。

**使用方法**

- export MLUOP_GTEST_UNALIGNED_ADDRESS_SET=NUM。

