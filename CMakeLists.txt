cmake_minimum_required(VERSION 3.16)
project(zinfer CXX)

find_package(Python3 COMPONENTS Interpreter QUIET)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 源码为 UTF-8(含中文注释), MSVC 默认按本地代码页解析会破坏语法。
# CXX 直接用 /utf-8; CUDA 经 nvcc 的 -Xcompiler 转发给主机编译器 cl.exe。
add_compile_options("$<$<AND:$<CXX_COMPILER_ID:MSVC>,$<COMPILE_LANGUAGE:CXX>>:/utf-8>")
if(MSVC AND ZNN_CUDA)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-utf-8")
endif()

# Debug 默认带 /RTC1, 与 Eigen 内核的 /O2 冲突; 本项目不依赖运行时检查
if(MSVC)
    string(REPLACE "/RTC1" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
endif()

option(ZNN_BUILD_TESTS    "Build tests"     ON)
option(ZNN_BUILD_EXAMPLES "Build examples"  ON)
option(ZNN_CUDA "Build CUDA backend (requires nvcc)" OFF)
# 里程碑 2+ 启用的后端开关: ZNN_CUDA / ZNN_METAL / ZNN_VULKAN / ZNN_ONEDNN
# 唯一默认三方依赖 Eigen 于实现阶段引入 third_party/eigen

# 算子源清单: 新增算子在此加一行(与 operator_list.cpp 的注册行对应);
# 异构后端内核为同名异后缀文件(conv2d.cu/.mm/.comp), 里程碑 2+ 按开关加入
set(ZNN_OPERATORS
    src/operators/shared.cpp
    src/operators/arange.cpp
    src/operators/randn.cpp
    src/operators/add.cpp
    src/operators/sub.cpp
    src/operators/mul.cpp
    src/operators/div.cpp
    src/operators/neg.cpp
    src/operators/exp.cpp
    src/operators/log.cpp
    src/operators/sqrt.cpp
    src/operators/relu.cpp
    src/operators/leaky.cpp
    src/operators/prelu.cpp
    src/operators/gelu.cpp
    src/operators/sigmoid.cpp
    src/operators/tanh.cpp
    src/operators/silu.cpp
    src/operators/softmax.cpp
    src/operators/sum.cpp
    src/operators/mean.cpp
    src/operators/matmul.cpp
    src/operators/matmul_eigen.cpp
    src/operators/linear_eigen.cpp
    src/operators/conv2d_eigen.cpp
    src/operators/linear.cpp
    src/operators/cat.cpp
    src/operators/stack.cpp
    src/operators/conv2d.cpp
    src/operators/max_pool2d.cpp
    src/operators/avg_pool2d.cpp
    src/operators/upsample2x.cpp
    src/operators/pixel_shuffle.cpp
    src/operators/layer_norm.cpp
    src/cpu_memory.cpp
    src/cpu_layout.cpp
    src/operators/batch_norm2d.cpp
    src/operators/simple_gate.cpp
    src/operators/attention.cpp
    src/operators/embedding.cpp
    src/operators/cross_entropy.cpp
    src/operators/mse.cpp
    src/operators/transpose.cpp
    src/operators/reshape.cpp
    src/operators/permute.cpp
    src/operators/slice.cpp
    src/operators/operator_list.cpp
)

# 层源清单: 一层一文件(ActivationLayer 服务 4 种激活, Pool2dLayer 服务 2 种池化)
set(ZNN_LAYERS
    src/layers/layer_factory.cpp
    src/layers/linear.cpp
    src/layers/conv2d.cpp
    src/layers/batch_norm2d.cpp
    src/layers/layer_norm.cpp
    src/layers/embedding.cpp
    src/layers/dropout.cpp
    src/layers/activation.cpp
    src/layers/flatten.cpp
    src/layers/pool2d.cpp
)

# 优化器源清单: 一个优化器一文件
set(ZNN_OPTIM
    src/optim/optimizer_factory.cpp
    src/optim/sgd.cpp
    src/optim/adam.cpp
    src/optim/adamw.cpp
)

if(ZNN_CUDA)
    enable_language(CUDA)
    # dynlib 包含 cublasLt.h(CUDA 头文件), 必须用 nvcc 编译
    set_source_files_properties(src/dynlib.cpp PROPERTIES LANGUAGE CUDA)
    set(ZNN_CUDA_SRC
        src/backends/cuda/cuda_device.cu
        src/backends/cuda/cuda_gemm.cu
        src/backends/cuda/cuda_kernels.cu
        src/backends/cuda/cuda_kernels2.cu
        src/backends/cuda/cuda_kernels3.cu
        src/backends/cuda/linear_cuda.cu)
    set(CUDA_STANDARD 17)
endif()
# 未编入的后端: 槽位为 nullptr, 派发器透明回落(backend_slots.hpp; 无 stub)

# ---- Vulkan 后端(跨平台 GPU 计算; SPIR-V 构建期生成, 见 tools/gen_spirv.py) ----
option(ZNN_VULKAN "Vulkan compute backend" OFF)
if(ZNN_VULKAN)
    set(ZNN_VULKAN_SRC
        src/backends/vulkan/vulkan_device.cpp
        src/backends/vulkan/vulkan_kernels.cpp)
endif()

# ---- Metal 后端(Apple GPU; MSL 运行时编译, 仅 APPLE 平台) ----
option(ZNN_METAL "Metal compute backend (Apple only)" OFF)
if(ZNN_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "ZNN_METAL requires Apple platform")
    endif()
    enable_language(OBJCXX)
    set(ZNN_METAL_SRC
        src/backends/metal/metal_device.mm
        src/backends/metal/metal_kernels.mm)
    set_source_files_properties(src/backends/metal/metal_device.mm
                                src/backends/metal/metal_kernels.mm
                                PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

option(ZNN_BUILD_DLL "Build znn as shared library (DLL)" OFF)

if(ZNN_BUILD_DLL)
    add_library(znn SHARED
        src/znn_internal.cpp
        src/grad_scaler.cpp
        src/backends/onednn/onednn.cpp
        src/dynlib.cpp
        src/autograd.cpp
        src/op_dispatcher.cpp
        ${ZNN_OPERATORS}
        ${ZNN_LAYERS}
        ${ZNN_OPTIM}
        ${ZNN_CUDA_SRC}
        ${ZNN_VULKAN_SRC}
        ${ZNN_METAL_SRC}
    )
    # 仅导出 ZNN_API 标注的公共 API(7 类 ~150 方法), 非 WINDOWS_EXPORT_ALL
    target_compile_definitions(znn PRIVATE ZNN_BUILDING ZNN_SHARED)
    target_compile_definitions(znn INTERFACE ZNN_SHARED)
else()
    add_library(znn
        src/znn_internal.cpp
        src/grad_scaler.cpp
        src/backends/onednn/onednn.cpp
        src/dynlib.cpp
        src/autograd.cpp
        src/op_dispatcher.cpp
        ${ZNN_OPERATORS}
        ${ZNN_LAYERS}
        ${ZNN_OPTIM}
        ${ZNN_CUDA_SRC}
        ${ZNN_VULKAN_SRC}
        ${ZNN_METAL_SRC}
    )
endif()
target_include_directories(znn PUBLIC include PRIVATE src third_party/eigen
    third_party/onednn/include)
if(ZNN_VULKAN AND NOT ANDROID)
    # Android 用 NDK sysroot 自带 vulkan 头(第三方头是 Windows 版)
    target_include_directories(znn PRIVATE third_party/vulkan/include)
endif()
if(ZNN_CUDA AND CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES)
    # dynlib.hpp is included by ordinary C++ translation units as well as
    # .cu files; expose the CUDA headers to those host compilations.
    target_include_directories(znn PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

if(Python3_Interpreter_FOUND)
    add_custom_target(kernel_coverage
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_kernel_coverage.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Generating backend kernel coverage table")
endif()
if(ZNN_CUDA)
    target_compile_definitions(znn PRIVATE ZNN_CUDA)
endif()
if(ZNN_VULKAN)
    target_compile_definitions(znn PRIVATE ZNN_VULKAN)
    # 加载器全动态(vulkan_device.cpp 经 LoadLibrary/dlopen + GetProcAddress
    # 解析全部入口点, 与 dynlib 同哲学) —— 无链接期依赖, 驱动自带即用
    # SPIR-V 头构建期生成(gen/ 不入库): 生成到 <build>/vkgen 下并保持
    # backends/vulkan/gen/ 前缀, 源码 include 路径不变。
    # 依赖宿主 Python + glslang(默认 third_party/glslang/bin/glslang.exe,
    # 可用 GLSLANG 环境变量改指 SDK 内对应平台的 glslang —— Android 交叉
    # 构建机注意); TEMP 重定向到构建目录(glslang 对 C: 系统临时目录 EACCES)。
    if(NOT Python3_Interpreter_FOUND)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
    endif()
    file(GLOB ZNN_VK_SHADERS ${CMAKE_SOURCE_DIR}/src/backends/vulkan/shaders/*.comp)
    set(ZNN_VKGEN ${CMAKE_CURRENT_BINARY_DIR}/vkgen)
    set(ZNN_VK_HEADERS)
    foreach(sh ${ZNN_VK_SHADERS})
        get_filename_component(n ${sh} NAME_WE)
        list(APPEND ZNN_VK_HEADERS ${ZNN_VKGEN}/backends/vulkan/gen/${n}.h)
    endforeach()
    # 头作为 OUTPUT 并列入 znn 源: 生成头变化会触发 vulkan_kernels.cpp 重编
    # (BYPRODUCTS 不建依赖边 —— 曾因此把旧 SPIR-V 链进 DLL, 排查一下午)
    add_custom_command(
        OUTPUT ${ZNN_VK_HEADERS}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ZNN_VKGEN}/tmp
        COMMAND ${CMAKE_COMMAND} -E env
            TEMP=${ZNN_VKGEN}/tmp TMP=${ZNN_VKGEN}/tmp
            ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_spirv.py
            ${ZNN_VKGEN}/backends/vulkan/gen
        DEPENDS ${ZNN_VK_SHADERS} ${CMAKE_SOURCE_DIR}/tools/gen_spirv.py
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Generating Vulkan SPIR-V headers")
    target_sources(znn PRIVATE ${ZNN_VK_HEADERS})
    target_include_directories(znn PRIVATE ${ZNN_VKGEN})
endif()
if(ZNN_METAL)
    target_compile_definitions(znn PRIVATE ZNN_METAL)
    target_link_libraries(znn PRIVATE "-framework Metal" "-framework Foundation" "-framework MetalPerformanceShaders" "-framework MetalPerformanceShadersGraph" "-framework CoreVideo")
endif()
if(WIN32 AND ZNN_CUDA)
    target_link_libraries(znn PRIVATE d3d11 dxgi)
endif()

# Eigen 多线程 GEMM 走 OpenMP(MSVC /openmp; gcc/clang -fopenmp 由下方统一)
if(MSVC)
    target_compile_options(znn PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>")
endif()
# Apple Clang 需要外部 libomp；Mac 默认启用，显式关闭仅用于回退对照。
# CUDA 构建恢复 OpenMP: 当年 0xC0000409 系静态库场景(见 BENCH/DEVLOG),
# DLL 形态经 C1.1 稳定性验证通过; znn 自研 CPU 内核(LN tiled/Eigen/elementwise)依赖它多线程。
if(MSVC)
    target_compile_options(znn PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/openmp>")
elseif(APPLE)
    option(ZNN_APPLE_OPENMP "Enable multithreaded CPU kernels on Apple (requires libomp)" ON)
    if(ZNN_APPLE_OPENMP)
        find_package(OpenMP REQUIRED COMPONENTS CXX)
        target_link_libraries(znn PRIVATE OpenMP::OpenMP_CXX)
    endif()
elseif(NOT APPLE AND NOT ANDROID)
    find_package(OpenMP REQUIRED)
    target_link_libraries(znn PRIVATE OpenMP::OpenMP_CXX)
endif()
# Android(NDK): 无 OpenMP 运行时, CPU 内核单线程构建

# Eigen: 唯一三方依赖(header-only), kernels[CPU] 快速内核使用

option(ZNN_BUILD_TESTKIT "Build ztestkit matrix runner" ON)
if(ZNN_BUILD_TESTKIT)
    enable_testing()
    if(ZNN_CUDA)
        find_package(CUDAToolkit REQUIRED)
    endif()
    add_subdirectory(ztestkit)
    if(ZNN_CUDA)
        target_compile_definitions(ztestkit PRIVATE ZNN_CUDA)
        target_compile_definitions(zbench PRIVATE ZNN_CUDA)
        target_include_directories(ztestkit PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_include_directories(zbench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    endif()
endif()

if(ZNN_BUILD_TESTS)
    enable_testing()
    add_executable(znn_test tests/test_smoke.cpp)
    target_include_directories(znn_test PRIVATE src)
    target_link_libraries(znn_test PRIVATE znn)
    add_test(NAME smoke COMMAND znn_test)
    add_executable(upsample_gradient_test tests/upsample_gradient.cpp)
    target_link_libraries(upsample_gradient_test PRIVATE znn)
    add_test(NAME upsample_gradient COMMAND upsample_gradient_test)

    add_executable(opt_grad_test tests/opt_grad_test.cpp)
    target_link_libraries(opt_grad_test PRIVATE znn)
    add_test(NAME opt_grad COMMAND opt_grad_test)

    add_executable(znn_bench tests/bench.cpp)
    target_link_libraries(znn_bench PRIVATE znn)

    if(ZNN_CUDA)
        add_executable(gpu_smoke tests/gpu_smoke.cpp)
    endif()
    if(ZNN_VULKAN)
        add_executable(gpu_vulkan tests/gpu_vulkan.cpp)
        target_link_libraries(gpu_vulkan PRIVATE znn)
    endif()
    if(ZNN_CUDA)
        target_link_libraries(gpu_smoke PRIVATE znn)
        add_executable(gpu_bench tests/gpu_bench.cpp)
        target_link_libraries(gpu_bench PRIVATE znn)
        set_source_files_properties(tests/gpu_bench.cpp PROPERTIES LANGUAGE CUDA)
        add_executable(hello tests/hello.cpp)
        target_link_libraries(hello PRIVATE znn)
    endif()
endif()

if(ZNN_BUILD_EXAMPLES)
    add_subdirectory(examples/mnist)
endif()
