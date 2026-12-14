cmake_minimum_required(VERSION 3.18)
project(nibblx_ternary VERSION 3.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ISA target for x86_64 builds:
#   NATIVE (default for local source builds, uses -march=native)
#   AVX2   (portable release binary for all Intel/AMD CPUs since 2013)
#   AVX512 (high-throughput release binary for AVX-512 Intel/AMD CPUs)
set(NIBBLX_ISA "NATIVE" CACHE STRING "Target x86_64 ISA: NATIVE, AVX2, AVX512")

set(NIBBLX_CORE_SOURCES
    src/cpu_detect.cpp
    src/nblx_format.cpp
    src/math_ops.cpp
    src/kv_cache.cpp
    src/lm_head.cpp
    src/kernel_scalar.cpp
    src/kernel_avx2.cpp
    src/kernel_avx512.cpp
    src/kernel_neon.cpp
    src/kernel_dispatch.cpp
    src/transformer.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/c_api.cpp
)

add_library(nibblx_obj OBJECT ${NIBBLX_CORE_SOURCES})
target_include_directories(nibblx_obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_definitions(nibblx_obj PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_options(nibblx_obj PRIVATE /O2 /W3)
    if(NIBBLX_ISA STREQUAL "AVX512")
        target_compile_options(nibblx_obj PRIVATE /arch:AVX512)
    else()
        target_compile_options(nibblx_obj PRIVATE /arch:AVX2)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nibblx_obj PRIVATE -O3 -Wall -Wextra -Werror)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(nibblx_obj PRIVATE -Wno-maybe-uninitialized)
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        if(NIBBLX_ISA STREQUAL "AVX2")
            target_compile_options(nibblx_obj PRIVATE -mavx2 -mfma -mbmi2)
        elseif(NIBBLX_ISA STREQUAL "AVX512")
            target_compile_options(nibblx_obj PRIVATE -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mfma -mbmi2)
        else()
            target_compile_options(nibblx_obj PRIVATE -march=native)
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        if(NOT APPLE)
            target_compile_options(nibblx_obj PRIVATE -mcpu=native)
        endif()
    endif()
    set_source_files_properties(src/math_ops.cpp PROPERTIES COMPILE_FLAGS "-fno-fast-math -ffp-contract=off")
endif()

find_package(Threads REQUIRED)
target_link_libraries(nibblx_obj PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(nibblx_obj PUBLIC psapi ws2_32)
endif()

add_library(nibblx_core STATIC $<TARGET_OBJECTS:nibblx_obj>)
target_link_libraries(nibblx_core PUBLIC nibblx_obj)

add_library(nibblx SHARED $<TARGET_OBJECTS:nibblx_obj>)
target_link_libraries(nibblx PUBLIC nibblx_obj)

add_executable(nibblx_tests tests/test_all.cpp)
target_link_libraries(nibblx_tests PRIVATE nibblx_core)

add_executable(nibblx_bench benchmarks/bench_all.cpp)
target_link_libraries(nibblx_bench PRIVATE nibblx_core)

add_executable(nibblx_cli cli/nibblx_cli.cpp)
target_link_libraries(nibblx_cli PRIVATE nibblx_core)

add_executable(nibblx_server cli/nibblx_server.cpp)
target_link_libraries(nibblx_server PRIVATE nibblx_core)

enable_testing()
add_test(NAME nibblx_unit_tests COMMAND nibblx_tests)
