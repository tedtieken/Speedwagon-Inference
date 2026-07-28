# Speedwagon release CPU baseline for Linux x86-64.
#
# x86-64-v2 is the newest baseline supported by the project's 2012 Sandy Bridge
# witness systems. Keep every post-v2 ggml ISA switch explicitly OFF: ggml adds
# per-target -m* flags after global compiler flags, so -march alone is not enough.

execute_process(
    COMMAND uname -m
    OUTPUT_VARIABLE SPEEDWAGON_HOST_ARCH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT SPEEDWAGON_HOST_ARCH MATCHES "^(x86_64|AMD64|amd64)$")
    message(FATAL_ERROR
        "portable-x86-64-v2.cmake targets Linux x86-64 only "
        "(uname -m is ${SPEEDWAGON_HOST_ARCH})")
endif()

set(CMAKE_C_FLAGS   "-march=x86-64-v2" CACHE STRING "Speedwagon portable C flags" FORCE)
set(CMAKE_CXX_FLAGS "-march=x86-64-v2" CACHE STRING "Speedwagon portable C++ flags" FORCE)
set(CMAKE_ASM_FLAGS "-march=x86-64-v2" CACHE STRING "Speedwagon portable ASM flags" FORCE)
# The compiler driver can perform code generation again at link time (for
# example with IPO/LTO). Pin every link action that can produce executable code;
# static archives use ar and therefore deliberately receive no compiler flag.
set(CMAKE_EXE_LINKER_FLAGS    "-march=x86-64-v2" CACHE STRING "Speedwagon portable executable link flags" FORCE)
set(CMAKE_SHARED_LINKER_FLAGS "-march=x86-64-v2" CACHE STRING "Speedwagon portable shared-library link flags" FORCE)
set(CMAKE_MODULE_LINKER_FLAGS "-march=x86-64-v2" CACHE STRING "Speedwagon portable module link flags" FORCE)
# Reused build trees can retain configuration-specific flags from an earlier
# `-march=native` configure. These are appended after the generic flags, so
# clear and re-pin every Release suffix too (the last -march wins).
set(CMAKE_C_FLAGS_RELEASE   "-O3 -DNDEBUG" CACHE STRING "Speedwagon portable Release C flags" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "Speedwagon portable Release C++ flags" FORCE)
set(CMAKE_ASM_FLAGS_RELEASE "-O3 -DNDEBUG" CACHE STRING "Speedwagon portable Release ASM flags" FORCE)
set(CMAKE_EXE_LINKER_FLAGS_RELEASE    "-march=x86-64-v2" CACHE STRING "Speedwagon portable Release executable link flags" FORCE)
set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "-march=x86-64-v2" CACHE STRING "Speedwagon portable Release shared-library link flags" FORCE)
set(CMAKE_MODULE_LINKER_FLAGS_RELEASE "-march=x86-64-v2" CACHE STRING "Speedwagon portable Release module link flags" FORCE)

set(GGML_NATIVE           OFF CACHE BOOL "Disable host-native code generation" FORCE)
set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "Build only the portable CPU variant" FORCE)
set(GGML_SSE42            ON  CACHE BOOL "x86-64-v2 includes SSE4.2" FORCE)
set(GGML_AVX              OFF CACHE BOOL "AVX is above x86-64-v2" FORCE)
set(GGML_AVX_VNNI         OFF CACHE BOOL "AVX-VNNI is above x86-64-v2" FORCE)
set(GGML_AVX2             OFF CACHE BOOL "AVX2 is above x86-64-v2" FORCE)
set(GGML_BMI2             OFF CACHE BOOL "BMI2 is above x86-64-v2" FORCE)
set(GGML_AVX512           OFF CACHE BOOL "AVX-512 is above x86-64-v2" FORCE)
set(GGML_AVX512_VBMI      OFF CACHE BOOL "AVX-512 VBMI is above x86-64-v2" FORCE)
set(GGML_AVX512_VNNI      OFF CACHE BOOL "AVX-512 VNNI is above x86-64-v2" FORCE)
set(GGML_AVX512_BF16      OFF CACHE BOOL "AVX-512 BF16 is above x86-64-v2" FORCE)
set(GGML_FMA              OFF CACHE BOOL "FMA is above x86-64-v2" FORCE)
set(GGML_F16C             OFF CACHE BOOL "F16C is above x86-64-v2" FORCE)
set(GGML_AMX_TILE         OFF CACHE BOOL "AMX is above x86-64-v2" FORCE)
set(GGML_AMX_INT8         OFF CACHE BOOL "AMX is above x86-64-v2" FORCE)
set(GGML_AMX_BF16         OFF CACHE BOOL "AMX is above x86-64-v2" FORCE)

# Embedded web UI: OFF for every release/portable build (todo-2-43f, shape (c)).
# With both OFF, tools/ui provisions offline and deterministically (no npm, no Hugging
# Face fetch) and llama-ui-embed emits an empty asset table -- so _ff_llama-server builds
# from a clean checkout with zero network. ff chat serves its branded UI via --path and
# ff serve runs --no-webui, so no user-facing surface needs the embedded upstream assets.
# Opt back in with -DLLAMA_BUILD_UI=ON -DHF_UI_VERSION=b9867 (see the fork CMake comment).
set(LLAMA_BUILD_UI        OFF CACHE BOOL "No embedded web UI in release builds (todo-2-43f)" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "No prebuilt-UI fetch in release builds (todo-2-43f)" FORCE)

message(STATUS "Speedwagon portable CPU baseline: x86-64-v2 (SSE4.2; no AVX/FMA/BMI2)")
