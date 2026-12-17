cmake_minimum_required(VERSION 3.22)
project(micromani_trt_ec LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86) # Default SM 8.6 (RTX 3090); use -DCMAKE_CUDA_ARCHITECTURES=87 for Jetson AGX Orin
endif()

find_package(CUDAToolkit REQUIRED)

set(TRT_ROOT "$ENV{TRT_ROOT}" CACHE PATH "Path to TensorRT 10.x SDK root (e.g., /usr on Jetson or TensorRT-10.7.x on Windows/Linux)")
if(NOT TRT_ROOT)
    message(FATAL_ERROR "Please set TRT_ROOT via -DTRT_ROOT=/path/to/TensorRT-10.x (or /usr on Jetson) or TRT_ROOT environment variable.")
endif()

add_executable(ec_trt_bench
    main.cpp
    preprocess_kernel.cu
)

target_include_directories(ec_trt_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    "${TRT_ROOT}/include"
)

target_link_directories(ec_trt_bench PRIVATE
    "${TRT_ROOT}/lib"
)

if(WIN32)
    target_link_libraries(ec_trt_bench PRIVATE
        nvinfer_10
        nvonnxparser_10
        CUDA::cudart
    )
else()
    target_link_libraries(ec_trt_bench PRIVATE
        nvinfer
        nvonnxparser
        CUDA::cudart
    )
endif()

if(MSVC)
    target_compile_options(ec_trt_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /wd4996>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -allow-unsupported-compiler -Xcompiler=/O2,/EHsc,/wd4996>
    )
else()
    target_compile_options(ec_trt_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )
endif()
