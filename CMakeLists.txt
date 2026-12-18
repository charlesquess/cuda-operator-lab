cmake_minimum_required(VERSION 3.18)
project(cuda_operator_lab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_operator_lab
  src/main.cu
  src/kernels.cu
)
target_include_directories(cuda_operator_lab PRIVATE include)
target_link_libraries(cuda_operator_lab PRIVATE CUDA::cudart)
target_compile_options(cuda_operator_lab PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
)
