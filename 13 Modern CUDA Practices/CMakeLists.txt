cmake_minimum_required(VERSION 3.24)

project(modern_cuda_practices LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_executable(cuda_vector_add src/vector_add.cu)
add_executable(cuda_reduction src/reduction.cu)

target_include_directories(cuda_vector_add PRIVATE common)
target_include_directories(cuda_reduction PRIVATE common)
target_link_libraries(cuda_vector_add PRIVATE CUDA::cudart)
target_link_libraries(cuda_reduction PRIVATE CUDA::cudart)
