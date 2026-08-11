cmake_minimum_required(VERSION 3.20)
project(project01_gguf_logits LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PROJECT01_GGML_CUDA "Build the parity probe with llama.cpp CUDA" OFF)

set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(GGML_CUDA ${PROJECT01_GGML_CUDA} CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

add_subdirectory(
    "${CMAKE_CURRENT_SOURCE_DIR}/../reference/llama.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp"
    EXCLUDE_FROM_ALL
)

add_executable(project01-gguf-logits project01_gguf_logits.cpp)
target_include_directories(
    project01-gguf-logits
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../reference/llama.cpp/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/../reference/llama.cpp/ggml/include"
)
target_link_libraries(project01-gguf-logits PRIVATE llama ggml)
