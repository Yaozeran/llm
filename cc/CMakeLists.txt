cmake_minimum_required(VERSION 3.16)
project(ai LANGUAGES CXX)

find_package(CURL REQUIRED)
set(PREPARE_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../python/.venv/bin/python"
    CACHE FILEPATH "Python interpreter with tiktoken and NumPy")

add_executable(prepare src/ai/prepare.cpp)
target_compile_features(prepare PRIVATE cxx_std_17)
target_link_libraries(prepare PRIVATE CURL::libcurl)
target_compile_definitions(prepare PRIVATE
    PREPARE_PYTHON="${PREPARE_PYTHON}"
    PREPARE_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/../python/pre-train/prepare.py"
    PREPARE_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../python/data/shakespeare")
