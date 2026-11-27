# astx_bpm: the model as a command-line program, with no dependencies but ffmpeg (on the PATH) to read audio.
#
#   cmake -B build && cmake --build build && build/astx_bpm --check
cmake_minimum_required(VERSION 3.22)
project(astx_bpm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(astx_bpm
    src/main.cpp
    src/ConvStack.cpp
    src/MelFeatures.cpp
    src/PulseNetwork.cpp
    src/Resampler.cpp
    src/TempoFinder.cpp
    src/Transform.cpp)

target_compile_definitions(astx_bpm PRIVATE ASTX_WEIGHTS="${CMAKE_CURRENT_SOURCE_DIR}/weights/tempo_network.bin")
