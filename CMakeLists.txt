cmake_minimum_required(VERSION 3.16)
project(handtracker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio highgui dnn)

# Discover ONNX Runtime (works with Homebrew on macOS and standard Linux prefixes).
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime onnxruntime/core/session
    HINTS /opt/homebrew/opt/onnxruntime/include /usr/local/opt/onnxruntime/include
)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS /opt/homebrew/opt/onnxruntime/lib /usr/local/opt/onnxruntime/lib
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR
        "ONNX Runtime not found. On macOS: brew install onnxruntime. "
        "Or pass -DONNXRUNTIME_INCLUDE_DIR=... -DONNXRUNTIME_LIBRARY=...")
endif()

add_library(handtracker_core STATIC
    src/hand_skeleton.cpp
    src/pose_library.cpp
)
target_include_directories(handtracker_core PUBLIC src)
target_compile_options(handtracker_core PRIVATE -Wall -Wextra -Wpedantic)

add_library(handtracker_onnx STATIC
    src/onnx_hand_detector.cpp
)
target_include_directories(handtracker_onnx PUBLIC src ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(handtracker_onnx PUBLIC handtracker_core ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY})
target_compile_options(handtracker_onnx PRIVATE -Wall -Wextra -Wpedantic)

add_executable(handtracker
    src/main.cpp
    src/cv_camera_tracker.cpp
)
target_link_libraries(handtracker PRIVATE handtracker_onnx)
target_compile_options(handtracker PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_skeleton tests/test_skeleton.cpp)
    target_link_libraries(test_skeleton PRIVATE handtracker_core)
    target_compile_options(test_skeleton PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_skeleton COMMAND test_skeleton)

    add_executable(test_pose_library tests/test_pose_library.cpp)
    target_link_libraries(test_pose_library PRIVATE handtracker_core)
    target_compile_options(test_pose_library PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME test_pose_library COMMAND test_pose_library)

    add_executable(test_onnx_models tests/test_onnx_models.cpp)
    target_link_libraries(test_onnx_models PRIVATE handtracker_onnx)
    target_compile_options(test_onnx_models PRIVATE -Wall -Wextra -Wpedantic)
    add_test(
        NAME test_onnx_models
        COMMAND test_onnx_models
                "${CMAKE_CURRENT_SOURCE_DIR}/models/palm_detection_mediapipe_2023feb.onnx"
                "${CMAKE_CURRENT_SOURCE_DIR}/models/handpose_estimation_mediapipe_2023feb.onnx"
    )
endif()
