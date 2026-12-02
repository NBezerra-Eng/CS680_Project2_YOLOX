cmake_minimum_required(VERSION 3.20)
project(CS680_Project2_YOLOX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgcodecs imgproc dnn highgui)

add_executable(CS680_Project2_YOLOX main.cpp)
target_link_libraries(CS680_Project2_YOLOX PRIVATE ${OpenCV_LIBS})

include(CTest)
if(BUILD_TESTING)
    add_test(NAME reader_dimensions COMMAND CS680_Project2_YOLOX
        --read-image "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny.ppm")
    set_tests_properties(reader_dimensions PROPERTIES PASS_REGULAR_EXPRESSION "tiny.ppm: 3 x 2")
    add_test(NAME reader_missing COMMAND CS680_Project2_YOLOX
        --read-image "${CMAKE_CURRENT_BINARY_DIR}/nonexistent-image.png")
    set_tests_properties(reader_missing PROPERTIES WILL_FAIL TRUE)
    add_test(NAME shared_setup COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/setup.sh")
endif()

find_package(libzip CONFIG REQUIRED)
add_executable(driveseg_census census.cpp)
target_link_libraries(driveseg_census PRIVATE opencv_imgcodecs libzip::zip)
if(BUILD_TESTING)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME census_pairs COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/census.py"
        "$<TARGET_FILE:driveseg_census>")
endif()

add_library(yolox_cpu STATIC yolox.cpp)
target_link_libraries(yolox_cpu PUBLIC opencv_dnn opencv_imgproc)
target_include_directories(yolox_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
add_executable(driveseg_detect detect.cpp)
target_link_libraries(driveseg_detect PRIVATE yolox_cpu opencv_imgcodecs)
if(BUILD_TESTING)
    add_executable(test_yolox tests/yolox.cpp)
    target_link_libraries(test_yolox PRIVATE yolox_cpu)
    add_test(NAME yolox_geometry COMMAND test_yolox)
endif()

add_executable(driveseg_infer infer.cpp)
target_link_libraries(driveseg_infer PRIVATE yolox_cpu opencv_imgcodecs opencv_highgui libzip::zip)
if(BUILD_TESTING)
    add_test(NAME inference_resume COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/infer.py")
endif()

add_executable(driveseg_export export.cpp)
target_link_libraries(driveseg_export PRIVATE opencv_imgproc opencv_imgcodecs libzip::zip)
if(BUILD_TESTING)
    add_test(NAME census_selection COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/census_selection.py")
    add_test(NAME video_export COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/video_export.py"
        "$<TARGET_FILE:driveseg_export>")
endif()
if(BUILD_TESTING)
    add_test(NAME verify_selection COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_selection.py")
endif()
