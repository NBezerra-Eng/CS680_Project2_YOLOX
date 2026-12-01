cmake_minimum_required(VERSION 3.20)
project(CS680_Project2_YOLOX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgcodecs dnn)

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
