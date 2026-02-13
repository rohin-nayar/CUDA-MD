cmake_minimum_required(VERSION 3.10)
# Set compiler before project definition
set(CMAKE_C_COMPILER "gcc-10")
set(CMAKE_CXX_COMPILER "g++-10")
project(md)

# Basic settings
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Project structure
set(SRC_DIR ${CMAKE_SOURCE_DIR}/../src)
set(INCLUDE_DIR ${CMAKE_SOURCE_DIR}/../include)
set(TESTS_DIR ${CMAKE_SOURCE_DIR}/../tests)
set(CUDA_DIR ${CMAKE_SOURCE_DIR}/../CUDA)

# Set include directories
include_directories(${CMAKE_SOURCE_DIR}/.. ${INCLUDE_DIR})

# Define source files
set(COMMON_SOURCES ${SRC_DIR}/md_functions.cpp)
set(MAIN_SOURCE ${SRC_DIR}/md.cpp)
set(SERIAL_SOURCE ${SRC_DIR}/md_serial.cpp)
set(PARALLEL_SOURCE ${SRC_DIR}/md_par.cpp)
set(TEST_SOURCE ${TESTS_DIR}/md_tests.cpp)

# Find required packages
find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED COMPONENTS unit_test_framework)

# Main executables
add_executable(md ${MAIN_SOURCE} ${COMMON_SOURCES} ${SERIAL_SOURCE})
add_executable(mdpar ${MAIN_SOURCE} ${COMMON_SOURCES} ${PARALLEL_SOURCE})
target_link_libraries(mdpar PRIVATE OpenMP::OpenMP_CXX)

# Testing setup
enable_testing()
add_executable(unittests ${TEST_SOURCE} ${COMMON_SOURCES} ${SERIAL_SOURCE})
target_link_libraries(unittests PRIVATE Boost::unit_test_framework)
target_compile_definitions(unittests PRIVATE 
    BOOST_TEST_DYN_LINK 
    BOOST_TEST_MODULE=MDSimulationTests
)
add_test(NAME UnitTests COMMAND unittests)
add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS unittests
    COMMENT "Running unit tests"
)

# Define the CUDA-specific main source
set(CUDA_MAIN_SOURCE ${SRC_DIR}/md_cuda.cpp)

# CUDA support (optional)
option(WITH_CUDA "Build with CUDA support" ON)
if(WITH_CUDA)
    find_package(CUDA)
    if(CUDA_FOUND)
        message(STATUS "CUDA found, building GPU version")
        
        # Set CUDA flags
        set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} -arch sm_86 -O3)
        include_directories(${CUDA_INCLUDE_DIRS})
        
        # Use OpenMP flags globally for CUDA compilation
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
        
        # Add CUDA executable using md_cuda.cpp instead of md.cpp
        cuda_add_executable(mdcuda 
            ${CUDA_MAIN_SOURCE}  # Use md_cuda.cpp instead of md.cpp 
            ${COMMON_SOURCES} 
            ${CUDA_DIR}/LJForce_GPU.cu
        )
        
        # Use set_property for compile definitions instead of target_compile_definitions
        set_property(TARGET mdcuda PROPERTY COMPILE_DEFINITIONS CUDA_ENABLED)
    else()
        message(WARNING "CUDA not found, skipping GPU version")
    endif()
endif()

# Documentation with Doxygen
find_package(Doxygen)
if(DOXYGEN_FOUND)
    set(DOXYGEN_OUTPUT_DIR "${CMAKE_BINARY_DIR}/docs")
    
    # Doc target that first generates a Doxyfile and then runs Doxygen
    file(GLOB CPP_FILES ${SRC_DIR}/*.cpp)
    add_custom_target(doc DEPENDS ${CPP_FILES}
        COMMAND ${DOXYGEN_EXECUTABLE} -g Doxyfile
        COMMAND sed -i 's|OUTPUT_DIRECTORY.*|OUTPUT_DIRECTORY = ${DOXYGEN_OUTPUT_DIR}|g' Doxyfile
        COMMAND sed -i 's|PROJECT_NAME.*|PROJECT_NAME = "Molecular Dynamics"|g' Doxyfile
        COMMAND sed -i 's|INPUT.*|INPUT = ${SRC_DIR} ${INCLUDE_DIR} ${CUDA_DIR} ${TESTS_DIR} ${CMAKE_SOURCE_DIR}/../mainpage.md|g' Doxyfile
        COMMAND sed -i 's|USE_MDFILE_AS_MAINPAGE.*|USE_MDFILE_AS_MAINPAGE = ${CMAKE_SOURCE_DIR}/../mainpage.md|g' Doxyfile
        COMMAND sed -i 's|MARKDOWN_SUPPORT.*|MARKDOWN_SUPPORT = YES|g' Doxyfile
        COMMAND sed -i 's|RECURSIVE.*|RECURSIVE = YES|g' Doxyfile
        COMMAND sed -i 's|EXTRACT_ALL.*|EXTRACT_ALL = YES|g' Doxyfile
        COMMAND sed -i 's|GENERATE_LATEX.*|GENERATE_LATEX = NO|g' Doxyfile
        COMMAND sed -i 's|FILE_PATTERNS.*|FILE_PATTERNS = *.cpp *.h *.cu *.cuh *.md|g' Doxyfile
        COMMAND ${DOXYGEN_EXECUTABLE} Doxyfile
        COMMENT "Generating documentation with Doxygen"
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    )
else()
    message(STATUS "Doxygen not found: Documentation disabled")
endif(DOXYGEN_FOUND)

# Clean target (similar to clean: rm -f *.o $(TARGET) rm -rf html in Makefile)
add_custom_target(clean-all
    COMMAND ${CMAKE_COMMAND} --build . --target clean
    COMMAND rm -f ${CMAKE_BINARY_DIR}/*.o
    COMMAND rm -f ${CMAKE_BINARY_DIR}/md ${CMAKE_BINARY_DIR}/mdpar ${CMAKE_BINARY_DIR}/mdcuda ${CMAKE_BINARY_DIR}/unittests
    COMMAND rm -rf ${CMAKE_BINARY_DIR}/docs
    COMMENT "Cleaning build files and documentation"
)