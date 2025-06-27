# Set CMake version for better configuration execution
cmake_minimum_required(VERSION 3.22.0)
# cmake_policy()
project(gallite VERSION 0.1.0 LANGUAGES CXX C)

# set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)

message(STATUS "${CMAKE_GENERATOR_PLATFORM}")
message(STATUS "Using CMake ${CMAKE_VERSION} to make ${PROJECT_NAME}")

message("TEST-TEST-TEST!")


# Show a path to additional auxiliary CMake scripts
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake_modules")

option(BUILD_SHARED_LIBS "Build shared libraries instead of static" ON)

# option(BUILD_DOCS "Build Doxygen-based documentation" OFF)
# option(BUILD_EXAMPLES "Build examples" ON)
# option(BUILD_PYTHON_WRAPPERS "Generate Python wrappers" ON)

# string(
#     APPEND _opts
#     "$<IF:$<CXX_COMPILER_ID:MSVC>,"
#         "/W4;$<$<CONFIG:RELEASE>:/O2>,"
#         "-Wall;-Wextra;-Werror;"
#             "$<$<CONFIG:RELEASE>:-O3>"
#             "$<$<CXX_COMPILER_ID:Clang>:-stdlib=libc++>"
#     ">"
# )

# add_compile_options("${_opts}")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set C++-17 standard publicly
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# set(CMAKE_VERBOSE_MAKEFILE ON)

# if(NOT CMAKE_BUILD_TYPE)
#   set(CMAKE_BUILD_TYPE Release)
# endif()

# set(CMAKE_CXX_FLAGS "-Wall -Wextra")

add_library(gallite)

find_package(PkgConfig REQUIRED)

target_include_directories(${PROJECT_NAME}
    # PRIVATE
    #     # where the library itself will look for its internal headers

    PUBLIC
        # where top-level project will look for the library's public headers
        "${PROJECT_SOURCE_DIR}/include"
        "${PROJECT_BINARY_DIR}/include"

        # "${CMAKE_CURRENT_SOURCE_DIR}/src"        
        # "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        # where external projects will look for the library's public headers
        # "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)

# Add subdirectory with headers
add_subdirectory("include")

# Add subdirectory with source code
add_subdirectory("src")

# Specify the library

message(${CMAKE_CURRENT_SOURCE_DIR})
message(${PROJECT_SOURCE_DIR})
message(${PROJECT_BINARY_DIR})

# target_include_directories(${PROJECT_NAME}
#     PRIVATE
#         # where the library itself will look for its internal headers
#         ${CMAKE_CURRENT_SOURCE_DIR}/src
#     PUBLIC
#         # where top-level project will look for the library's public headers
#         $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
#         # where external projects will look for the library's public headers
#         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
# )

set(public_headers
    include/gallite.hpp
    # "${PR}"
    include/array/array.hpp
    include/array/
    include/basisfunc/
    include/core/
    "${PROJECT_BINARY_DIR}/include"
)
# note that ${public_headers} has to be in quotes 
set_target_properties(${PROJECT_NAME} PROPERTIES PUBLIC_HEADER "${public_headers}")

# target_compile_options(${PROJECT_NAME} PRIVATE -O0 -DNDEBUG)
# Get the pkg-config
find_package(PkgConfig REQUIRED)

# Get the OpenMP
find_package(OpenMP REQUIRED)

# include(CTest)
# enable_testing()

set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)

find_package(Python3 3.10 COMPONENTS Development REQUIRED) # NumPy 
find_package(PythonLibs 3.10 COMPONENTS Development REQUIRED) # NumPy 

include_directories(${Python3_INCLUDE_DIRS}
                    ${Python3_NumPy_INCLUDE_DIRS})

target_link_libraries(${PROJECT_NAME} python3.10 OpenMP::OpenMP_CXX) # numpy 
# target_link_libraries(${PROJECT_NAME} PRIVATE OpenMP::OpenMP_CXX)

option(BUILD_TESTS "Build tests" ON)
option(BUILD_COVERAGE "Generate code coverage report" OFF)

if(BUILD_TESTS)
    include(CTest)
    add_subdirectory("tests")
endif()
