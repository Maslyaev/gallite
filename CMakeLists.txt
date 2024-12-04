# Set CMake version for better configuration execution
cmake_minimum_required(VERSION 3.22.0)
# cmake_policy()
project(GalLite VERSION 0.1.0 LANGUAGES CXX C)

# set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)

# set_target_properties(${PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)

message(STATUS "Using CMake ${CMAKE_VERSION} to make ${PROJECT_NAME}")

# Show a path to additional auxiliary CMake scripts
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake_modules")


option(BUILD_SHARED_LIBS "Build shared libraries instead of static" ON)
option(BUILD_TESTS "Build tests" ON)
option(BUILD_DOCS "Build Doxygen-based documentation" OFF)
option(BUILD_EXAMPLES "Build examples" ON)
option(BUILD_COVERAGE "Generate code coverage report" OFF)
option(BUILD_PYTHON_WRAPPERS "Generate Python wrappers" ON)

# For easier code navigation and interaction in editors.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set C++-17 standard publicly
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# add_library(${PROJECT_NAME}) # src/gallite.cpp
add_library(${PROJECT_NAME} src/gallite.cpp
                            # src/deq/equation.cpp
) # 
add_subdirectory("src")

# Add subdirectory with headers
add_subdirectory("include")

# Add external sources/headers
# add_subdirectory("external")

# Specify the library


message(${CMAKE_CURRENT_SOURCE_DIR})
message(${PROJECT_SOURCE_DIR})
message(${PROJECT_BINARY_DIR})

target_include_directories(${PROJECT_NAME}
    PRIVATE
        # where the library itself will look for its internal headers
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    PUBLIC
        # where top-level project will look for the library's public headers
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        # where external projects will look for the library's public headers
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

set(public_headers
    include/gallite.hpp
)
# note that ${public_headers} has to be in quotes
set_target_properties(${PROJECT_NAME} PROPERTIES PUBLIC_HEADER "${public_headers}")

# Get the pkg-config
find_package(PkgConfig REQUIRED)

include(CTest)
enable_testing()

set(CPACK_PROJECT_NAME ${PROJECT_NAME})
set(CPACK_PROJECT_VERSION ${PROJECT_VERSION})
include(CPack)

find_package(Python3 3.10 COMPONENTS Development NumPy REQUIRED)
find_package(PythonLibs 3.10 REQUIRED)


include_directories(${Python3_INCLUDE_DIRS}
                    ${Python3_NumPy_INCLUDE_DIRS})

target_link_libraries(${PROJECT_NAME} python3.10 numpy)