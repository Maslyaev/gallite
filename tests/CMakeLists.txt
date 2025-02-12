# This test CMake file is heavily inspired by https://github.com/nntile/nntile/blob/main/tests/CMakeLists.txt

function(add_test_set)
    # List of non-value arguments
    set(options)
    # List of single-value arguments
    set(one_value_args TARGET_NAME EXEC_NAME MPI_NUMPROC COV_ENABLE COV_NAME)
    # List of multi-value arguments
    set(multi_value_args SOURCES LINK_LIBRARIES ARGS COV_GLOBAL LABELS)
    # Parse arguments
    cmake_parse_arguments(_args "${options}" "${one_value_args}"
        "${multi_value_args}" ${ARGN})
    # Check if the function arguments were properly defined
    if(DEFINED _args_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR "add_test_set() had the following unpared \
        arguments: ${_args_UNPARSED_ARGUMENTS}")
    endif()
    # Register executable with its unique target name
    add_executable(${_args_TARGET_NAME} ${_args_SOURCES})
    # Set name of executable file
    if(_args_EXEC_NAME)
        set_target_properties(${_args_TARGET_NAME} PROPERTIES OUTPUT_NAME
            ${_args_EXEC_NAME})
    endif()
    # Add private header files to make them visible inside tests
    # target_include_directories(${_args_TARGET_NAME} PRIVATE OUTPUT_NAME 
    #                            $<TARGET_PROPERTY:gallite,INCLUDE_DIRECTORIES>)
    # Link to provided libraries
    target_link_libraries(${_args_TARGET_NAME} PRIVATE
        "${_args_LINK_LIBRARIES}")
    # Try to set environment for a test on Apple MacOS
    if(APPLE AND DEFINED ADD_RPATH)
        set_target_properties(${_args_TARGET_NAME} PROPERTIES BUILD_RPATH
            "${ADD_RPATH}")
    endif()
    # Check if coverage needed
    if(_args_COV_ENABLE)
        # Extend dependencies list for global coverage
        foreach(global_arg IN LISTS ${_args_COV_GLOBAL})
            add_dependencies(${global_arg} ${_args_TARGET_NAME})
        endforeach()
        # Add target for local coverage
        setup_target_for_coverage_lcov(NAME ${_args_COV_NAME}
            EXECUTABLE ctest -R ${_args_TARGET_NAME}
            DEPENDENCIES ${_args_TARGET_NAME}
            LCOV_ARGS --no-external
            GENHTML_ARGS --prefix ${PROJECT_SOURCE_DIR})
    endif()
    # Add test suite to the CTest
    list(LENGTH _args_ARGS ntests)
    if(DEFINED _args_MPI_NUMPROC)
        set(exec_cmd ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
            ${_args_MPI_NUMPROC} $<TARGET_FILE:${_args_TARGET_NAME}>)
    else()
        set(exec_cmd $<TARGET_FILE:${_args_TARGET_NAME}>)
    endif()
    if(ntests EQUAL 0)
        # Test without arguments
        message(STATUS "Adding 1 test ${_args_TARGET_NAME}")
        add_test(NAME ${_args_TARGET_NAME} COMMAND ${exec_cmd})
        # Add labels to test if they are actually provided
        if(DEFINED _args_LABELS)
            set_tests_properties(${_args_TARGET_NAME} PROPERTIES LABELS
                "${_args_LABELS}")
        endif()
    elseif(ntests EQUAL 1)
        # Test with a single set of arguments
        message(STATUS "Adding 1 test ${_args_TARGET_NAME}")
        # Convert string of arguments to a list
        string(REPLACE " " ";" _args_ARGS "${_args_ARGS}")
        # Test with properly parsed arguments
        add_test(NAME ${_args_TARGET_NAME} COMMAND ${exec_cmd}
            ${_args_ARGS})
        # Add labels to test if they are actually provided
        if(DEFINED _args_LABELS)
            set_tests_properties(${_args_TARGET_NAME} PROPERTIES LABELS
                "${_args_LABELS}")
        endif()
    else()
        # Multiple sets of arguments
        message(STATUS "Adding ${ntests} tests ${_args_TARGET_NAME}")
        foreach(i RANGE 1 ${ntests})
            # Read current set of arguments as a string
            list(POP_FRONT _args_ARGS current_ARGS)
            # Convert string of arguments to a list
            string(REPLACE " " ";" current_ARGS "${current_ARGS}")
            # Test with properly parsed arguments
            add_test(NAME ${_args_TARGET_NAME}_${i} COMMAND ${exec_cmd}
                ${current_ARGS})
            # Add labels to test if they are actually provided
            if(DEFINED _args_LABELS)
                set_tests_properties(${_args_TARGET_NAME}_${i} PROPERTIES
                    LABELS "${_args_LABELS}")
            endif()
        endforeach()
    endif()
endfunction()

# add_test_set(TARGET_NAME tests_constants
#     EXEC_NAME test_constants
#     # SOURCES constants.cc
#     LINK_LIBRARIES gallite
#     COV_ENABLE ${BUILD_COVERAGE}
#     COV_NAME coverage_constants
#     COV_GLOBAL coverage
#     )

add_subdirectory("array")
add_subdirectory("basisfunc")
add_subdirectory("core")