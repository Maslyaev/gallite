# This test CMake file is heavily inspired by https://github.com/nntile/nntile/blob/main/tests/CMakeLists.txt
# and similar files from the repository.

set(TESTS
    "array"
    "linalg"
    "optimize"
    )

if(BUILD_COVERAGE)
    setup_target_for_coverage_lcov(NAME coverage_array
        EXECUTABLE ctest -R tests_array_
        LCOV_ARGS --no-external
        GENHTML_ARGS --prefix ${PROJECT_SOURCE_DIR})
endif()

foreach(test IN LISTS TESTS)
    set(labels)
    add_test_set(TARGET_NAME tests_array_${test}
        EXEC_NAME test_${test}
        SOURCES ${test}.cpp
        LINK_LIBRARIES gallite        
        COV_ENABLE ${BUILD_COVERAGE}
        COV_NAME coverage_array_${test}
        COV_GLOBAL coverage_array coverage
        LABELS ${labels}
        )
endforeach()