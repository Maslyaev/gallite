# This test CMake file is heavily inspired by https://github.com/nntile/nntile/blob/main/tests/CMakeLists.txt
# and similar files from the repository.

set(TESTS
    "basis"
    "fourier"
    # "lagrange"
    "prod")

if(BUILD_COVERAGE)
    setup_target_for_coverage_lcov(NAME coverage_basisfunc
        EXECUTABLE ctest -R tests_basisfunc_
        LCOV_ARGS --no-external
        GENHTML_ARGS --prefix ${PROJECT_SOURCE_DIR})
endif()

foreach(test IN LISTS TESTS)
    set(labels)
    add_test_set(TARGET_NAME tests_basisfunc_${test}
        EXEC_NAME test_${test}
        SOURCES ${test}.cpp
        LINK_LIBRARIES gallite        
        COV_ENABLE ${BUILD_COVERAGE}
        COV_NAME coverage_basisfunc_${test}
        COV_GLOBAL coverage_basisfunc coverage
        LABELS ${labels}
        )
endforeach()