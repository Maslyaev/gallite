# This test CMake file is heavily inspired by https://github.com/nntile/nntile/blob/main/tests/CMakeLists.txt
# and similar files from the repository.

set(TESTS
    "ode_systems"
    "ode_single_eqs"
    "operator"
    "equation"
    )

if(BUILD_COVERAGE)
    setup_target_for_coverage_lcov(
        NAME coverage_core
        EXECUTABLE ctest -R tests_core_
        LCOV_ARGS --no-external
        GENHTML_ARGS --prefix ${PROJECT_SOURCE_DIR})
endif()

foreach(test IN LISTS TESTS)
    set(labels)
    add_test_set(
        TARGET_NAME tests_core_${test}
        EXEC_NAME test_${test}
        LINK_LIBRARIES gallite        
        SOURCES ${test}.cpp
        COV_ENABLE ${BUILD_COVERAGE}
        COV_NAME coverage_core_${test}
        COV_GLOBAL coverage_core coverage
        LABELS ${labels}
        )
endforeach()