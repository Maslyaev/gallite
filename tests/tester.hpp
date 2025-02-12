#pragma once

#include <stdexcept>

#define TEST_ASSERT(...)\
{\
    bool passed = __VA_ARGS__;\
    if (!passed)\
    {\
        throw std::runtime_error("Assertiion in test failed");\
    }\
}