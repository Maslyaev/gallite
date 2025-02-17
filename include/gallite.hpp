#pragma once

// #include <Python.h>
// #include "numpy/arrayobject.h"

// #include "numpy/arrayobject.h"
// namespace galite{
// }
// void test(){
// }

#include "basisfunc/fourier.hpp"
#include "core/equation.hpp"

namespace gallite::interface{

class Dummy{
    std::string mock_value;
    int times_changed;

    public:
    Dummy(std::string input_val);

    void push_back(const char val);

    void print();
};

} // namespace gallite::interface
