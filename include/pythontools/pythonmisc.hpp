#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>

namespace gallite::pythontools
{

template <typename T>
T pyComplex_AsTrueCComplex(PyObject* num);

template <typename T>
PyObject* floatOrComplexToPythoic(const T arg);

} // namespace gallite::pythontools