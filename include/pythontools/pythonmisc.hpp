#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>

namespace gallite::pythontools
{

template <typename T>
T pyComplex_AsTrueCComplex(PyObject* num);

template <typename T>
PyObject* floatOrComplexToPythoic(const T arg);

} // namespace gallite::pythontools