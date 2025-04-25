#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <array/array.hpp>


namespace gallite::pythontools
{

template <typename T, typename G>
class SolutionObj
{

    public:

    SolutionObj();

    PyObject* getSolution();

};

template <typename T, typename G>
class PyEquations
{

    const PyObject *py_soeq;

    PyEquations(PyObject* equation, PyObject* grid, PyObject* conditions_list);

};


} // namespace gallite::pythontools