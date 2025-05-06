#pragma once

#include <Python.h>
#include <complex>
#include <vector>
#include <functional>
#include <iostream>

#include "array/array.hpp"

#include "core/equation.hpp"
#include "core/onfunc.hpp"
#include "core/integrate.hpp"
#include "pythontools/pyloaders.hpp"

namespace gallite{

#ifdef __cplusplus
extern "C" {
#endif

#define PyGallite_Solve_NUM 0
#define PyGallite_Solve_RETURN PyObject // Is it even possible?
#define PyGallite_Solve_PROTO () // Make prototype of callable function to solve ODE

#ifdef GALLITE_MODULE

static PyGallite_Solve_RETURN PyGallite_Solve PyGallite_Solve_PROTO;

#else

static void **PyGallite_API;

// IMPLEMENT CAPSULE IMPORT?

static int import_pyGallite(void);

#endif

#ifdef __cplusplus
}
#endif

// template <typename T, typename G>
// class SolObject
// {
//     SolObject();
// }

// template <typename T, typename G>
// static PyTypeObject solutionType;

void parseTermDictElem(PyObject* pylist, std::pair<int, std::vector<std::vector<int>>>& term_info) // maybe, switch to unsigned int?

template <typename T, typename G>
std::pair<int, std::vector<equation::Factor<T, G>>> formFactors(std::vector<std::vector<int>> vars, // Switch elsewhere to int?
                                                                std::vector<std::vector<int>> term_deriv_axes,
                                                                std::vector<int> powers,
                                                                std::vector<onfunc::GenericFuncOnFunc<T, G>> funcs_on_funcs);

std::pair<int, int> getANNCounts(PyObject* ann);

template <typename T, typename G>
std::pair<int, equation::Term<T, G>> termFromPythonic(PyObject* term_pydict,
                                                      PyObject* numpy,
                                                      PyObject* torch);

template <typename T, typename G>
static constexpr std::pair<int, std::vector<equation::Equation<T, G>>> errorEquationsCreation();

template <typename T, typename G>
std::pair<int, std::vector<equation::Equation<T, G>>> prepareEquations(PyObject* system_pylist,
                                                                       PyObject* numpy,
                                                                       PyObject* torch);

template <typename T, typename G>
static constexpr std::pair<int, array::Array<T>> errorGridCreation();

template <typename T>
std::pair<int, array::Array<T>> prepareGrid(PyObject* pygrid, PyObject* numpy, PyObject* torch);

template <typename T, typename G>
static constexpr std::pair<int, std::vector<operators::BoundaryCond<G, T>>> errorCondCreation();

template <typename T, typename G>
std::pair<int, std::vector<operators::BoundaryCond<G, T>>> prepareCond(PyObject* cond_pylist, 
                                                                       PyObject* numpy,
                                                                       PyObject* torch);

static PyObject* solve(PyObject *self, PyObject *args); // PyListObject* equation, PyObject* grid, PyObject* conditions

} // namespace gallite