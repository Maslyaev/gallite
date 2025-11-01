#pragma once

#ifdef _WIN32
#define EXPORT declspec(dllexport)
#else
#define EXPORT __attribute((visibility("default")))
#endif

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

// #ifdef __cplusplus
// extern "C" {
// #endif

// #define PyGallite_Solve_NUM 0
// #define PyGallite_Solve_RETURN PyObject // Is it even possible?
// #define PyGallite_Solve_PROTO () // Make prototype of callable function to solve ODE

// #ifdef GALLITE_MODULE

// static PyGallite_Solve_RETURN PyGallite_Solve PyGallite_Solve_PROTO; // static 

// #else

// static void **PyGallite_API; // static

// // IMPLEMENT CAPSULE IMPORT?

// static int import_pyGallite(void); // static 

// #endif

// #ifdef __cplusplus
// }
// #endif

// template <typename T, typename G>
// class SolObject
// {
//     SolObject();
// }

// template <typename T, typename G>
// static PyTypeObject solutionType;


void parseTermDictElem(PyObject* pylist, std::pair<uint, std::vector<std::vector<uint>>>& term_info); // maybe, switch to unsigned int?

template <typename T, typename G>
std::pair<uint, std::vector<equation::Factor<T, G>>> formFactors(std::vector<std::vector<uint>> vars, // Switch elsewhere to int?
                                                                std::vector<std::vector<uint>> term_deriv_axes,
                                                                std::vector<uint> powers,
                                                                std::vector<onfunc::AbstractFuncOnFunc<T>*> &funcs_on_funcs);

std::pair<uint, uint> getANNCounts(PyObject* ann);

template <typename T, typename G>
std::pair<uint, equation::Term<T, G>> termFromPythonic(PyObject* term_pydict,
                                                      PyObject* numpy,
                                                      PyObject* torch);

template <typename T, typename G>
std::pair<uint, std::vector<equation::Equation<T, G>>> errorEquationsCreation(); // static 

template <typename T, typename G>
std::pair<uint, std::vector<equation::Equation<T, G>>> prepareEquations(PyObject* system_pylist,
                                                                       PyObject* numpy,
                                                                       PyObject* torch,
                                                                       prod::Domain1D<G>& domain);

template <typename T, typename G>
std::pair<uint, array::Array<T>> errorGridCreation(); // static 

template <typename T>
std::pair<uint, array::Array<T>> prepareGrid(PyObject* pygrid, PyObject* numpy, PyObject* torch);

template <typename T, typename G>
std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> errorCondCreation(); // static 

template <typename G, typename T>
std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> prepareCond(PyObject* cond_pylist, 
                                                                       PyObject* numpy,
                                                                       PyObject* torch, 
                                                                       prod::Domain1D<G>& domain);

template <typename T, typename G>
void termsToStandardInterval(std::vector<equation::Term<T, G>>& terms, 
                             prod::Domain1D<G>& domain);

#ifdef __cplusplus
extern "C" {
#endif

PyObject* gallite_solve(PyObject *pyequation, PyObject*pygrid, PyObject *pyconditions, PyObject *parameter_dict); // static PyListObject* equation, PyObject* grid, PyObject* conditions

PyObject* test_add_numbers(PyObject* self, PyObject* args);

// static PyMethodDef GalliteMethods;

// static PyMethodDef GalliteMethods[] = {
//     {"solve", gallite_solve, METH_VARARGS, "Solve ODE/ODE system with spectral method."},
//     {NULL, NULL, 0, NULL}
// };


// static struct PyModuleDef gallite_pymodule = {
//     PyModuleDef_HEAD_INIT,
//     "gallite",   /* name of module */
//     NULL,        /* module documentation, may be NULL */
//     -1,          /* size of per-interpreter state of the module,
//                    or -1 if the module keeps state in global variables. */
//     GalliteMethods
// };

// PyMODINIT_FUNC
// PyInit_gallite(void)static PyMethodDef GalliteMethods[] = {
//     {"solve", gallite_solve, METH_VARARGS, "Solve ODE/ODE system with spectral method."},
//     {NULL, NULL, 0, NULL}
// };

extern PyMethodDef GalliteMethods[];

extern struct PyModuleDef gallite_pymodule;

PyMODINIT_FUNC PyInit_gallite(void);

#ifdef __cplusplus
}
#endif

} // namespace gallite