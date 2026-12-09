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

#include "types.hpp"

#include "array/array.hpp"

#include "core/equation.hpp"
#include "core/onfunc.hpp"
#include "core/integrate.hpp"
#include "pythontools/pyloaders.hpp"

namespace gallite{

using namespace gallite::types;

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
                                                                       const prod::Domain1D<G>& domain);

template <typename T, typename G>
std::pair<uint, array::Array<T>> errorArrCreation(); // static 

template <typename T>
std::pair<uint, array::Array<T>> prepareArr(PyObject* pyarr, PyObject* numpy, PyObject* torch);

template <typename T, typename G>
std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> errorCondCreation(); // static 

template <typename G, typename T>
std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> prepareCond(PyObject* cond_pylist, 
                                                                        PyObject* numpy,
                                                                        PyObject* torch, 
                                                                        const prod::Domain1D<G>& domain);

template <typename T, typename G>
void termsToStandardInterval(std::vector<equation::Term<T, G>>& terms, 
                             const prod::Domain1D<G>& domain);

template <typename T, typename G>
T getFDDerivative(const array::Array<T>& funcvals, const prod::Domain1D<G>& domain, const bool on_left, const uint order);

template <typename T, typename G>
std::pair<uint, std::vector<T>> getParamsFromSolution(const array::Array<T>& values,
                                                      const uint eq_order,
                                                      luint freq_num,
                                                      const prod::Domain1D<G>& domain);

template <typename T, typename G>
std::pair<uint, std::vector<T>> parseAprioriSolution(PyObject* apriori_sol, 
                                                     const luint& freq, 
                                                     const prod::Domain1D<G>& domain,
                                                     const std::vector<equation::Equation<T, G>>& equations,
                                                     PyObject* numpy,
                                                     PyObject* torch);


#ifdef __cplusplus
extern "C" {
#endif

PyObject* galliteSolve(PyObject *pyequation, PyObject *pygrid, PyObject *pyconditions, 
                       PyObject *parameter_dict, PyObject *apriori_solution_info); // static PyListObject* equation, PyObject* grid, PyObject* conditions

// extern PyMethodDef GalliteMethods[];

// extern struct PyModuleDef gallite_pymodule;

// PyMODINIT_FUNC PyInit_gallite(void);

#ifdef __cplusplus
}
#endif

} // namespace gallite