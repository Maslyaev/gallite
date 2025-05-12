#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>

#include <array/array.hpp>


namespace gallite::pyloaders
{

// extern PyObject *PyZero, *PyOne; // = PyLong_FromLong(0), = PyLong_FromLong(1)

template <typename T>
void vectorFromPyList(std::pair<int, std::vector<T>>& res_vec, PyObject* pylist);

template <typename T>
void arrayFromPyList(std::pair<int, array::Array<T>>& res_arr, PyObject* pylist, PyObject* lib_dict);

template <typename T>
void arrayFromNumpy(std::pair<int, array::Array<T>>& res_arr, PyObject* nparray, PyObject* lib_dict);

template <typename T>
void arrayFromTorch(std::pair<int, array::Array<T>>& res_arr, PyObject* torch_array, PyObject* lib_dict);

template <typename T>
std::pair<int, array::Array<T>> arrayFromPyobj(PyObject* pyobj, const char mode, PyObject* lib);

PyObject* torchInit();

PyObject* numpyInit();

PyObject* create_tensor(PyObject* arg_list, PyObject* torch);

template <typename T>
std::vector<T> tensor_to_vector(PyObject* arg_tensor, const unsigned int output_count = 0);

template <typename T, typename G>
std::tuple<int, G, T, char> parseBC(PyObject* pyobj);

} // namespace gallite::pyloaders