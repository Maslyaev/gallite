#pragma once

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <array/array.hpp>


namespace gallite::pyloaders
{

template <typename T>
void arrayFromPyList(array::Array<T> res_arr, const PyObject* pylist, const PyObject* lib_dict);

template <typename T>
void arrayFromNumpy(array::Array<T> res_arr, const PyObject* nparray, const PyObject* lib_dict);

template <typename T>
void arrayFromTorch(array::Array<T> res_arr, const PyObject* torch_array, const PyObject* lib_dict);

template <typename T>
array::Array<T> arrayFromPyobj(PyObject* pyobj, char mode, PyObject* lib);

PyObject* torchInit();

PyObject* numpyInit();

PyObject* create_tensor(PyObject* arg_list, PyObject* torch);

template <typename T>
std::vector<T> tensor_to_vector(PyObject* arg_tensor, int output_count = 0);

} // namespace gallite::pythontools