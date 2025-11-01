#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>

#include <array/array.hpp>

typedef unsigned int uint;
typedef long unsigned int luint;

namespace gallite::pyonfuncs
{

template <typename T>
class TorchNNFunc
{
    // Implement cache to store outputs?
    PyObject* torch_nn;
    PyObject* torch_module;

    const uint input_count;
    const uint output_count;

    public:

    TorchNNFunc();

    TorchNNFunc(PyObject* torch_nn, PyObject* torch_module, uint input_count = 1, uint output_count = 1);

    ~TorchNNFunc();

    bool validatePyObj(PyObject* input_nn);

    void call_single_sample(PyObject* target, PyObject* ann_inputs, const std::vector<T> arg,
                            bool arg_enable_grad = false) const;

    void call_vector_sample(PyObject* target, PyObject* ann_inputs, const std::vector<array::Array<T>> arg,
                            bool arg_enable_grad = false) const;

    T operator()(const std::vector<T> arg, uint output_idx = 0) const;

    array::Array<T> operator()(const std::vector<array::Array<T>> arg, uint output_idx = 0) const;

    T grad(const std::vector<T> arg, uint input_der_idx, uint output_idx = 0) const;

    array::Array<T> grad(const std::vector<array::Array<T>> arg, uint input_der_idx, uint output_idx = 0) const;

};

} // namespace gallite::pyonfuncs