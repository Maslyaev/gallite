#pragma once

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>

#include <array/array.hpp>


namespace gallite::pyonfuncs
{

template <typename T>
class TorchNNFunc
{

    const unsigned int input_count;
    const unsigned int output_count;

    // Implement cache to store outputs?
    PyObject* torch_module;
    PyObject* torch_nn;

    public:

    TorchNNFunc();

    TorchNNFunc(PyObject* torch_nn, PyObject* torch_module, int input_count = 1, int output_count = 1);

    ~TorchNNFunc();

    bool validatePyObj(PyObject* input_nn);

    void call_single_sample(PyObject* target, PyObject* ann_inputs, const std::vector<T> arg,
                            bool arg_enable_grad = false) const;

    void call_vector_sample(PyObject* target, PyObject* ann_inputs, const std::vector<array::Array<T>> arg,
                            bool arg_enable_grad = false) const;

    T operator()(const std::vector<T> arg, unsigned int output_idx = 0) const;

    array::Array<T> operator()(const std::vector<array::Array<T>> arg, unsigned int output_idx = 0) const;

    T grad(const std::vector<T> arg, int input_der_idx, unsigned int output_idx = 0) const;

    array::Array<T> grad(const std::vector<array::Array<T>> arg, int input_der_idx, unsigned int output_idx = 0) const;

};

// Explicit instantation



} // namespace gallite::pyonfuncs