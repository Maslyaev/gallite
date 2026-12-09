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

class PyRef {
    PyObject* ptr_ = nullptr;
public:
    PyRef() = default;
    explicit PyRef(PyObject* p) noexcept : ptr_(p) {}
    ~PyRef() { Py_XDECREF(ptr_); }

    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;

    PyRef(PyRef&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    PyRef& operator=(PyRef&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(ptr_);
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    PyObject* get() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    PyObject* release() noexcept {
        PyObject* tmp = ptr_;
        ptr_ = nullptr;
        return tmp;
    }
};

} // namespace gallite::pythontools