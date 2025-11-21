#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>
#include <type_traits>
#include <iostream>

#include <complex>
#include <stdexcept>
// #include <algorithm>

typedef unsigned int uint;
typedef long int lint;
typedef long unsigned int luint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

// #ifndef complexf
// #define complexf std::complex<float>
// #endif

// #ifndef complexd
// #define complexd std::complex<double>
// #endif

// #ifndef complexdd
// #define complexdd std::complex<long double>
// #endif

namespace gallite::pythontools
{

template <typename T>
T pyComplex_AsTrueCComplex(PyObject* num)
{
    if constexpr (!std::is_same_v<T, complexf> && !std::is_same_v<T, complexd> && !std::is_same_v<T, complexdd>)
        throw std::runtime_error("Output type has to be complex.");

    Py_complex temp = PyComplex_AsCComplex(num);
    T res(temp.real, temp.imag);
    return res;
}


template <typename T>
PyObject* floatOrComplexToPythoic(const T arg)
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, long double>)
    {
        return PyFloat_FromDouble(arg);
    }
    else if constexpr (std::is_same_v<T, complexf> || std::is_same_v<T, complexd> || std::is_same_v<T, complexdd>)
    {
        Py_complex complval;
        complval.real = arg.real();
        complval.imag = arg.imag();
        return PyComplex_FromCComplex(complval);
    }
    else if constexpr (std::is_same_v<T, int> || std::is_same_v<T, long>)
    {
        return PyLong_FromLong(arg);
    }
    else
    {
        std::cout << "Error! Can not parse array into pythonic form. Expected real or complex number.\n";
    }
    return nullptr;
}

// Explicit instantations

// PyComplex_AsTrueCComplex

template complexf pyComplex_AsTrueCComplex(PyObject* num);

template complexd pyComplex_AsTrueCComplex(PyObject* num);

template complexdd pyComplex_AsTrueCComplex(PyObject* num);


// floatOrComplexToPythoic

template PyObject* floatOrComplexToPythoic<int>(int arg);

template PyObject* floatOrComplexToPythoic<uint>(uint arg);

template PyObject* floatOrComplexToPythoic<lint>(lint arg);

template PyObject* floatOrComplexToPythoic<luint>(luint arg);

template PyObject* floatOrComplexToPythoic<float>(float arg);

template PyObject* floatOrComplexToPythoic<complexf>(complexf arg);

template PyObject* floatOrComplexToPythoic<double>(double arg);

template PyObject* floatOrComplexToPythoic<complexd>(complexd arg);

template PyObject* floatOrComplexToPythoic<long double>(long double arg);

template PyObject* floatOrComplexToPythoic<complexdd>(complexdd arg);

} // namespace gallite::pythontools