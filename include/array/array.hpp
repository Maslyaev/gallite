#pragma once

#include <Python.h>

#include <vector>
#include <complex>
#include <cmath>
#include <tuple>
#include <functional>

#include <iostream>

#include "types.hpp"


namespace gallite::array
{

using namespace gallite::types;

template<typename T>
inline std::complex<T> complexPow(const std::complex<T>& base, const std::complex<T>& exponent)
{
    using HighPrec = long double;

    HighPrec r = std::abs(static_cast <HighPrec> (base.real()) + 
                          std::complex<HighPrec>(0., 1.) * static_cast <HighPrec> (base.imag()));
    HighPrec theta = std::arg(static_cast <HighPrec> (base.real()) + 
                              std::complex<HighPrec>(0., 1.) * static_cast <HighPrec> (base.imag()));
    
    // Use identity: (r * e^(iθ))^(a+bi) = exp((a+bi) * (ln(r) + iθ))
    // = exp(a*ln(r) - b*θ + i(a*θ + b*ln(r)))
    HighPrec ln_r = std::log(r);
    HighPrec a = static_cast<HighPrec>(exponent.real());
    HighPrec b = static_cast<HighPrec>(exponent.imag());

    HighPrec real_exp = a * ln_r - b * theta;
    HighPrec imag_exp = a * theta + b * ln_r;
    
    std::complex<HighPrec> result = std::exp(std::complex<HighPrec>(real_exp, imag_exp));
    return std::complex<T>(static_cast<T>(result.real()), 
                           static_cast<T>(result.imag())); // std::exp(std::complex<T>(real_exp, imag_exp));
}

template<typename T>
inline std::complex<T> complexPow(const std::complex<T>& base, const uint& exponent)
{
    using HighPrec = long double;

    HighPrec r = std::abs(static_cast <HighPrec> (base.real()) + 
                          std::complex<HighPrec>(0., 1.) * static_cast <HighPrec> (base.imag()));
    HighPrec theta = std::arg(static_cast <HighPrec> (base.real()) + 
                              std::complex<HighPrec>(0., 1.) * static_cast <HighPrec> (base.imag()));
    
    // Use identity: (r * e^(iθ))^(a+bi) = exp((a+bi) * (ln(r) + iθ))
    // = exp(a*ln(r) - b*θ + i(a*θ + b*ln(r)))
    HighPrec ln_r = std::log(r);
    HighPrec a = static_cast<HighPrec>(exponent);

    HighPrec real_exp = a * ln_r;
    HighPrec imag_exp = a * theta;
    
    std::complex<HighPrec> result = std::exp(std::complex<HighPrec>(real_exp, imag_exp));
    return std::complex<T>(static_cast<T>(result.real()), 
                           static_cast<T>(result.imag()));    
}


template <typename T> 
class Array{
    luint size_;

    public:
    uint ndim;
    std::vector<luint> shape;
    std::vector<T> vals;

    using iterator = T*;
    iterator begin() {return vals.data();}
    iterator end() {return vals.data() + vals.size();}

    using const_iterator = T const*;
    const_iterator begin() const {return vals.data();}
    const_iterator end() const {return vals.data() + vals.size();}

    Array();

    Array(const Array<T>& other);

    Array(luint shape);

    Array(std::vector<luint> shape);

    Array<T> copy() const;

    Array<T> operator=(const Array<T>& other);

    luint size() const;

    luint get_flat_idx(std::tuple<luint> idx) const;

    luint get_flat_idx(index2d idx) const;

    void full(T fill_value);

    void from_vector(std::vector<T>& input);

    void from_vector_c(const std::vector<T> input);

    std::vector<T> to_vector();

    PyObject* to_numpy(PyObject* numpy);

    Array<std::complex<T>> to_complex();

    void swap(lint first, lint second, uint axis = 0);

    Array<T> squeeze() const;

    T sum() const;

    Array<T> apply(const std::function<T(T)>& func);

    Array<T> operator-();

    Array<T> operator*(const Array<T>& arg);

    Array<T> operator*(const T arg);

    Array<T> operator/(const Array<T>& arg);

    Array<T> operator/(const T arg);

    Array<T> power(const uint exp);

    Array<T> operator+(const Array<T>& arg);

    Array<T> operator-(const Array<T>& arg);

    Array<T>& operator+=(const Array<T>& arg); 

    Array<T> operator+(const T arg);

    Array<T>& operator+=(const T arg);

    Array<T> operator-(const T arg);

    Array<T>& operator-=(const T arg);

    T& at(const lint index);

    T at(const lint index) const;    

    T& at(const index2d index);

    T at(const index2d index) const;

    Array<T> get_slice(const slice_1D indexes) const;

    Array<T> get_slice(const slice_1D indexes_i, const slice_1D indexes_j) const;

    void set_slice(const slice_1D indexes, const Array<T>& values);

    void set_slice(const slice_1D indexes_i, const slice_1D indexes_j, const Array<T>& values);

    void append(const Array<T>& arg);

    void push_back(const T elem);

    void numpyOutput(std::ostream& stream = std::cout) const;  // std::ostream&  = std::ostream()

    T vvprod(const Array<T>& arg) const;

    Array<T> mmprod(const Array<T>& arg, bool transposed = false) const;

    T max() const;
};

template <typename T, typename U>
Array<T> staticCastInto(const Array<U>& arg);

template<typename T, typename U>
Array<T> matchTypes(const Array<U>& value);

template <typename T>
std::vector<std::reference_wrapper<T>> getReferenceWrappers(Array<T>& origin, luint start_idx, luint end_idx);

template <typename T, typename U>
Array<T> apply(const Array<U>& arg, const std::function<T(U)>& func);

template <typename T> 
Array<T> default_constructor(const std::vector<luint> shape, T value);

template <typename T, typename V> 
Array<T> full_like(const Array<V>& like, T value);

template <typename T> 
Array<T> zeros(const luint shape);

template <typename T> 
Array<T> zeros(const std::vector<luint> shape);

template <typename T> 
Array<T> zeros_like(const Array<T>& like);

template <typename T> 
Array<T> ones(luint shape);

template <typename T> 
Array<T> ones(std::vector<luint> shape);

template <typename T> 
Array<T> eye(luint shape, T value = static_cast<T> (1.));

template <typename T> 
Array<T> eye_like(const Array<T>& like, T value = static_cast<T> (1.));

template <typename T>
Array<T> diag(const Array<T>& input, bool dense = true);

template <typename T> 
Array<T> ones_like(const Array<T>& like);

template <typename T> 
Array<T> linspace(T begin, T end, luint number, bool endpoint = false);

template <typename T> 
Array<T> operator+(T a, Array<T>& b);

template <typename T> 
Array<T> operator*(T a, Array<T>& b);

// template <typename T> 
// Array<T> operator-(Array<T>& a, Array<T>& b);

template <typename T> 
Array<T> operator-(T a, Array<T>& b);

// template <typename T> 
// Array<T> operator/(Array<T>& a, Array<T>& b);

template <typename T> 
Array<T> operator/(T a, Array<T>& b);

template <typename T>
bool is_close(const Array<T>& a, const Array<T>& b, T eps = static_cast<T>(1E-7));

template <typename T> 
Array<T> mvprod(const Array<T>& matrix, const Array<T>& vector, bool transpose_m = false);

template <typename T>
real_type_t<T> norm2(const Array<T> vec, bool squared);

} // namespace gallite::array