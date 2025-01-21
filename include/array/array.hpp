#pragma once

#include <cstdlib>
#include <cstddef>
#include <initializer_list>
#include <vector>

#define index2d std::vector<int, int>

namespace gallite::array
{

template <typename T> 
Array<T> default_constructor(std::vector<int> shape, T value);

template <typename T> 
Array<T> zeros(std::vector<int> shape);

template <typename T> 
Array<T> zeros_like(Array<T> like);

template <typename T> 
Array<T> ones(std::vector<int> shape);

template <typename T> 
Array<T> ones_like(Array<T> like);

template <typename T> 
Array<T> operator+ (T a, Array<T>& b);

template <typename T> 
Array<T> operator* (T a, Array<T>& b);

template <typename T> 
Array<T> operator- (Array<T>& a, Array<T>& b);

template <typename T> 
Array<T> operator- (T a, Array<T>& b);

template <typename T> 
Array<T> operator/ (Array<T>& a, Array<T>& b);

template <typename T> 
struct Array{
    int dim;
    std::vector<int> shape;
    std::size_t dsize;

    // public 
    Array(){}

    Array(int shape);

    Array(std::vector<int> shape);

    int size();

    void from_zeros();

    void from_ones();

    void full(T fill_value);

    void from_initializer(std::initializer_list<T> input);

    void from_vector(std::vector<double> input);

    T& at(int index);

    T& at(index2d index);

    std::vector<T> to_vector();

    Array<std::complex<T>> to_complex();

    Array<T> apply(std::function<T(T)> func);

    Array<T> operator*(Array<T>& arg);

    Array<T> operator*(T& arg);

    Array<T> operator+(Array<T>& arg);

    Array<T> operator+(T& arg);

    void append(Array& arg)

    double vvprod(Array<T>& arg);

    Array<T> mmprod(Array<T> arg);    
};

// template <typename T> 
// struct Array{
//     int dim
//     std::vector<int> shape
//     std::size_t dsize    

//     // public 
//     Array(std::initializer_list<std::initializer_list<T>>)
//     // ~Array() = 0
// };


} // namespace gallite::array