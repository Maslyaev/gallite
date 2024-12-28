#pragma once

#include <cstdlib>
#include <cstddef>
#include <initializer_list>
#include <vector>

namespace gallite::array
{

template <typename T> 
struct Array{
    int dim;
    std::vector<int> shape;
    std::size_t dsize;

    // public 
    Array(std::vector<int> shape);

    int size();

    void from_zeros();

    void from_ones();

    void full(T fill_value);

    void from_initializer(std::initializer_list<T> input);

    void from_vector(std::vector<double> input);

    T& at(int index);

    

    std::vector<T> to_vector();

    Array<T> apply(std::function<T(T)> func);

    double vvprod(Array<T>& arg);

    Array<T> operator*(Array<T>& arg);

    Array<T> operator*(T& arg);

    Array<T> operator+(Array<T>& arg);

    Array<T> operator+(T& arg);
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