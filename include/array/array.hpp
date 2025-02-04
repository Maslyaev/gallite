#pragma once

#include <cstdlib>
#include <cstddef>
#include <initializer_list>
#include <vector>

#define index2d std::vector<int, int>
#define slice_1D std::tuple<int, int, int>
#define slice_2D std::tuple<std::tuple<int, int, int>, std::tuple<int, int, int>>

namespace gallite::array
{

template <typename T> 
Array<T> default_constructor(std::vector<int> shape, T value);

template <typename T, typename V> 
Array<T> full_like(const Array<T>& like, V value);

template <typename T> 
Array<T> zeros(std::vector<int> shape);

template <typename T> 
Array<T> zeros_like(const Array<T>& like);

template <typename T> 
Array<T> ones(std::vector<int> shape);

template <typename T> 
Array<T> ones_like(const Array<T>& like);

template <typename T> 
Array<T> linspace(T begin, T end, int number);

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
    std::size_t dsize;
    int _size;

    public:
    int ndim;
    std::vector<int> shape;
    std::vector<T> vals;

    using iterator = T*;
    iterator begin() {return vals.data();}
    iterator end() {return vals.data() + vals.size();}

    using const_iterator = T const*;
    const_iterator begin() const {return vals.data();}
    const_iterator end() const {return vals.data() + vals.size();}

    Array(){};

    Array(const Array<T>& other);

    Array(int shape);

    Array(std::vector<int> shape);

    int size();

    int get_flat_idx(std::tuple<int> idx)    

    int get_flat_idx(index2d idx)

    void full(T fill_value);

    void from_initializer(std::initializer_list<T> input);

    void from_vector(std::vector<T> input);

    std::vector<T> to_vector();

    Array<std::complex<T>> to_complex();    

    void swap(int first, int second, int axis = 0);    

    T sum();

    Array<T> apply(std::function<T(T)> func);

    double vvprod(Array<T>& arg);

    Array<T> operator-();

    Array<T> operator*(Array<T>& arg);

    Array<T> operator*(T& arg);

    Array<T> power(int exp);

    Array<T> operator+(Array<T>& arg);

    Array<T>& operator+=(Array<T>& arg); 

    Array<T> operator+(T& arg);

    Array<T>& operator+=(T& arg);

    T& at(int index);

    T at(int index) const;    

    T& at(index2d index);

    T at(index2d index) const;

    Array<T> get_slice(slice_1D indexes);

    void set_slice(slice_1D indexes, Array<T>& values);

    void append(Array<T> arg);

    void push_back(T elem);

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