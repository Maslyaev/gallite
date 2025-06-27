#pragma once

#include <Python.h>

#include <vector>
#include <complex>
#include <tuple>
#include <functional>

namespace gallite::array
{

#define index2d std::tuple<int, int>
#define slice_1D std::tuple<int, int, int>
#define slice_2D std::tuple<std::tuple<int, int, int>, std::tuple<int, int, int>>


template <typename T> 
class Array{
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

    Array();

    Array(const Array<T>& other);

    Array(int shape);

    Array(std::vector<int> shape);

    Array<T> operator=(const Array<T>& other);

    int size() const;

    int get_flat_idx(std::tuple<int> idx) const; 

    int get_flat_idx(index2d idx) const;

    void full(T fill_value);

    // void from_initializer(std::initializer_list<T> input);

    void from_vector(std::vector<T>& input);

    std::vector<T> to_vector();

    PyObject* to_numpy(PyObject* numpy);

    Array<std::complex<T>> to_complex();

    void swap(int first, int second, int axis = 0);

    Array<T> squeeze() const;

    // bool operator==(Array<T>& arg);

    T sum() const;

    Array<T> apply(const std::function<T(T)>& func);

    Array<T> operator-();

    Array<T> operator*(Array<T>& arg);

    Array<T> operator*(T arg);

    Array<T> operator/(Array<T>& arg);

    Array<T> operator/(T arg);

    Array<T> power(int exp);

    Array<T> operator+(Array<T>& arg);

    Array<T> operator-(Array<T>& arg);

    Array<T>& operator+=(Array<T>& arg); 

    Array<T> operator+(T arg);

    Array<T>& operator+=(T arg);

    Array<T> operator-(T arg);

    Array<T>& operator-=(T arg);

    T& at(int index);

    T at(int index) const;    

    T& at(index2d index);

    T at(index2d index) const;

    Array<T> get_slice(slice_1D indexes);

    void set_slice(slice_1D indexes, Array<T>& values);

    void append(Array<T> arg);

    void push_back(T elem);

    T vvprod(Array<T>& arg);

    Array<T> mmprod(Array<T> arg, bool transposed = false);
};

template <typename T, typename U>
Array<T> staticCastInto(const Array<U>& arg);

template<typename T, typename U>
Array<T> matchTypes(const Array<U>& value);

template <typename T>
std::vector<std::reference_wrapper<T>> getReferenceWrappers(Array<T>& origin, int start_idx, int end_idx);

template <typename T, typename U>
Array<T> apply(const Array<U>& arg, const std::function<T(U)>& func);

template <typename T> 
Array<T> default_constructor(std::vector<int> shape, T value);

template <typename T, typename V> 
Array<T> full_like(const Array<V>& like, T value);

template <typename T> 
Array<T> zeros(int shape);

template <typename T> 
Array<T> zeros(std::vector<int> shape);

template <typename T> 
Array<T> zeros_like(const Array<T>& like);

template <typename T> 
Array<T> ones(int shape);

template <typename T> 
Array<T> ones(std::vector<int> shape);

template <typename T> 
Array<T> eye(int shape, T value = static_cast<T> (1.));

template <typename T> 
Array<T> ones_like(const Array<T>& like);

template <typename T> 
Array<T> linspace(T begin, T end, int number, bool endpoint = false);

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
Array<T> operator/(T a, Array<T>& b);

template <typename T>
bool is_close(const Array<T>& a, const Array<T>& b, T eps = static_cast<T>(1E-7)); // , T eps = static_cast <T> (1E-7)

template <typename T> 
Array<T> mvprod(Array<T>& matrix, Array<T>& vector, bool transpose_m = false);

} // namespace gallite::array