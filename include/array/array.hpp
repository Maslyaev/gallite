#pragma once

#include <Python.h>

#include <vector>
#include <complex>
#include <cmath>
#include <tuple>
#include <functional>

// #ifndef uint
// #define uint unsigned int
// #endif

typedef unsigned int uint;
typedef long int lint;
typedef long unsigned int luint;

// typedef std::tuple<luint, luint> index2d;
typedef std::tuple<lint, lint> index2d; // aka uindex2d

typedef std::tuple<lint, lint, lint> slice_1D;
typedef std::tuple<std::tuple<lint, lint, lint>, std::tuple<lint, lint, lint>> slice_2D;

// #ifndef lint
// #define lint long int
// #endif

// #ifndef luint
// #define luint long unsigned int
// #endif

// #define index2d std::tuple<lint, lint>
// #define slice_1D std::tuple<lint, lint, lint>
// #define slice_2D std::tuple<std::tuple<lint, lint, lint>, std::tuple<lint, lint, lint>>

namespace gallite::array
{

template<typename T>
inline std::complex<T> complexPow(const std::complex<T>& base, const std::complex<T>& exponent);

template<typename T>
inline std::complex<T> complexPow(const std::complex<T>& base, const uint& exponent);

template <typename T> 
class Array{
    std::size_t dsize;
    luint size_;
    bool transposed_ = false;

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

    // luint get_flat_idx(std::tuple<lint> idx) const; 

    // luint get_flat_idx(uindex2d idx) const;

    luint get_flat_idx(index2d idx) const;

    void full(T fill_value);

    // void from_initializer(std::initializer_list<T> input);

    void from_vector(std::vector<T>& input);

    std::vector<T> to_vector();

    PyObject* to_numpy(PyObject* numpy);

    Array<std::complex<T>> to_complex();

    void swap(lint first, lint second, uint axis = 0);

    Array<T> squeeze() const;

    // bool operator==(Array<T>& arg);

    T sum() const;

    Array<T> apply(const std::function<T(T)>& func);

    Array<T> operator-();

    Array<T> operator*(Array<T>& arg);

    Array<T> operator*(T arg);

    Array<T> operator/(Array<T>& arg);

    Array<T> operator/(T arg);

    Array<T> power(uint exp);

    Array<T> operator+(Array<T>& arg);

    Array<T> operator-(Array<T>& arg);

    Array<T>& operator+=(Array<T>& arg); 

    Array<T> operator+(T arg);

    Array<T>& operator+=(T arg);

    Array<T> operator-(T arg);

    Array<T>& operator-=(T arg);

    T& at(lint index);

    T at(lint index) const;    

    T& at(index2d index);

    T at(index2d index) const;

    // T& at(uindex2d index);

    // T at(uindex2d index) const;

    Array<T> get_slice(slice_1D indexes) const;

    Array<T> get_slice(slice_1D indexes_i, slice_1D indexes_j) const;

    void set_slice(slice_1D indexes, const Array<T>& values);

    void set_slice(slice_1D indexes_i, slice_1D indexes_j, const Array<T>& values);

    void append(Array<T> arg);

    void push_back(T elem);

    void numpy_output();

    T vvprod(const Array<T>& arg) const;

    Array<T> mmprod(const Array<T>& arg, bool transposed = false) const;

    T max() const;

    // Array<T> max(const uint dim) const;

    // Array<T> max(const std::vector<int> dim) const;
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
Array<T> default_constructor(std::vector<luint> shape, T value);

template <typename T, typename V> 
Array<T> full_like(const Array<V>& like, T value);

template <typename T> 
Array<T> zeros(luint shape);

template <typename T> 
Array<T> zeros(std::vector<luint> shape);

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
Array<T> diag(const Array<T>& input);

template <typename T> 
Array<T> ones_like(const Array<T>& like);

template <typename T> 
Array<T> linspace(T begin, T end, luint number, bool endpoint = false);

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
Array<T> mvprod(const Array<T>& matrix, const Array<T>& vector, bool transpose_m = false);

} // namespace gallite::array