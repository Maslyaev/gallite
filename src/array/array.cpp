#include <cstdlib>
#include <cstddef>
#include <stdexcept>

#include <complex>
#include <initializer_list>
#include <vector>
#include <tuple>
#include <functional>
#include <numeric>

#include "array/array.hpp"

#define index2d std::tuple<int, int>
#define slice_1D std::tuple<int, int, int>
#define slice_2D std::tuple<std::tuple<int, int, int>, std::tuple<int, int, int>>

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexl
#define complexl std::complex<long>
#endif

#ifndef complexll
#define complexll std::complex<long long>
#endif

namespace gallite::array
{

constexpr complexd I1(0., 1.);

// Play with references vs. objects

template <typename T> // Play with pointers vs object in template & corresponding
Array<T>::Array(){}


template <typename T>
Array<T>::Array(const Array<T>& other)
: _size(_size), ndim(ndim), shape(shape), vals(vals) {} // dsize(dsize), 


template <typename T>
Array<T>::Array(int sh) 
: _size(sh)
{
    ndim = 1;
    shape = {sh,}; // todo: workaround
    if (sh != 0)
        vals = std::vector<T>(_size); // .reserve(_size);
}


template <typename T>
Array<T>::Array(std::vector<int> sh) 
: shape(sh)
{
    ndim = sh.size();
    _size = std::reduce(sh.begin(), sh.end(), 1, std::multiplies<int>());
    if (_size != 0)
        vals = std::vector<T>(_size);
}


template <typename T>
int Array<T>::size() const
{
    return _size;
}


template <typename T>
int Array<T>::get_flat_idx(std::tuple<int> idx)
{
    int flat_idx = std::get<0>(idx);
    if (flat_idx >= this->size())
        throw std::runtime_error("Accessing element out of allocated range.");
    return flat_idx;
}


template <typename T>
int Array<T>::get_flat_idx(index2d idx)
{
    if (std::get<0>(idx) >= this->shape[0])
        throw std::runtime_error("Accessing element out of allocated range.");        
    
    if (std::get<1>(idx) >= this->shape[1])
        throw std::runtime_error("Accessing element out of allocated range.");        
    int flat_idx = std::get<1>(idx) + std::get<0>(idx) * this->shape[0];
    // std::cout << "flat idx " << flat_idx << '\n';    
    return flat_idx;
}


template <typename T>
void Array<T>::full(T fill_value)
{
    vals = std::vector<T>(_size, fill_value);
}


template <typename T>
void Array<T>::from_vector(std::vector<T>& input)
{
    vals = input;
}


template <typename T>
std::vector<T> Array<T>::to_vector()
{
    return vals;
}


template <typename T>
Array<std::complex<T>> Array<T>::to_complex()
{
    Array<std::complex<T>> complex_arr(this->shape);
    for (int internal_idx = 0; internal_idx < this->size; internal_idx++)
        complex_arr.vals[internal_idx] = static_cast <std::complex<T>> (this->vals[internal_idx]);

    return complex_arr;
}


template <typename T>
void Array<T>::swap(int first, int second, int axis)
{
    if (shape.size() == 1)
    {
        std::iter_swap(vals.begin() + first, vals.begin() + second);
    }
    else if (shape.size() == 2)
    {
        int shift_axis = 1 - axis;
        for (int pair_idx = 0; pair_idx < shape[shift_axis]; pair_idx++)
        {
            int pair_step = shape[1] * axis + 1 * shift_axis;
            int interpair_step = shape[1] * shift_axis + 1 *  axis;
            std::iter_swap(vals.begin() + pair_idx * pair_step + first * interpair_step, 
                            vals.begin() + pair_idx * pair_step + second * interpair_step);
        }
    }
}

template <typename T>
bool Array<T>::operator==(Array<T>& other)
{
    T eps = static_cast <T> (1E-7); // Set more refined procedure based on the std::numeric_limits

    if (other.ndim != this->ndim)
        return false;
    
    for (int dim_idx = 0; dim_idx < this->shape.size(); dim_idx++)
    {
        if (this->shape.at(dim_idx) != other.shape.at(dim_idx)) 
            return false;
    }

    for (int internal_idx = 0; internal_idx < this->vals.size(); internal_idx++)
    {
        if (std::abs(this->vals.at(internal_idx) - other.vals.at(internal_idx)) > eps)
            return false;
    }
    return true;
}

template <typename T>
T Array<T>::sum() const {
    return std::reduce(vals);
}


template <typename T>
Array<T> Array<T>::apply(std::function<T(T)> func)
{
    // Apply function, passed as **func**, to all elements of the array.
    // Rewrite to transform for better map-reduce matching
    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] = func(vals[idx]);
    }

    return result;
}


template <typename T>
double Array<T>::vvprod(Array<T>& arg){
    // Scalar vector product, takes two vectors as args, and returns scalar.
    if (arg.shape.size() > 1)
    {
        throw std::invalid_argument{"Only 1D-array can be passed as arg to vector-vector mult."};
    }
    
    if (arg.shape[0] != shape[0])
    {
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in vector-vector product."};
    }

    T result { 0 };
    for (int idx = 0; idx < shape[0]; idx++)
    {
        result += vals[idx] * arg.vals[idx];
    }
    return result;
}


template <typename T>
Array<T> Array<T>::operator-()
{
    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] *= -1;
    }

    return result;
}


template <typename T>
Array<T> Array<T>::operator*(Array<T>& arg)
{
    if (arg.shape.size() > 1)
    {
        throw std::invalid_argument{"Only 1D-array can be passed as arg to vector-vector mult."};
    }
    
    if (arg.shape[0] != shape[0])
    {
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in elemwise multiplication operator."};
    }

    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] *= arg.vals[idx];
    }

    return result;     
}


template <typename T>
Array<T> Array<T>::operator*(T arg)
{
    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] *= arg;
    }
    return result;
}


template <typename T>
Array<T> Array<T>::power(int exp)
{
    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] *= std::pow(result.vals[idx], exp);
    }
    return result;
}


template <typename T>
Array<T> Array<T>::operator+(Array<T>& arg){
    if (arg.shape.size() > 1)
    {
        throw std::invalid_argument{"Only 1D-array can be passed as arg to vector-vector mult."};
    }
    
    if (arg.shape[0] != shape[0])
    {
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in summation operator."};
    }

    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] += arg.vals[idx];
    }

    return result;   
}


template <typename T>
Array<T>& Array<T>::operator+=(Array<T>& arg){
    if (arg.shape.size() > 1)
    {
        throw std::invalid_argument{"Only 1D-array can be passed as arg to vector-vector mult."};
    }
    
    if (arg.shape[0] != shape[0])
    {
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in summation operator."};
    }

    for (int idx = 0; idx < shape[0]; idx++)
    {
        this->vals[idx] += arg.vals[idx];
    }

    return *this;   
}


template <typename T>
Array<T> Array<T>::operator+(T arg){
    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] += arg;
    }
    return result;
}


template <typename T>
Array<T>& Array<T>::operator+=(T arg){
    for (int idx = 0; idx < shape[0]; idx++)
    {
        this->vals[idx] += arg;
    }
    return *this;   
}

template <typename T>
Array<T> Array<T>::operator-(T arg){
    Array<T> result{shape};
    result.from_vector(vals);

    for (int idx = 0; idx < shape[0]; idx++)
    {
        result.vals[idx] -= arg;
    }
    return result;
}


template <typename T>
Array<T>& Array<T>::operator-=(T arg){
    for (int idx = 0; idx < shape[0]; idx++)
    {
        this->vals[idx]-= arg;
    }
    return *this;   
}

template <typename T>
T& Array<T>::at(int index)
{
    return vals.at(index);
}


template <typename T>
T Array<T>::at(int index) const 
{
    return vals.at(index);
}


template <typename T>
T& Array<T>::at(index2d index)
{
    return vals.at(this->get_flat_idx(index));
}


template <typename T>
T Array<T>::at(index2d index) const 
{
    return vals.at(this->get_flat_idx(index));
}    


template <typename T>
Array<T> Array<T>::get_slice(slice_1D indexes)
{
    int slice_size = static_cast <int> (std::ceil(static_cast <double> (std::get<1>(indexes) - std::get<0>(indexes)) / 
                                                    static_cast <double> (std::get<2>(indexes))));
    Array<T> res(slice_size);

    std::vector<T> res_vals;
    res_vals.reserve(slice_size);
    for (int idx = 0; idx < slice_size; idx++)
    {
        res_vals.push_back(vals.at(std::get<0>(indexes) + idx * std::get<2>(indexes)));
    }
    res_vals.shrink_to_fit();
    res.from_vector(res_vals);
    return res;
}


template <typename T>
void Array<T>::set_slice(slice_1D indexes, Array<T>& values)
{
    auto array_iter = this->begin() + std::get<0>(indexes);
    for (auto const& elem : values)
    {
        if (array_iter > this->begin() + std::get<1>(indexes))
            throw std::range_error("Setting an element from slice resulted in error");

        *array_iter = elem;
        if (array_iter + std::get<2>(indexes) < this->end())
            std::advance(array_iter, std::get<2>(indexes));
    }
}


template <typename T>
void Array<T>::append(Array<T> arg){
    shape[0] += arg.shape.at(0);
    _size += arg._size;
    vals.insert(vals.end(), arg.begin(), arg.end());
}


template <typename T>
void Array<T>::push_back(T elem){
    if (shape.size() == 0)
    {

    }
    if (shape.size() > 1)
        throw std::range_error{"Trying to push_back to an array of dim > 1"};

    _size += 1;    
    shape[0] += 1;
                
    vals.push_back(elem);
}


template <typename T>
Array<T> Array<T>::mmprod(Array<T> arg){
    // To improve the performance over the naive approach e.g. Winogradow
    if (arg.shape.size() != 2)
    {
        throw std::invalid_argument{"Only 2D-array can be passed as arg to matrix-matrix mult."};
    }
    
    if (arg.shape[0] != shape[1])
    {
        throw std::invalid_argument{"Mismatching shapes of matrixes in multiplication."};
    }
    
    // Validate optimal way to take array elements
    std::vector<int> res_shape = {shape[0], arg.shape[1]};
    Array<T> result{res_shape};
    result.from_zeros();

    for(int i = 0; i < shape[0]; i++){
        for(int j = 0; j < arg.shape[1]; j++){
            T sum {static_cast <T> (0)};
            for(int k = 0; i < shape[1]; k++){
                sum += this.vals[i][k] * arg.vals[k][j];
            }
            result.vals[i][j] = sum;
        }
    }
    return result;
}


template <typename T>
std::vector<std::reference_wrapper<T>> getReferenceWrappers(Array<T>& origin, int start_idx, int end_idx)
{
    if (origin.begin() + end_idx > origin.end())
        throw std::out_of_range("Trying to get ref of elements beyond the origin end pointer.");
    return std::vector<std::reference_wrapper<T>>(origin.begin() + start_idx, origin.begin() + end_idx);
}

template <typename T> 
Array<T> default_constructor(std::vector<int> shape, T value){
    Array<T> arr(shape);
    arr.full(value);
    return arr;
}

template <typename T, typename V> 
Array<T> full_like(const Array<T>& like, V value){
    return default_constructor(like.shape, static_cast <T> (value));
}

template <typename T> 
Array<T> zeros(int shape){
    return default_constructor(std::vector<int>(1, shape), static_cast <T> (0.));
}

template <typename T> 
Array<T> zeros(std::vector<int> shape){
    return default_constructor(shape, static_cast <T> (0.));
}

template <typename T> 
Array<T> zeros_like(const Array<T>& like){
    return default_constructor(like.shape, static_cast <T> (0.));
}

template <typename T> 
Array<T> ones(std::vector<int> shape){
    return default_constructor(shape, static_cast <T> (1.));
}

template <typename T> 
Array<T> ones(int shape){
    return default_constructor(std::vector<int>(1, shape), static_cast <T> (1.));
}

template <typename T> 
Array<T> ones_like(const Array<T>& like){
    return default_constructor(like.shape, static_cast <T> (1.));
}

template <typename T> 
Array<T> linspace(T begin, T end, int number)
{
    Array<T> res(number);
    T incr = (end - begin) / number;
    T curval = begin;
    for (int elem_idx = 0; elem_idx < number; elem_idx++)
    {
        res.at(elem_idx) = curval;
        curval += incr;
    }
    return res;
}

template <typename T> 
Array<T> operator+(T a, Array<T>& b)
{
    return b + a;
}

template <typename T> 
Array<T> operator*(T a, Array<T>& b)
{
    return b * a;
}

template <typename T> 
Array<T> operator-(Array<T>& a, Array<T>& b)
{
    return a + (-b);
}

template <typename T> 
Array<T> operator-(T a, Array<T>& b)
{
    return (-b) + a;
}

template <typename T> 
Array<T> operator/(Array<T>& a, Array<T>& b)
{
    return b + (-a);
}

template <typename T> 
Array<T> operator/(T a, Array<T>& b)
{
    Array<T> frac = full_like<T>(b, a);
    frac = frac / b;
    return frac;
}

// Explicit declaration for classes

// Array object and its member functions

template class Array<double>;

template class Array<long>;

template class Array<long long>;

template class Array<complexd>;

template class Array<complexl>;

template class Array<complexll>;

// Utility functions and implementations of binary operators, where array is on second position

// getReferenceWrappers

template std::vector<std::reference_wrapper<double>> 
    getReferenceWrappers<double>(Array<double>& origin, int start_idx, int end_idx);

template std::vector<std::reference_wrapper<long>> 
    getReferenceWrappers<long>(Array<long>& origin, int start_idx, int end_idx);    

template std::vector<std::reference_wrapper<long long>> 
    getReferenceWrappers<long long>(Array<long long>& origin, int start_idx, int end_idx);

template std::vector<std::reference_wrapper<complexd>> 
    getReferenceWrappers<complexd>(Array<complexd>& origin, int start_idx, int end_idx);

template std::vector<std::reference_wrapper<complexl>> 
    getReferenceWrappers<complexl>(Array<complexl>& origin, int start_idx, int end_idx);

template std::vector<std::reference_wrapper<complexll>> 
    getReferenceWrappers<complexll>(Array<complexll>& origin, int start_idx, int end_idx);

// default_constructor

template Array<double> 
    default_constructor<double>(std::vector<int> shape, double value);

template Array<long> 
    default_constructor<long>(std::vector<int> shape, long value);

template Array<long long> 
    default_constructor<long long>(std::vector<int> shape, long long value);

template Array<complexd> 
    default_constructor<complexd>(std::vector<int> shape, complexd value);

template Array<complexl> 
    default_constructor<complexl>(std::vector<int> shape, complexl value);

template Array<complexll> 
    default_constructor<complexll>(std::vector<int> shape, complexll value);

// full_like

template Array<double>
    full_like<double, double>(const Array<double>& like, double value);

template Array<long> 
    full_like<long, long>(const Array<long>& like, long value);

template Array<long long> 
    full_like<long long, long long>(const Array<long long>& like, long long value);

template Array<complexd> 
    full_like<complexd, double>(const Array<complexd>& like, double value);

template Array<complexd> 
    full_like<complexd, complexd>(const Array<complexd>& like, complexd value);

template Array<complexl> 
    full_like<complexl, long>(const Array<complexl>& like, long value);

template Array<complexl> 
    full_like<complexl, complexl>(const Array<complexl>& like, complexl value);

template Array<complexll> 
    full_like<complexll, long long>(const Array<complexll>& like, long long value);

template Array<complexll> 
    full_like<complexll, complexll>(const Array<complexll>& like, complexll value);

// zeros from int

template Array<double> zeros<double>(int shape);

template Array<long> zeros<long>(int shape);

template Array<long long> zeros<long long>(int shape);

template Array<complexd> zeros<complexd>(int shape);

template Array<complexl> zeros<complexl>(int shape);

template Array<complexll> zeros<complexll>(int shape);

// zeros from vector

template Array<double> zeros<double>(std::vector<int> shape);

template Array<long> zeros<long>(std::vector<int> shape);

template Array<long long> zeros<long long>(std::vector<int> shape);

template Array<complexd> zeros<complexd>(std::vector<int> shape);

template Array<complexl> zeros<complexl>(std::vector<int> shape);

template Array<complexll> zeros<complexll>(std::vector<int> shape);

// zeros_like

template Array<double> zeros_like<double>(const Array<double>& like);

template Array<long> zeros_like<long>(const Array<long>& like);

template Array<long long> zeros_like<long long>(const Array<long long>& like);

template Array<complexd> zeros_like<complexd>(const Array<complexd>& like);

template Array<complexl> zeros_like<complexl>(const Array<complexl>& like);

template Array<complexll> zeros_like<complexll>(const Array<complexll>& like);

// ones from int

template Array<double> ones<double>(int shape);

template Array<long> ones<long>(int shape);

template Array<long long> ones<long long>(int shape);

template Array<complexd> ones<complexd>(int shape);

template Array<complexl> ones<complexl>(int shape);

template Array<complexll> ones<complexll>(int shape);

// ones from vector

template Array<double> ones<double>(std::vector<int> shape);

template Array<long> ones<long>(std::vector<int> shape);

template Array<long long> ones<long long>(std::vector<int> shape);

template Array<complexd> ones<complexd>(std::vector<int> shape);

template Array<complexl> ones<complexl>(std::vector<int> shape);

template Array<complexll> ones<complexll>(std::vector<int> shape);

// ones_like

template Array<double> ones_like<double>(const Array<double>& like);

template Array<long> ones_like<long>(const Array<long>& like);

template Array<long long> ones_like<long long>(const Array<long long>& like);

template Array<complexd> ones_like<complexd>(const Array<complexd>& like);

template Array<complexl> ones_like<complexl>(const Array<complexl>& like);

template Array<complexll> ones_like<complexll>(const Array<complexll>& like);

// linspace

template Array<double> linspace<double>(double begin, double end, int number);

template Array<long> linspace<long>(long begin, long end, int number);

template Array<long long> linspace<long long>(long long begin, long long end, int number);

template Array<complexd> linspace<complexd>(complexd begin, complexd end, int number);

template Array<complexl> linspace<complexl>(complexl begin, complexl end, int number);

template Array<complexll> linspace<complexll>(complexll begin, complexll end, int number);

// operator+ between template parameter and an array

template Array<double> operator+<double>(double a, Array<double>& b);

template Array<long> operator+<long>(long a, Array<long>& b);

template Array<long long> operator+<long long>(long long a, Array<long long>& b);

template Array<complexd> operator+<complexd>(complexd a, Array<complexd>& b);

template Array<complexl> operator+<complexl>(complexl a, Array<complexl>& b);

template Array<complexll> operator+<complexll>(complexll a, Array<complexll>& b);

// operator* between template parameter and an array

template Array<double> operator*<double>(double a, Array<double>& b);

template Array<long> operator*<long>(long a, Array<long>& b);

template Array<long long> operator*<long long>(long long a, Array<long long>& b);

template Array<complexd> operator*<complexd>(complexd a, Array<complexd>& b);

template Array<complexl> operator*<complexl>(complexl a, Array<complexl>& b);

template Array<complexll> operator*<complexll>(complexll a, Array<complexll>& b);

// operator- between template two arrays

template Array<double> operator-<double>(Array<double>& a, Array<double>& b);

template Array<long> operator-<long>(Array<long>& a, Array<long>& b);

template Array<long long> operator-<long long>(Array<long long>& a, Array<long long>& b);

template Array<complexd> operator-<complexd>(Array<complexd>& a, Array<complexd>& b);

template Array<complexl> operator-<complexl>(Array<complexl>& a, Array<complexl>& b);

template Array<complexll> operator-<complexll>(Array<complexll>& a, Array<complexll>& b);  

// operator- between template parameter and an array

template Array<double> operator-<double>(double a, Array<double>& b);

template Array<long> operator-<long>(long a, Array<long>& b);

template Array<long long> operator-<long long>(long long a, Array<long long>& b);

template Array<complexd> operator-<complexd>(complexd a, Array<complexd>& b);

template Array<complexl> operator-<complexl>(complexl a, Array<complexl>& b);

template Array<complexll> operator-<complexll>(complexll a, Array<complexll>& b);  

// operator/ between template two arrays

template Array<double> operator/<double>(Array<double>& a, Array<double>& b);

template Array<long> operator/<long>(Array<long>& a, Array<long>& b);

template Array<long long> operator/<long long>(Array<long long>& a, Array<long long>& b);

template Array<complexd> operator/<complexd>(Array<complexd>& a, Array<complexd>& b);

template Array<complexl> operator/<complexl>(Array<complexl>& a, Array<complexl>& b);

template Array<complexll> operator/<complexll>(Array<complexll>& a, Array<complexll>& b);  

// operator/ between template parameter and an array

template Array<double> operator/<double>(double a, Array<double>& b);

template Array<long> operator/<long>(long a, Array<long>& b);

template Array<long long> operator/<long long>(long long a, Array<long long>& b);

template Array<complexd> operator/<complexd>(complexd a, Array<complexd>& b);

template Array<complexl> operator/<complexl>(complexl a, Array<complexl>& b);

template Array<complexll> operator/<complexll>(complexll a, Array<complexll>& b);  

} // namespace gallite::array