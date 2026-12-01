#include <cstdlib>
#include <cstddef>
#include <stdexcept>
#include <iostream>

#include <complex>
#include <cmath>
#include <initializer_list>
#include <vector>
#include <tuple>
#include <functional>
#include <numeric>
#include <iomanip>

#include "pythontools/pythonmisc.hpp"
#include "array/array.hpp"

typedef unsigned int uint;
typedef long int lint;
typedef long unsigned int luint;

// typedef std::tuple<luint, luint> index2d;
typedef std::tuple<lint, lint> index2d; // index2d

typedef std::tuple<lint, lint, lint> slice_1D;
typedef std::tuple<std::tuple<lint, lint, lint>, std::tuple<lint, lint, lint>> slice_2D;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;


namespace gallite::array
{

constexpr complexdd I1(0., 1.);

template <typename T>
int sgn(T arg) 
{
    return (T(0) < arg) - (arg < T(0));
}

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

// Play with references vs. objects

template <typename T> // Play with pointers vs object in template & corresponding
Array<T>::Array()
{
    luint size_ = 0;
    uint ndim = 0;
}

template <typename T>
Array<T>::Array(const Array<T>& other)
: size_(other.size_), ndim(other.ndim), shape(other.shape), vals(other.vals)
{}

template <typename T>
Array<T>::Array(luint sh) 
: size_(sh)
{
    ndim = 1;
    shape = {sh,};
    if (sh != 0)
        vals = std::vector<T>(size_);
}

template <typename T>
Array<T>::Array(std::vector<luint> sh)
: shape(sh)
{
    ndim = static_cast<uint>(sh.size());
    size_ = std::reduce(sh.begin(), sh.end(), 1, std::multiplies<luint>());
    if (size_ != 0)
        vals = std::vector<T>(size_);
}

template <typename T>
Array<T> Array<T>::copy() const
{
    return Array<T>(*this);
}

template <typename T>
Array<T> Array<T>::operator=(const Array<T>& other)
{
    this->size_ = other.size_;

    this->ndim = other.ndim;
    this->shape = other.shape;
    this->vals = other.vals;
    return *this;
}

template <typename T>
luint Array<T>::size() const
{
    return size_;
}

template <typename T>
luint Array<T>::get_flat_idx(std::tuple<luint> idx) const
{
    return std::get<0>(idx);
}

template <typename T>
luint Array<T>::get_flat_idx(index2d idx) const // TODO: rework logic!
{
    luint idx_0 = (std::get<0>(idx) >= 0) ? static_cast<luint>(std::get<0>(idx)) : this->shape.at(0) 
                  - static_cast<luint>(- std::get<0>(idx));

    luint idx_1 = (std::get<1>(idx) >= 0) ? static_cast<luint>(std::get<1>(idx)) : this->shape.at(1) 
                  - static_cast<luint>(- std::get<1>(idx));

    if (idx_0 >= this->shape[0])
    {
        std::cout << idx_0 << " of " << this->shape[0] << " in array of size " << this->size_ << '\n';
        throw std::runtime_error("Accessing element out of allocated range.");
    }
    
    if (idx_1 >= this->shape[1])
    {
        std::cout << idx_1 << " of " << this->shape[1] << " in array of size " << this->size_ << '\n';
        throw std::runtime_error("Accessing element out of allocated range.");  
    }
    
    luint flat_idx = idx_1 + idx_0 * this->shape[1];
    return flat_idx;    
}

template <typename T>
void Array<T>::full(T fill_value)
{
    vals = std::vector<T>(size_, fill_value);
}

template <typename T>
void Array<T>::from_vector(std::vector<T>& input)
{
    vals = input;
    size_ = input.size(); ndim = 1;
    shape = std::vector<luint>{size_};
}

template <typename T>
void Array<T>::from_vector_c(const std::vector<T> input)
{
    vals = input;
    size_ = input.size(); ndim = 1;
    shape = std::vector<luint>{size_};
}

template <typename T>
std::vector<T> Array<T>::to_vector()
{
    return vals;
}

template <typename T>
PyObject* Array<T>::to_numpy(PyObject* numpy)
{
    PyObject *transformed = nullptr, *nparray_constructor = nullptr;
    PyObject *npcomplex128 = nullptr, *as_type = nullptr, *arr_elem = nullptr;

    nparray_constructor = PyObject_GetAttrString(numpy, (const char *) "empty");
    as_type = PyUnicode_FromString((const char *) "astype");
    npcomplex128 = PyObject_GetAttrString(numpy, (const char *) "complex128");

    transformed = PyObject_CallFunction(nparray_constructor, (const char *) "i", this->size());
    Py_IncRef(transformed);
    PyObject_CallMethodOneArg(transformed, as_type, npcomplex128);

    arr_elem = PyObject_GetItem(transformed, PyLong_FromLong(0));

    luint psize = this->size();
    for (luint idx = 0; idx < psize; idx++)
    {
        if constexpr (std::is_same_v<T, float>       ||
                      std::is_same_v<T, double>      ||
                      std::is_same_v<T, long double> ||
                      std::is_same_v<T, int>         ||
                      std::is_same_v<T, lint>        ||
                      std::is_same_v<T, uint>        ||
                      std::is_same_v<T, luint>)
            arr_elem = pythontools::floatOrComplexToPythoic(this->at(idx));
        else
            arr_elem = pythontools::floatOrComplexToPythoic(this->at(idx).real());
        PyObject_SetItem(transformed, PyLong_FromLong(idx), arr_elem);
    }

    return transformed;
}

template <typename T>
Array<std::complex<T>> Array<T>::to_complex()
{
    Array<std::complex<T>> complex_arr(this->shape);
    for (luint internal_idx = 0; internal_idx < this->size(); internal_idx++)
        complex_arr.vals[internal_idx] = static_cast <std::complex<T>> (this->vals[internal_idx]);

    return complex_arr;
}

template <typename T>
void Array<T>::swap(lint first, lint second, uint axis)
{
    luint first_corr, second_corr;
    if (first >= 0)
        first_corr = static_cast <luint> (first);
    else
        first_corr = static_cast <luint> (this->shape.at(axis) - first);

    if (second >= 0)
        second_corr = static_cast <luint> (second);
    else
        second_corr = static_cast <luint> (this->shape.at(axis) - second);

    if (shape.size() == 1)
    {
        std::iter_swap(vals.begin() + first_corr, vals.begin() + second_corr);
    }
    else if (shape.size() == 2)
    {
        uint shift_axis = 1 - axis;
        for (luint pair_idx = 0; pair_idx < shape[shift_axis]; pair_idx++)
        {
            luint pair_step = shape[1] * axis + 1 * shift_axis;
            luint interpair_step = shape[1] * shift_axis + 1 *  axis;
            std::iter_swap(vals.begin() + pair_idx * pair_step + first_corr * interpair_step, 
                           vals.begin() + pair_idx * pair_step + second_corr * interpair_step);
        }
    }
}

template <typename T>
Array<T> Array<T>::squeeze() const
{
    Array<T> squeezed(this->size());
    std::vector<T> arg_vector = this->vals;

    squeezed.from_vector(arg_vector);

    return squeezed;
}

#pragma GCC push_options
#pragma GCC optimize ("O0")
template <typename T>
T Array<T>::sum() const 
{
    T sum(0.), corr(0.);
    for (luint idx = 0; idx < vals.size(); idx++)
    {
        T y = vals.at(idx) - corr;
        T t = sum + y;
        T z = t - sum;
        corr = z - y;
        sum = t;
    }

    return sum;
}
#pragma GCC pop_options    

template <typename T>
Array<T> Array<T>::apply(const std::function<T(T)>& func)
{
    // Apply function, passed as **func**, to all elements of the array.
    // Rewrite to transform for better map-reduce matching

    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] = func(vals[idx]);
    }

    return result;
}

template <typename T>
Array<T> Array<T>::operator-()
{
    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] *= -1;
    }

    return result;
}

template <typename T>
Array<T> Array<T>::operator*(Array<T>& arg)
{
    if (arg.ndim != this->ndim || this->shape != arg.shape)
    {
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in elemwise multiplication operator."};
    }

    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] *= arg.vals[idx];
    }

    return result;     
}

template <typename T>
Array<T> Array<T>::operator*(T arg)
{
    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] *= arg;
    }
    return result;
}


template <typename T>
Array<T> Array<T>::operator/(Array<T>& arg)
{
    if (this->shape != arg.shape)
    {
        std::cout << arg.shape[0] << " vs " << shape[0] << '\n';        
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in summation operator."};
    }

    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] /= arg.vals[idx];
    }

    return result;
}

template <typename T>
Array<T> Array<T>::operator/(T arg)
{
    // Array<T> result{shape};
    // result.from_vector(vals);
    Array<T> result = this->copy();


    for (luint idx = 0; idx < size_; idx++) // shape[0]
    {
        result.vals[idx] /= arg;
    }
    return result;
}

template <typename T>
Array<T> Array<T>::power(uint exp)
{
    // Currently only non-negative integer powers are considered. For other funcs use "apply" functions.
    // Array<T> result{shape};
    // result.from_vector(vals);

    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        // if constexpr(std::is_same_v<T, float>)
        //     result.vals[idx] = std::pow(result.vals[idx], float(exp));
        // else if (constexpr(std::is_same_v<T, double>))
        //     result.vals[idx] = std::pow(result.vals[idx], exp);
        // else if (constexpr(std::is_same_v<T, long double>))
        //     result.vals[idx] = std::powl(result.vals[idx], exp);
        if constexpr (std::is_same_v<T, complexf> || std::is_same_v<T, complexd> || std::is_same_v<T, complexdd>)
        {
            result.vals[idx] = complexPow(result.vals[idx], exp);
        }
        else
        {
            result.vals[idx] = std::pow(result.vals[idx], T(exp));
        }
    }

    return result;
}


template <typename T>
Array<T> Array<T>::operator+(Array<T>& arg){
    if (this->shape != arg.shape)
    {
        std::cout << arg.shape[0] << " vs " << shape[0] << '\n';        
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in summation operator."};
    }

    // Array<T> result{shape};
    // result.from_vector(vals);

    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] += arg.vals[idx];
    }

    return result;   
}


template <typename T>
Array<T> Array<T>::operator-(Array<T>& arg)
{
    if (this->shape != arg.shape)
    {
        std::cout << arg.shape[0] << " vs " << shape[0] << '\n';
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in summation operator."};
    }

    // Array<T> result = zeros<T>(this->shape)
    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] = vals[idx] - arg.vals[idx];
    }

    return result;
}


template <typename T>
Array<T>& Array<T>::operator+=(Array<T>& arg)
{
    if (this->shape != arg.shape)
    {
        std::cout << arg.shape[0] << " vs " << shape[0] << '\n';        
        throw std::invalid_argument{"Mismatching shapes of arrays are unsupported in summation operator."};
    }

    for (luint idx = 0; idx < size_; idx++)
    {
        this->vals[idx] += arg.vals[idx];
    }

    return *this;   
}


template <typename T>
Array<T> Array<T>::operator+(T arg)
{
    // Array<T> result{shape};
    // result.from_vector(vals);
    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] += arg;
    }
    return result;
}


template <typename T>
Array<T>& Array<T>::operator+=(T arg)
{
    for (luint idx = 0; idx < size_; idx++)
    {
        this->vals[idx] += arg;
    }
    return *this;   
}

template <typename T>
Array<T> Array<T>::operator-(T arg)
{
    // Array<T> result{shape};
    // result.from_vector(vals);

    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] -= arg;
    }
    return result;
}


template <typename T>
Array<T>& Array<T>::operator-=(T arg)
{
    for (luint idx = 0; idx < size_; idx++)
    {
        this->vals[idx]-= arg;
    }
    return *this;   
}

template <typename T>
T& Array<T>::at(lint index)
{
    // std::cout << "Accessing " << index << " of " << this->size() << '\n';

    luint uindex;
    if (index < 0)
    {
        uindex = this->size() - static_cast<luint>(-index);
    }
    else
    {
        uindex = static_cast<luint>(index);
    }
    return vals.at(uindex);
}


template <typename T>
T Array<T>::at(lint index) const 
{
    // std::cout << "Accessing " << index << " of " << this->size() << '\n';
    luint uindex;
    if (index < 0)
    {
        uindex = this->size() - static_cast<luint>(-index);
    }
    else
    {
        uindex = static_cast<luint>(index);
    }
    return vals.at(uindex);
}

template <typename T>
T& Array<T>::at(index2d index)
{
    return vals.at(this->get_flat_idx(index));
}

template <typename T>
T Array<T>::at(index2d index) const 
{
    T output = vals.at(this->get_flat_idx(index));
    return output;
}    

template <typename T>
Array<T> Array<T>::get_slice(slice_1D indexes) const
{
    if (this->ndim != 1)
        throw std::runtime_error("Single slice indexes is applicible only for 1D-arrays");

    if (std::get<2>(indexes) == 0)
        throw std::runtime_error("Slice with zero step is not permitted.");

    lint end = std::get<1>(indexes);
    if (sgn(end) == -1 || sgn(end) == 0)
        end = this->size() + end + 1;
        
    lint step = std::abs(std::get<2>(indexes));
    lint begin = std::get<0>(indexes);

    luint slice_size = static_cast <lint> (std::floor(static_cast <float> (end - begin) / 
                                                      static_cast <float> (step)));
    Array<T> res(slice_size);

    std::vector<T> res_vals;
    res_vals.reserve(slice_size);

    if (std::get<2>(indexes) > 0)
    {
        for (luint idx = 0; idx < slice_size; idx++)
        {
            res_vals.push_back(vals.at(begin + idx * step));
        }
    }
    else
    {
        for (luint idx = 1; idx <= slice_size; idx++)
        {
            res_vals.push_back(vals.at(end - idx * step));
        }        
    }

    res_vals.shrink_to_fit();
    res.from_vector(res_vals);
    return res;
}

template <typename T>
Array<T> Array<T>::get_slice(slice_1D indexes_i, slice_1D indexes_j) const
{
    // TODO: reconsider implementing better alternative to current indexing approach
    if (this->ndim != 2)
        throw std::runtime_error("Double slice indexes is applicible only for 1D-arrays");

    if (std::get<2>(indexes_i) == 0 || std::get<2>(indexes_j) == 0)
        throw std::runtime_error("Slice with zero step is not permitted.");

    lint end_i = std::get<1>(indexes_i);
    lint end_j = std::get<1>(indexes_j);

    if (sgn(end_i) == -1 || sgn(end_i) == 0)
        end_i = this->shape.at(0) + end_i + 1;

    if (sgn(end_j) == -1 || sgn(end_j) == 0)
        end_j = this->shape.at(1) + end_j + 1;

    lint step_i = std::abs(std::get<2>(indexes_i));
    lint begin_i = std::get<0>(indexes_i);

    lint step_j = std::abs(std::get<2>(indexes_j));
    lint begin_j = std::get<0>(indexes_j);

    luint slice_size_i = static_cast <lint> (std::floor(static_cast <float> (end_i - begin_i) / 
                                                        static_cast <float> (step_i)));

    luint slice_size_j = static_cast <lint> (std::floor(static_cast <float> (end_j - begin_j) / 
                                                        static_cast <float> (step_j)));


    std::vector<luint> shape = {slice_size_i, slice_size_j};
    Array<T> res = zeros<T>(shape);

    std::cout << slice_size_i << " - slice_size_i, slice_size_j - " << slice_size_j << '\n';

    for (luint i = 0; i < slice_size_i; i++)
    {
        for (luint j = 0; j < slice_size_j; j++)
        {
            luint i_full = static_cast <int> (std::get<2>(indexes_i) > 0) * (begin_i + i * step_i) +
                           static_cast <int> (std::get<2>(indexes_i) < 0) * (end_i   - i * step_i);
            luint j_full = static_cast <int> (std::get<2>(indexes_j) > 0) * (begin_j + j * step_j) +
                           static_cast <int> (std::get<2>(indexes_j) < 0) * (end_j   - j * step_j);
            // std::cout << i_full << " " << j_full << " of " << slice_size_j << '\n'; 
            res.at({i, j}) = this->at({i_full, j_full});
        }
    }

    return res;
}

template <typename T>
void Array<T>::set_slice(slice_1D indexes, const Array<T>& values)
{
    if (this->ndim != 1)
        throw std::runtime_error("Setting slice with single set of indexes is applicible only for modifying 1D-arrays.");

    if (values.ndim != 1)
        throw std::runtime_error("Setting slice with single set of indexes is applicible only for placing 1D-arrays.");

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
void Array<T>::set_slice(slice_1D indexes_i, slice_1D indexes_j, const Array<T>& values)
{
    if (this->ndim != 2)
        throw std::runtime_error("Setting slice with two sets of indexes is applicible only for modifying 2D-arrays.");

    if (values.ndim != 2)
        throw std::runtime_error("Setting slice with two sets of indexes is applicible only for placing 2D-arrays.");

    lint end_i = std::get<1>(indexes_i);
    lint end_j = std::get<1>(indexes_j);

    if (sgn(end_i) == -1 || sgn(end_i) == 0)
        end_i = this->shape.at(0) + end_i;

    if (sgn(end_j) == -1 || sgn(end_j) == 0)
        end_j = this->shape.at(0) + end_j;

    lint step_i = std::abs(std::get<2>(indexes_i));
    lint begin_i = std::get<0>(indexes_i);

    lint step_j = std::abs(std::get<2>(indexes_j));
    lint begin_j = std::get<0>(indexes_j);

    luint slice_size_i = static_cast <lint> (std::floor(static_cast <float> (end_i - begin_i) / 
                                                        static_cast <float> (step_i)));

    luint slice_size_j = static_cast <lint> (std::floor(static_cast <float> (end_j - begin_j) / 
                                                        static_cast <float> (step_j)));

    if (values.shape.at(0) != slice_size_i || values.shape.at(1) != slice_size_j)
        throw std::runtime_error("Sizes of placing indexes (passed as slices) and matrixes to be placed mismatch.");

    for (luint i = 0; i < slice_size_i; i++)
    {
        for (luint j = 0; j < slice_size_j; j++)
        {
            luint i_full = static_cast <int> (std::get<2>(indexes_i) > 0) * (begin_i + i * step_i) +
                           static_cast <int> (std::get<2>(indexes_i) < 0) * (end_i   - i * step_i);
            luint j_full = static_cast <int> (std::get<2>(indexes_j) > 0) * (begin_j + j * step_j) +
                           static_cast <int> (std::get<2>(indexes_j) < 0) * (end_j   - j * step_j);

            this->at({i_full, j_full}) = values.at({i, j});
        }
    }
}

template <typename T>
void Array<T>::append(const Array<T>& arg)
{
    shape[0] += arg.shape.at(0);
    size_ += arg.size_;
    vals.insert(vals.end(), arg.begin(), arg.end());
}

template <typename T>
void Array<T>::push_back(T elem)
{
    if (shape.size() == 0)
    {

    }
    if (shape.size() > 1)
        throw std::range_error{"Trying to push_back to an array of dim > 1"};

    size_ += 1;    
    shape[0] += 1;
                
    vals.push_back(elem);
}

template <typename T>
void Array<T>::numpyOutput(std::ostream& stream) // std::ostream& std::optional<std::ofstream>&
{
    stream << std::fixed << std::setprecision(15);
    stream << "np.array([";

    if (this->shape.size() > 2)
    {
        stream << "]) \n Warning: Array<T>::numpyOutput() is implemented only for 1D and 2D arrays. \n";
        return;
    }

    bool is_complex;
    if constexpr(std::is_same_v<T, complexf> || 
                 std::is_same_v<T, complexd> ||
                 std::is_same_v<T, complexdd>)
        is_complex = true;
    else
        is_complex = false;

    switch (this->shape.size())
    {
    case 1:
        for (luint idx = 0; idx < this->shape.at(0); idx++)
        {
                if (is_complex)
                    stream << "complex";
                stream << this->at(idx);

                if (idx != this->shape.at(0) - 1)
                    stream << ", ";
        }
        stream << "])\n";
        return;

    case 2:
        for (luint idx_i = 0; idx_i < this->shape.at(0); idx_i++)
        {
            stream << "[";
            for (luint idx_j = 0; idx_j < this->shape.at(1); idx_j++)
            {
                if (is_complex)
                    stream << "complex";
                stream << this->at({idx_i, idx_j});
                if (idx_j != this->shape.at(1) - 1)
                    stream << ", ";
            }
            if (idx_i != shape.at(0) - 1)
                stream << "],\n";
        }
        stream << "]])\n";
        return;

    default:
        return;
    }
}

// template <typename T>
// void Array<T>::numpyOutput()
// {
//     // Implement separate logic for float, double, long double arrays to avoid "complex" marker
//     std::cout << std::fixed << std::setprecision(15);
//     std::cout << "np.array([";

//     if (this->shape.size() > 2)
//     {
//         std::cout << "Warning: Array<T>::numpyOutput() is implemented only for 1D and 2D arrays. \n";
//         return;
//     }

//     bool is_complex;
//     if constexpr(std::is_same_v<T, complexf> || 
//                  std::is_same_v<T, complexd> ||
//                  std::is_same_v<T, complexdd>)
//         is_complex = true;
//     else
//         is_complex = false;

//     switch (this->shape.size())
//     {
//     case 1:
//         for (luint idx = 0; idx < this->shape.at(0); idx++)
//         {
//                 if (is_complex)
//                     std::cout << "complex";
//                 std::cout << this->at(idx);
//                 // else
//                 //     std::cout << this->at(idx);

//                 if (idx != this->shape.at(0) - 1)
//                     std::cout << ", ";
//         }
//         std::cout << "])\n";
//         return;

//     case 2:
//         for (luint idx_i = 0; idx_i < this->shape.at(0); idx_i++)
//         {
//             std::cout << "[";
//             for (luint idx_j = 0; idx_j < this->shape.at(1); idx_j++)
//             {
//                 if (is_complex)
//                     std::cout << "complex";
//                 std::cout << this->at({idx_i, idx_j}); //  idxs
//                 if (idx_j != this->shape.at(1) - 1)
//                     std::cout << ", ";
//             }
//             if (idx_i != shape.at(0) - 1)
//                 std::cout << "],\n";
//         }
//         std::cout << "]])\n";
//         return;

//     default:
//         return;
//     }
// }

template <typename T>
T Array<T>::vvprod(const Array<T>& arg) const
{
    // Scalar product of vectors, takes two vectors as args, and returns scalar.
    // Implement simple logic of 1D * 1D and 2D * 2D (where each vector is a 1D, but unsqueezed)
    // if (arg.shape.size() == 1)
    // {
    //     throw std::invalid_argument{"Only 1D-array can be passed as arg to vector-vector mult."};
    // }
    if (arg.ndim == 1)
    {
        if (arg.shape[0] != shape[0] || arg.ndim != this->ndim)
        {
            throw std::invalid_argument{"Mismatching shapes or dims of arrays are unsupported in vector-vector product."};
        }

        T result { 0 };
        for (luint idx = 0; idx < shape[0]; idx++)
        {
            result += vals[idx] * arg.vals[idx];
        }
        return result;
    }
    else if (arg.ndim == 2)
    {
        if (arg.size() != this->size() || arg.shape.at(0) != this->shape.at(0) || arg.shape.at(1) != this->shape.at(1))
            throw std::invalid_argument{"Mismatching shapes or dims of arrays are unsupported in vector-vector product."};

        T result { 0 };
        for (luint idx = 0; idx < this->vals.size(); idx++)
        {
            result += this->vals.at(idx) * arg.vals.at(idx);
        }
        return result;
    }
    else
    {
        throw std::runtime_error("Input has too high dim., unexpected behavior.");
    }
}

#pragma GCC push_options
#pragma GCC optimize ("O0")
template <typename T>
Array<T> Array<T>::mmprod(const Array<T>& arg, bool transposed) const 
{
    // To improve the performance over the naive approach e.g. Winogradow
    // Check correctness of 'transposed'

    if (transposed)
    {
        if (arg.shape.size() != 2)
        {
            throw std::invalid_argument{"Only 2D-array can be passed as arg to matrix-matrix mult."};
        }
        
        if (arg.shape[0] != shape[0])
        {
            throw std::invalid_argument{"Mismatching shapes of matrixes in multiplication."};
        }
        
        // Validate optimal way to take array elements
        std::vector<luint> res_shape = {shape[0], arg.shape[1]};
        Array<T> result = zeros<T>(res_shape);

        for(luint i = 0; i < shape[1]; i++){
            #pragma omp parallel for
            for(luint j = 0; j < arg.shape[1]; j++){
                T sum(0.), corr(0.);

                for(luint k = 0; k < shape[0]; k++)
                {
                    T y = this->at(std::make_tuple(k, i)) * arg.at(std::make_tuple(k, j)) - corr;
                    T t = sum + y;
                    T z = t - sum;
                    corr = z - y;
                    sum = t;                    
                }
                result.at(std::make_tuple(i, j)) = sum;
            }
        }
        return result;
    }
    else
    {
        if (arg.shape.size() != 2)
        {
            throw std::invalid_argument{"Only 2D-array can be passed as arg to matrix-matrix mult."};
        }
        
        if (arg.shape[0] != shape[1])
        {
            throw std::invalid_argument{"Mismatching shapes of matrixes in multiplication."};
        }
        
        // Validate optimal way to take array elements
        std::vector<luint> res_shape = {shape[1], arg.shape[1]};
        Array<T> result = zeros<T>(res_shape);

        for(luint i = 0; i < shape[0]; i++){
            #pragma omp parallel for
            for(luint j = 0; j < arg.shape[1]; j++){
                T sum {static_cast <T> (0)};
                for(luint k = 0; k < shape[1]; k++){
                    sum += this->at(std::make_tuple(i, k)) * arg.at(std::make_tuple(k, j));
                }
                result.at(std::make_tuple(i, j)) = sum;
            }
        }     
        return result;
    }
}
#pragma GCC pop_options

template <typename T>
T Array<T>::max() const
{
    if constexpr(std::is_same_v<T, unsigned int> ||
                 std::is_same_v<T, long unsigned int>)
    {
        auto max_val = T(0);

        for (auto const& elem : this->vals)
        {
            auto val_abs = elem;
            if (val_abs > max_val)
                max_val = val_abs;
        }

        return max_val;
    }
    else
    {
        auto max_val = std::abs(T(0.));
        for (auto const& elem : this->vals)
        {
            auto val_abs = std::abs(elem);
            if (val_abs > max_val)
                max_val = val_abs;
        }

        return max_val;
    }
}

// template <typename T>
// Array<T> Array<T>::max(const uint dim) const
// {
//     for (auto const ) 
// }

// template <typename T>
// Array<T> Array<T>::max(const std::vector<int> dim) const
// {

// }

template <typename T, typename U>
Array<T> staticCastInto(const Array<U>& arg)
{
    std::vector<T> recast_vals(arg.size(), static_cast<T> (0.));
    Array<T> recast_array(arg.shape);

    std::transform(arg.begin(), arg.end(), recast_vals.begin(), [](U arg){return static_cast<T> (arg);});
    recast_array.from_vector(recast_vals);

    return recast_array;
}

template<typename T, typename U>
Array<T> matchTypes(const Array<U>& value)
{
  auto variable = [&value]{if constexpr (std::is_same_v<T, U>)
                           {
                               Array<T> res = value;
                               return res;
                           }
                           else 
                               return staticCastInto<T, U>(value);}();

  return variable;
}

template <typename T>
std::vector<std::reference_wrapper<T>> getReferenceWrappers(Array<T>& origin, luint start_idx, luint end_idx)
{
    if (origin.begin() + end_idx > origin.end())
        throw std::out_of_range("Trying to get ref of elements beyond the origin end pointer.");
    return std::vector<std::reference_wrapper<T>>(origin.begin() + start_idx, origin.begin() + end_idx);
}

template <typename T, typename U>
Array<T> apply(const Array<U>& arg, const std::function<T(U)>& func)
{
    Array<T> res(arg.shape);

    std::vector<T> applied_vals(arg.size(), static_cast<T>(0.));
    std::transform(arg.begin(), arg.end(), applied_vals.begin(), func);

    res.from_vector(applied_vals);
    return res;
}

template <typename T> 
Array<T> default_constructor(std::vector<luint> shape, T value)
{
    Array<T> arr(shape);
    arr.full(value);
    return arr;
}

template <typename T, typename V> 
Array<T> full_like(const Array<V>& like, T value)
{
    return default_constructor<T>(like.shape, value);
}

template <typename T> 
Array<T> zeros(luint shape)
{
    return default_constructor(std::vector<luint>(1, shape), static_cast <T> (0.));
}

template <typename T> 
Array<T> zeros(std::vector<luint> shape)
{
    return default_constructor(shape, static_cast <T> (0.));
}

template <typename T> 
Array<T> eye(luint shape, T value)
{
    Array<T> res = default_constructor({shape, shape}, static_cast <T> (0.));
    for (luint idx = 0; idx < shape; idx++)
        res.at(std::make_tuple(idx, idx)) = value;

    return res;
}

template <typename T> 
Array<T> eye_like(const Array<T>& like, T value) 
{
    if (like.shape.size() != 2 || like.shape.at(0) != like.shape.at(0))
        throw std::runtime_error("Can not produce eye_like from non-square array!");

    Array<T> res = default_constructor(like.shape, static_cast <T> (0.));
    for (luint idx = 0; idx < like.shape.at(0); idx++)
        res.at(std::make_tuple(idx, idx)) = value;

    return res;
}

template <typename T> 
Array<T> zeros_like(const Array<T>& like)
{
    return default_constructor(like.shape, static_cast <T> (0.));
}

template <typename T>
Array<T> diag(const Array<T>& input, bool dense)
{
    Array<T> output;
    switch (input.shape.size())
    {
        case 1:
        {
            std::vector<luint> shape_2D = {input.shape.at(0), input.shape.at(0)}; 
            output = zeros<T>(shape_2D);
            for (luint idx = 0; idx < shape_2D.at(0); idx++)
                output.at(std::make_tuple(idx, idx)) = input.at(idx);
            return output;
        }
        case 2:
        {
            if (input.shape.at(0) != input.shape.at(1))
                throw std::runtime_error("diag function implemented only for square matrices.");
            
            std::vector<luint> shape_res;
            if (dense)
                shape_res = {input.shape.at(0)};
            else
                shape_res = {input.shape.at(0), input.shape.at(0)};

            output = zeros<T>(shape_res);
            for (luint idx = 0; idx < shape_res.at(0); idx++)
            {
                if (dense)
                    output.at(idx) = input.at(std::make_tuple(idx, idx));
                else
                    output.at(std::make_tuple(idx, idx)) = input.at(std::make_tuple(idx, idx));
            }

            return output;

        }
        default:
        {
            throw std::runtime_error("diag function supports only 1D and 2D arrays");
            return zeros_like<T>(input);
        }
    }
}

template <typename T> 
Array<T> ones(std::vector<luint> shape)
{
    return default_constructor(shape, static_cast <T> (1.));
}

template <typename T> 
Array<T> ones(luint shape)
{
    return default_constructor(std::vector<luint>(1, shape), static_cast <T> (1.));
}

template <typename T> 
Array<T> ones_like(const Array<T>& like)
{
    return default_constructor(like.shape, static_cast <T> (1.));
}

template <typename T> 
Array<T> linspace(T begin, T end, luint number, bool endpoint)
{
    Array<T> res(number);
    T incr;
    if (endpoint)
        incr = (end - begin) / static_cast<T> (number - 1);
    else
        incr = (end - begin) / static_cast<T> (number);
    T curval = begin;
    for (luint elem_idx = 0; elem_idx < number; elem_idx++)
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
bool is_close(const Array<T>& a, const Array<T>& b, T eps)
{
    auto abs_eps = std::abs(eps);

    if (b.ndim != a.ndim)
    {
        std::cout << "is_close fails at case 1: different dims: " << a.ndim << " vs " << b.ndim << '\n';
        return false;
    }
    
    for (uint dim_idx = 0; dim_idx < a.shape.size(); dim_idx++)
    {
        if (a.shape.at(dim_idx) != b.shape.at(dim_idx))
        {
            std::cout << "is_close fails at case 2: different shapes: " << a.shape.at(dim_idx) << " vs " << b.shape.at(dim_idx) << '\n';
            return false;
        }        
    }

    for (uint internal_idx = 0; internal_idx < a.vals.size(); internal_idx++)
    {
        if (std::abs(a.vals.at(internal_idx) - b.vals.at(internal_idx)) > abs_eps)
        {
            std::cout << "is_close fails at case 3: different values at " << internal_idx << " : " << a.vals.at(internal_idx) << " vs " << b.vals.at(internal_idx) << '\n';
            return false;
        }
    }
    return true;
}

template <typename T> 
Array<T> operator-(T a, Array<T>& b)
{
    return (-b) + a;
}

template <typename T> 
Array<T> operator/(T a, Array<T>& b)
{
    Array<T> frac = full_like<T, T>(b, a);
    frac = frac / b;
    return frac;
}

template <typename T> 
Array<T> mvprod(const Array<T>& matrix, const Array<T>& vector, bool transpose_m)
{
    Array<T> result;
    if (transpose_m)
    {
        result = zeros<T>(matrix.shape[1]);        
        if (matrix.shape[0] != vector.size())
            throw std::invalid_argument{"Mismatching shape of matrix and vector in multiplication."};

        #pragma omp parallel for
        for(luint i = 0; i < matrix.shape[1]; i++)
        {
            T sum {static_cast <T> (0)};
            for(luint k = 0; k < matrix.shape[0]; k++)
            {
                sum += matrix.at(std::make_tuple(k, i)) * vector.at(k);
            }    
            result.at(i) = sum;
        }
    }
    else
    {
        result = zeros<T>(matrix.shape[0]);        
        if (matrix.shape[0] != vector.size())
            throw std::invalid_argument{"Mismatching shape of matrix and vector in multiplication."};

        #pragma omp parallel for
        for(luint i = 0; i < matrix.shape[0]; i++)
        {
            T sum {static_cast <T> (0)};
            for(luint k = 0; k < matrix.shape[1]; k++)
            {
                sum += matrix.at(std::make_tuple(i, k)) * vector.at(k);
            }
            result.at(i) = sum;
        }
    }
    return result;
}

// Explicit instantiation for classes

// sgn

template int sgn<lint>(lint arg);

template int sgn<float>(float arg);

template int sgn<double>(double arg);

template int sgn<long double>(long double arg);

// complexPow

template std::complex<float> complexPow(const std::complex<float>& base, const std::complex<float>& exponent);

template std::complex<double> complexPow(const std::complex<double>& base, const std::complex<double>& exponent);

template std::complex<long double> complexPow(const std::complex<long double>& base, const std::complex<long double>& exponent);

template std::complex<float> complexPow(const std::complex<float>& base, const uint& exponent);

template std::complex<double> complexPow(const std::complex<double>& base, const uint& exponent);

template std::complex<long double> complexPow(const std::complex<long double>& base, const uint& exponent);

// Array object and its member functions

template class Array<int>;

template class Array<luint>;

template class Array<uint>;

template class Array<float>;

template class Array<double>;

template class Array<long double>;

template class Array<complexf>;

template class Array<complexd>;

template class Array<complexdd>;

// Utility functions and implementations of binary operators, where array is on second position

// getReferenceWrappers

template std::vector<std::reference_wrapper<float>> 
    getReferenceWrappers<float>(Array<float>& origin, luint start_idx, luint end_idx);

template std::vector<std::reference_wrapper<double>> 
    getReferenceWrappers<double>(Array<double>& origin, luint start_idx, luint end_idx);    

template std::vector<std::reference_wrapper<long double>> 
    getReferenceWrappers<long double>(Array<long double>& origin, luint start_idx, luint end_idx);

template std::vector<std::reference_wrapper<complexf>> 
    getReferenceWrappers<complexf>(Array<complexf>& origin, luint start_idx, luint end_idx);

template std::vector<std::reference_wrapper<complexd>> 
    getReferenceWrappers<complexd>(Array<complexd>& origin, luint start_idx, luint end_idx);

template std::vector<std::reference_wrapper<complexdd>> 
    getReferenceWrappers<complexdd>(Array<complexdd>& origin, luint start_idx, luint end_idx);

// apply

template Array<float>
    apply<float, float>(const Array<float>& arg, const std::function<float(float)>& func);

template Array<complexf> 
    apply<complexf, float>(const Array<float>& arg, const std::function<complexf(float)>& func);

template Array<complexf> 
    apply<complexf, complexf>(const Array<complexf>& arg, const std::function<complexf(complexf)>& func);

template Array<double>
    apply<double, double>(const Array<double>& arg, const std::function<double(double)>& func);

template Array<complexd> 
    apply<complexd, double>(const Array<double>& arg, const std::function<complexd(double)>& func);

template Array<complexd> 
    apply<complexd, complexd>(const Array<complexd>& arg, const std::function<complexd(complexd)>& func);

template Array<long double>
    apply<long double, long double>(const Array<long double>& arg, const std::function<long double(long double)>& func);

template Array<complexdd> 
    apply<complexdd, long double>(const Array<long double>& arg, const std::function<complexdd(long double)>& func);

template Array<complexdd> 
    apply<complexdd, complexdd>(const Array<complexdd>& arg, const std::function<complexdd(complexdd)>& func);


// staticCastInto

template Array<complexf> 
    staticCastInto<complexf, float>(const Array<float>& arg);

template Array<complexd> 
    staticCastInto<complexd, double>(const Array<double>& arg);

template Array<complexdd> 
    staticCastInto<complexdd, long double>(const Array<long double>& arg);

// matchTypes

template Array<float> 
    matchTypes<float, float>(const Array<float>& arg);

template Array<complexf> 
    matchTypes<complexf, float>(const Array<float>& arg);

template Array<complexf> 
    matchTypes<complexf, complexf>(const Array<complexf>& arg);

template Array<double> 
    matchTypes<double, double>(const Array<double>& arg);

template Array<complexd> 
    matchTypes<complexd, double>(const Array<double>& arg);

template Array<complexd> 
    matchTypes<complexd, complexd>(const Array<complexd>& arg);

template Array<long double> 
    matchTypes<long double, long double>(const Array<long double>& arg);

template Array<complexdd> 
    matchTypes<complexdd, long double>(const Array<long double>& arg);

template Array<complexdd> 
    matchTypes<complexdd, complexdd>(const Array<complexdd>& arg);

// default_constructor

template Array<float> 
    default_constructor<float>(std::vector<luint> shape, float value);

template Array<double> 
    default_constructor<double>(std::vector<luint> shape, double value);

template Array<long double> 
    default_constructor<long double>(std::vector<luint> shape, long double value);

template Array<complexf> 
    default_constructor<complexf>(std::vector<luint> shape, complexf value);

template Array<complexd> 
    default_constructor<complexd>(std::vector<luint> shape, complexd value);

template Array<complexdd> 
    default_constructor<complexdd>(std::vector<luint> shape, complexdd value);

// full_like

template Array<float>
    full_like<float, float>(const Array<float>& like, float value);

template Array<double> 
    full_like<double, double>(const Array<double>& like, double value);

template Array<long double> 
    full_like<long double, long double>(const Array<long double>& like, long double value);

template Array<complexf> 
    full_like<complexf, float>(const Array<float>& like, complexf value);

template Array<complexf> 
    full_like<complexf, complexf>(const Array<complexf>& like, complexf value);

template Array<complexd> 
    full_like<complexd, double>(const Array<double>& like, complexd value);

template Array<complexd> 
    full_like<complexd, complexd>(const Array<complexd>& like, complexd value);

template Array<complexdd> 
    full_like<complexdd, long double>(const Array<long double>& like, complexdd value);

template Array<complexdd> 
    full_like<complexdd, complexdd>(const Array<complexdd>& like, complexdd value);

// zeros from int

template Array<float> zeros<float>(luint shape);

template Array<double> zeros<double>(luint shape);

template Array<long double> zeros<long double>(luint shape);

template Array<complexf> zeros<complexf>(luint shape);

template Array<complexd> zeros<complexd>(luint shape);

template Array<complexdd> zeros<complexdd>(luint shape);

// zeros from vector

template Array<float> zeros<float>(std::vector<luint> shape);

template Array<double> zeros<double>(std::vector<luint> shape);

template Array<long double> zeros<long double>(std::vector<luint> shape);

template Array<complexf> zeros<complexf>(std::vector<luint> shape);

template Array<complexd> zeros<complexd>(std::vector<luint> shape);

template Array<complexdd> zeros<complexdd>(std::vector<luint> shape);

// zeros_like

template Array<float> zeros_like<float>(const Array<float>& like);

template Array<double> zeros_like<double>(const Array<double>& like);

template Array<long double> zeros_like<long double>(const Array<long double>& like);

template Array<complexf> zeros_like<complexf>(const Array<complexf>& like);

template Array<complexd> zeros_like<complexd>(const Array<complexd>& like);

template Array<complexdd> zeros_like<complexdd>(const Array<complexdd>& like);

// eye

template Array<float> eye(luint shape, float value);

template Array<double> eye(luint shape, double value);

template Array<long double> eye(luint shape, long double value);

template Array<complexf> eye(luint shape, complexf value);

template Array<complexd> eye(luint shape, complexd value);

template Array<complexdd> eye(luint shape, complexdd value);

// eye_like

template Array<float> eye_like(const Array<float>& like, float value);

template Array<double> eye_like(const Array<double>& like, double value);

template Array<long double> eye_like(const Array<long double>& like, long double value);

template Array<complexf> eye_like(const Array<complexf>& like, complexf value);

template Array<complexd> eye_like(const Array<complexd>& like, complexd value);

template Array<complexdd> eye_like(const Array<complexdd>& like, complexdd value);

// diag

template Array<float> diag<float>(const Array<float>& input, bool dense);

template Array<double> diag<double>(const Array<double>& input, bool dense);

template Array<long double> diag<long double>(const Array<long double>& input, bool dense);

template Array<complexf> diag<complexf>(const Array<complexf>& input, bool dense);

template Array<complexd> diag<complexd>(const Array<complexd>& input, bool dense);

template Array<complexdd> diag<complexdd>(const Array<complexdd>& input, bool dense );

// ones from int

template Array<float> ones<float>(luint shape);

template Array<double> ones<double>(luint shape);

template Array<long double> ones<long double>(luint shape);

template Array<complexf> ones<complexf>(luint shape);

template Array<complexd> ones<complexd>(luint shape);

template Array<complexdd> ones<complexdd>(luint shape);

// ones from vector

template Array<float> ones<float>(std::vector<luint> shape);

template Array<double> ones<double>(std::vector<luint> shape);

template Array<long double> ones<long double>(std::vector<luint> shape);

template Array<complexf> ones<complexf>(std::vector<luint> shape);

template Array<complexd> ones<complexd>(std::vector<luint> shape);

template Array<complexdd> ones<complexdd>(std::vector<luint> shape);

// ones_like

template Array<float> ones_like<float>(const Array<float>& like);

template Array<double> ones_like<double>(const Array<double>& like);

template Array<long double> ones_like<long double>(const Array<long double>& like);

template Array<complexf> ones_like<complexf>(const Array<complexf>& like);

template Array<complexd> ones_like<complexd>(const Array<complexd>& like);

template Array<complexdd> ones_like<complexdd>(const Array<complexdd>& like);

// linspace

template Array<float> linspace<float>(float begin, float end, luint number, bool endpoint);

template Array<double> linspace<double>(double begin, double end, luint number, bool endpoint);

template Array<long double> linspace<long double>(long double begin, long double end, luint number, bool endpoint);

template Array<complexf> linspace<complexf>(complexf begin, complexf end, luint number, bool endpoint);

template Array<complexd> linspace<complexd>(complexd begin, complexd end, luint number, bool endpoint);

template Array<complexdd> linspace<complexdd>(complexdd begin, complexdd end, luint number, bool endpoint);

// operator+ between template parameter and an array

template Array<float> operator+<float>(float a, Array<float>& b);

template Array<double> operator+<double>(double a, Array<double>& b);

template Array<long double> operator+<long double>(long double a, Array<long double>& b);

template Array<complexf> operator+<complexf>(complexf a, Array<complexf>& b);

template Array<complexd> operator+<complexd>(complexd a, Array<complexd>& b);

template Array<complexdd> operator+<complexdd>(complexdd a, Array<complexdd>& b);

// operator* between template parameter and an array

template Array<float> operator*<float>(float a, Array<float>& b);

template Array<double> operator*<double>(double a, Array<double>& b);

template Array<long double> operator*<long double>(long double a, Array<long double>& b);

template Array<complexf> operator*<complexf>(complexf a, Array<complexf>& b);

template Array<complexd> operator*<complexd>(complexd a, Array<complexd>& b);

template Array<complexdd> operator*<complexdd>(complexdd a, Array<complexdd>& b);

// operator- between template parameter and an array

template Array<float> operator-<float>(float a, Array<float>& b);

template Array<double> operator-<double>(double a, Array<double>& b);

template Array<long double> operator-<long double>(long double a, Array<long double>& b);

template Array<complexf> operator-<complexf>(complexf a, Array<complexf>& b);

template Array<complexd> operator-<complexd>(complexd a, Array<complexd>& b);

template Array<complexdd> operator-<complexdd>(complexdd a, Array<complexdd>& b);  

// operator/ between template two arrays

// template Array<float> operator/<float>(Array<float>& a, Array<float>& b);

// template Array<double> operator/<double>(Array<double>& a, Array<double>& b);

// template Array<long double> operator/<long double>(Array<long double>& a, Array<long double>& b);

// template Array<complexf> operator/<complexf>(Array<complexf>& a, Array<complexf>& b);

// template Array<complexd> operator/<complexd>(Array<complexd>& a, Array<complexd>& b);

// template Array<complexdd> operator/<complexdd>(Array<complexdd>& a, Array<complexdd>& b);  

// operator/ between template parameter and an array

template Array<float> operator/<float>(float a, Array<float>& b);

template Array<double> operator/<double>(double a, Array<double>& b);

template Array<long double> operator/<long double>(long double a, Array<long double>& b);

template Array<complexf> operator/<complexf>(complexf a, Array<complexf>& b);

template Array<complexd> operator/<complexd>(complexd a, Array<complexd>& b);

template Array<complexdd> operator/<complexdd>(complexdd a, Array<complexdd>& b);  

// is_close

template bool is_close<float>(const Array<float>& a, const Array<float>& b, float eps); // , float eps = static_cast <float> (1E-7)

template bool is_close<double>(const Array<double>& a, const Array<double>& b, double eps); // , double eps = static_cast <double> (1E-7)

template bool is_close<long double>(const Array<long double>& a, const Array<long double>& b, long double eps);//,
                                    // long double eps = static_cast <long double> (1E-7));

template bool is_close<complexf>(const Array<complexf>& a, const Array<complexf>& b, complexf eps); // ,
                                //  complexf eps = static_cast <complexf> (1E-7)

template bool is_close<complexd>(const Array<complexd>& a, const Array<complexd>& b, complexd eps); //                                  complexd eps = static_cast <complexd> (1E-7)

template bool is_close<complexdd>(const Array<complexdd>& a, const Array<complexdd>& b, complexdd eps); // complexdd eps = static_cast <complexdd> (1E-7)

// mvprod

template Array<float> mvprod<float>(const Array<float>& matrix, const Array<float>& vector, bool transpose_m);

template Array<double> mvprod<double>(const Array<double>& matrix, const Array<double>& vector, bool transpose_m);

template Array<long double> mvprod<long double>(const Array<long double>& matrix, const Array<long double>& vector, bool transpose_m);

template Array<complexf> mvprod<complexf>(const Array<complexf>& matrix, const Array<complexf>& vector, bool transpose_m);

template Array<complexd> mvprod<complexd>(const Array<complexd>& matrix, const Array<complexd>& vector, bool transpose_m);

template Array<complexdd> mvprod<complexdd>(const Array<complexdd>& matrix, const Array<complexdd>& vector, bool transpose_m);

} // namespace gallite::array