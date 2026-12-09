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

#include "types.hpp"

#include "array/kahan.hpp"
#include "array/array.hpp"


namespace gallite::array
{

using namespace gallite::types;

constexpr complexdd I1(0., 1.);

template <typename T>
int sgn(T arg) 
{
    return (T(0) < arg) - (arg < T(0));
}

template <typename T> // Play with pointers vs object in template & corresponding
Array<T>::Array()
{
    size_ = 0;
    ndim = 0;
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
    size_ = std::reduce(sh.begin(), sh.end(), luint{1}, std::multiplies<luint>());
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
    using pythontools::PyRef;

    constexpr bool is_complex =
        std::is_same_v<T, complexf> ||
        std::is_same_v<T, complexd> ||
        std::is_same_v<T, complexdd>;

    PyRef empty_fn(PyObject_GetAttrString(numpy, "empty"));
    if (!empty_fn) return nullptr;

    PyRef dtype(PyObject_GetAttrString(numpy, is_complex ? "complex128" : "float64"));
    if (!dtype) return nullptr;

    PyRef shape_arg(PyLong_FromUnsignedLong(this->size()));
    if (!shape_arg) return nullptr;

    PyRef transformed(PyObject_CallFunctionObjArgs(empty_fn.get(), shape_arg.get(), dtype.get(),
                      nullptr));
    if (!transformed) return nullptr;

    const luint psize = this->size();
    for (luint idx = 0; idx < psize; idx++)
    {
        PyRef key(PyLong_FromUnsignedLong(idx));
        PyRef elem(pythontools::floatOrComplexToPythoic(this->at(idx)));
        if (!key || !elem) return nullptr;

        if (PyObject_SetItem(transformed.get(), key.get(), elem.get()) < 0)
            return nullptr;
    }

    return transformed.release();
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
    {
        first_corr = static_cast <luint> (this->shape.at(axis) + first);
        if (first_corr >= shape.at(axis))
            throw std::runtime_error("Index out of shape due to internal error.");
    }

    if (second >= 0)
        second_corr = static_cast <luint> (second);
    else
    {
        second_corr = static_cast <luint> (this->shape.at(axis) + second);
        if (second_corr >= shape.at(axis))
            throw std::runtime_error("Index out of shape due to internal error.");
    }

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

GALLITE_NO_FASTMATH_BEGIN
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
GALLITE_NO_FASTMATH_END    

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
Array<T> Array<T>::operator*(const Array<T>& arg)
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
Array<T> Array<T>::operator*(const T arg)
{
    Array<T> result = this->copy();

    for (luint idx = 0; idx < size_; idx++)
    {
        result.vals[idx] *= arg;
    }
    return result;
}


template <typename T>
Array<T> Array<T>::operator/(const Array<T>& arg)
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
Array<T> Array<T>::operator/(const T arg)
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
Array<T> Array<T>::power(const uint exp)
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
Array<T> Array<T>::operator+(const Array<T>& arg){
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
Array<T> Array<T>::operator-(const Array<T>& arg)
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
Array<T>& Array<T>::operator+=(const Array<T>& arg)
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
Array<T> Array<T>::operator+(const T arg)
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
Array<T>& Array<T>::operator+=(const T arg)
{
    for (luint idx = 0; idx < size_; idx++)
    {
        this->vals[idx] += arg;
    }
    return *this;   
}

template <typename T>
Array<T> Array<T>::operator-(const T arg)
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
Array<T>& Array<T>::operator-=(const T arg)
{
    for (luint idx = 0; idx < size_; idx++)
    {
        this->vals[idx]-= arg;
    }
    return *this;   
}

template <typename T>
T& Array<T>::at(const lint index)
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
T Array<T>::at(const lint index) const 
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
T& Array<T>::at(const index2d index)
{
    return vals.at(this->get_flat_idx(index));
}

template <typename T>
T Array<T>::at(const index2d index) const 
{
    T output = vals.at(this->get_flat_idx(index));
    return output;
}    

std::tuple<luint, luint, luint, lint> sliceInfo(const slice_1D slice, const luint dim_len)
{
    // std::tie(begin, end, count, step) = sliceInfo(slice, dim_len)
    
    if (std::get<2>(slice) == 0)
        throw std::runtime_error("Slice with zero step is not permitted.");

    lint end = std::get<1>(slice);
    if (sgn(end) == -1 || sgn(end) == 0)
        end = dim_len + end + 1;
        
    lint step = std::abs(std::get<2>(slice));
    lint begin = std::get<0>(slice);

    luint slice_size = (end > begin) ? 
                       (static_cast <luint> (std::floor(static_cast <float> (end - begin + step - 1) / 
                                                        static_cast <float> (step)))) : 0;

    return std::make_tuple(begin, end, slice_size, step);
}


template <typename T>
Array<T> Array<T>::get_slice(const slice_1D indexes) const
{
    if (this->ndim != 1)
        throw std::runtime_error("Single slice indexes is applicible only for 1D-arrays");

    luint begin, end, slice_size;
    lint step;

    std::tie(begin, end, slice_size, step) = sliceInfo(indexes, this->size());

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
Array<T> Array<T>::get_slice(const slice_1D indexes_i, const slice_1D indexes_j) const
{
    // TODO: reconsider implementing better alternative to current indexing approach
    if (this->ndim != 2)
        throw std::runtime_error("Double slice indexes is applicible only for 1D-arrays");

    luint begin_i, end_i, slice_size_i, begin_j, end_j, slice_size_j;
    lint step_i, step_j;

    std::tie(begin_i, end_i, slice_size_i, step_i) = sliceInfo(indexes_i, this->shape.at(0));
    std::tie(begin_j, end_j, slice_size_j, step_j) = sliceInfo(indexes_j, this->shape.at(1));

    std::vector<luint> shape = {slice_size_i, slice_size_j};
    Array<T> res = zeros<T>(shape);

    // std::cout << slice_size_i << " - slice_size_i, slice_size_j - " << slice_size_j << '\n';

    for (luint i = 0; i < slice_size_i; i++)
    {
        for (luint j = 0; j < slice_size_j; j++)
        {
            luint i_full = static_cast <int> (std::get<2>(indexes_i) > 0) * (begin_i + i * step_i) +
                           static_cast <int> (std::get<2>(indexes_i) < 0) * (end_i   - i * step_i);
            luint j_full = static_cast <int> (std::get<2>(indexes_j) > 0) * (begin_j + j * step_j) +
                           static_cast <int> (std::get<2>(indexes_j) < 0) * (end_j   - j * step_j);
            
            res.at({i, j}) = this->at({i_full, j_full});
        }
    }

    return res;
}

template <typename T>
void Array<T>::set_slice(const slice_1D indexes, const Array<T>& values)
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
void Array<T>::set_slice(const slice_1D indexes_i, const  slice_1D indexes_j, const Array<T>& values)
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
    // TODO: add axis: currently, only 0-th is supported.
    if (shape.size() == 0)
    {
        ndim = arg.ndim;
        shape = {0};
    }
    else
    {
        if (ndim != arg.ndim)
            throw std::runtime_error("Can't append an array of mismatching dimensions.");
    }

    shape[0] += arg.shape.at(0);
    size_ += arg.size_;
    vals.insert(vals.end(), arg.begin(), arg.end());
}

template <typename T>
void Array<T>::push_back(const T elem)
{
    if (shape.size() == 0)
    {
        ndim = 1;
        shape = {0};
    }
    if (shape.size() > 1)
        throw std::range_error{"Trying to push_back to an array of dim > 1"};

    size_ += 1;    
    shape[0] += 1;
                
    vals.push_back(elem);
}

template <typename T>
void Array<T>::numpyOutput(std::ostream& stream) const // std::ostream& std::optional<std::ofstream>&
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


template <typename T>
T Array<T>::vvprod(const Array<T>& arg) const
{
    if (arg.ndim == 1)
    {
        if (arg.shape[0] != shape[0] || arg.ndim != this->ndim)
        {
            throw std::invalid_argument{"Mismatching shapes or dims of arrays are unsupported in vector-vector product."};
        }

        T result { 0 };
        for (luint idx = 0; idx < shape[0]; idx++)
        {
            if constexpr(std::is_same_v<T, complexf> || 
                         std::is_same_v<T, complexd> ||
                         std::is_same_v<T, complexdd>)
                result += vals[idx] * std::conj(arg.vals[idx]);                
            else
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
            if constexpr(std::is_same_v<T, complexf> ||
                         std::is_same_v<T, complexd> ||
                         std::is_same_v<T, complexdd>)
                result += this->vals.at(idx) * std::conj(arg.vals.at(idx));         
            else            
                result += this->vals.at(idx) * arg.vals.at(idx);
        }
        return result;
    }
    else
    {
        throw std::runtime_error("Input has too high dim., unexpected behavior.");
    }
}

GALLITE_NO_FASTMATH_BEGIN
template <typename T>
Array<T> Array<T>::mmprod(const Array<T>& arg, bool transposed) const
{
    if (this->shape.size() != 2 || arg.shape.size() != 2)
        throw std::invalid_argument{"Only 2D-arrays can be passed to matrix-matrix mult."};

    const T* A = this->vals.data();
    const T* B = arg.vals.data();

    if (transposed)
    {
        // A is (M x N), B is (M x K), result = A^H * B is (N x K)
        const luint M = shape[0];
        const luint N = shape[1];
        const luint K = arg.shape[1];
        if (arg.shape[0] != M)
            throw std::invalid_argument{"Mismatching shapes of matrices in multiplication."};

        Array<T> result = zeros<T>(std::vector<luint>{N, K});
        T* C = result.vals.data();

        #pragma omp parallel for
        for (luint i = 0; i < N; i++)
        {
            T* c_row = C + i * K;
            std::vector<T> corr(K, T(0.));

            for (luint k = 0; k < M; k++)
            {
                T a_ki = A[k * N + i];
                if constexpr (std::is_same_v<T, complexf> ||
                              std::is_same_v<T, complexd> ||
                              std::is_same_v<T, complexdd>)
                    a_ki = std::conj(a_ki);

                const T* b_row = B + k * K;
                for (luint j = 0; j < K; j++)
                {
                    T y = a_ki * b_row[j] - corr[j];
                    T t = c_row[j] + y;
                    corr[j] = (t - c_row[j]) - y;
                    c_row[j] = t;
                }
            }
        }
        return result;
    }
    else
    {
        // A is (M x K_a), B is (K_a x N), result = A * B is (M x N)
        const luint M = shape[0];
        const luint K_a = shape[1];
        const luint N = arg.shape[1];
        if (arg.shape[0] != K_a)
            throw std::invalid_argument{"Mismatching shapes of matrices in multiplication."};

        Array<T> result = zeros<T>(std::vector<luint>{M, N});
        T* C = result.vals.data();

        #pragma omp parallel for
        for (luint i = 0; i < M; i++)
        {
            T* c_row = C + i * N;
            const T* a_row = A + i * K_a;

            for (luint k = 0; k < K_a; k++)
            {
                const T a_ik = a_row[k];
                const T* b_row = B + k * N;
                for (luint j = 0; j < N; j++)
                {
                    c_row[j] += a_ik * b_row[j];
                }
            }
        }
        return result;
    }
}
GALLITE_NO_FASTMATH_END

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


template <typename T, typename U>
Array<T> staticCastInto(const Array<U>& arg)
{
    Array<T> recast_array(arg.shape);
    std::transform(arg.begin(), arg.end(), recast_array.vals.begin(), [](U arg){return static_cast<T> (arg);});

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
    std::transform(arg.begin(), arg.end(), res.vals.begin(), func);

    return res;
}

template <typename T> 
Array<T> default_constructor(const std::vector<luint> shape, T value)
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
Array<T> zeros(const luint shape)
{
    return default_constructor(std::vector<luint>(1, shape), static_cast <T> (0.));
}

template <typename T> 
Array<T> zeros(const std::vector<luint> shape)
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
    if (like.shape.size() != 2 || like.shape.at(0) != like.shape.at(1))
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
        // std::cout << "is_close fails at case 1: different dims: " << a.ndim << " vs " << b.ndim << '\n';
        return false;
    }
    
    for (uint dim_idx = 0; dim_idx < a.shape.size(); dim_idx++)
    {
        if (a.shape.at(dim_idx) != b.shape.at(dim_idx))
        {
            // std::cout << "is_close fails at case 2: different shapes: " << a.shape.at(dim_idx) << " vs " << b.shape.at(dim_idx) << '\n';
            return false;
        }        
    }

    for (uint internal_idx = 0; internal_idx < a.vals.size(); internal_idx++)
    {
        if (std::abs(a.vals.at(internal_idx) - b.vals.at(internal_idx)) > abs_eps)
        {
            // std::cout << "is_close fails at case 3: different values at " << internal_idx << " : " << a.vals.at(internal_idx) << " vs " << b.vals.at(internal_idx) << '\n';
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
    if (matrix.shape.size() != 2)
    {
        throw std::invalid_argument{"Only 2D-array can be passed as arg to matrix-matrix mult."};
    }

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
                if constexpr(std::is_same_v<T, complexf> ||
                             std::is_same_v<T, complexd> ||
                             std::is_same_v<T, complexdd>)                               
                    sum += std::conj(matrix.at(std::make_tuple(k, i))) * vector.at(k);
                else
                    sum += matrix.at(std::make_tuple(k, i)) * vector.at(k);

            }    
            result.at(i) = sum;
        }
    }
    else
    {
        result = zeros<T>(matrix.shape[0]);        
        if (matrix.shape[1] != vector.size())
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

template <typename T>
real_type_t<T> norm2(const Array<T> vec, bool squared) // = false
{
    Array<real_type_t<T>> elems = zeros<real_type_t<T>>(vec.size());
    for (luint idx = 0; idx < vec.size(); idx++)
    {
        if constexpr(std::is_same_v<T, complexf> || 
                    std::is_same_v<T, complexd> ||
                    std::is_same_v<T, complexdd>)
            elems.at(idx) = std::real(vec.vals[idx] * std::conj(vec.vals[idx]));
        else
            elems.at(idx) = vec.vals[idx] * vec.vals[idx];
    }

    real_type_t<T> normval = elems.sum();
    if (!squared)
        normval = std::sqrt(normval);

    return normval;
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
    default_constructor<float>(const std::vector<luint> shape, float value);

template Array<double> 
    default_constructor<double>(const std::vector<luint> shape, double value);

template Array<long double> 
    default_constructor<long double>(const std::vector<luint> shape, long double value);

template Array<complexf> 
    default_constructor<complexf>(const std::vector<luint> shape, complexf value);

template Array<complexd> 
    default_constructor<complexd>(const std::vector<luint> shape, complexd value);

template Array<complexdd> 
    default_constructor<complexdd>(const std::vector<luint> shape, complexdd value);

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

template Array<float> zeros<float>(const luint shape);

template Array<double> zeros<double>(const luint shape);

template Array<long double> zeros<long double>(const luint shape);

template Array<complexf> zeros<complexf>(const luint shape);

template Array<complexd> zeros<complexd>(const luint shape);

template Array<complexdd> zeros<complexdd>(const luint shape);

// zeros from vector

template Array<float> zeros<float>(const std::vector<luint> shape);

template Array<double> zeros<double>(const std::vector<luint> shape);

template Array<long double> zeros<long double>(const std::vector<luint> shape);

template Array<complexf> zeros<complexf>(const std::vector<luint> shape);

template Array<complexd> zeros<complexd>(const std::vector<luint> shape);

template Array<complexdd> zeros<complexdd>(const std::vector<luint> shape);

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

// norm

template float norm2(const Array<float> vec, bool squared); // = false

template double norm2(const Array<double> vec, bool squared); // = false

template long double norm2(const Array<long double> vec, bool squared); // = false

template float norm2(const Array<complexf> vec, bool squared); // = false

template double norm2(const Array<complexd> vec, bool squared); // = false

template long double norm2(const Array<complexdd> vec, bool squared); // = false

} // namespace gallite::array