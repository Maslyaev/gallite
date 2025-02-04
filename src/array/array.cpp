#include <cstdlib>
#include <cstddef>
#include <stdexcept>

#include <complex>
#include <initializer_list>
#include <vector>
#include <tuple>
#include <functional>
#include <numeric>

#define index2d std::tuple<int, int>
#define slice_1D std::tuple<int, int, int>
#define slice_2D std::tuple<std::tuple<int, int, int>, std::tuple<int, int, int>>


namespace gallite::array
{

constexpr std::complex<double> I1(0., 1.);
constexpr double PI = 3.14159265358979323846;

// Play with references vs. objects

template <typename T> // Play with pointers vs object in template & corresponding
class Array{
    // std::size_t dsize;
    int _size;

    public:
    int ndim;
    std::vector<int> shape;
    std::vector<T> vals; // Rewrite as array or even as a dynamical array (154)?
    
    using iterator = T*;
    iterator begin() {return vals.data();}
    iterator end() {return vals.data() + vals.size();}

    using const_iterator = T const*;
    const_iterator begin() const {return vals.data();}
    const_iterator end() const {return vals.data() + vals.size();}

    Array(){}

    Array(const Array<T>& other)
    : _size(_size), ndim(ndim), shape(shape), vals(vals) {} // dsize(dsize), 

    Array(int sh) 
    : _size(sh)
    {
        ndim = 1;
        shape = {sh,}; // todo: workaround
        if (sh != 0)
            vals = std::vector<T>(_size); // .reserve(_size);
    }

    Array(std::vector<int> sh) 
    : shape(sh)
    {
        ndim = sh.size();
        _size = std::reduce(sh.begin(), sh.end(), 1, std::multiplies<int>());
        if (_size != 0)
            vals = std::vector<T>(_size);
    }

    int size(){
        return _size;
    }

    int get_flat_idx(std::tuple<int> idx)
    {
        int flat_idx = std::get<0>(idx); // .get(0)
        if (flat_idx >= this->size())
            throw std::runtime_error("Accessing element out of allocated range.");
        return flat_idx;
    }

    int get_flat_idx(index2d idx)
    {
        if (std::get<0>(idx) >= this->shape[0])
            throw std::runtime_error("Accessing element out of allocated range.");        
        
        if (std::get<1>(idx) >= this->shape[1])
            throw std::runtime_error("Accessing element out of allocated range.");        
        int flat_idx = std::get<1>(idx) + std::get<0>(idx) * this->shape[0];
        std::cout << "flat idx " << flat_idx << '\n';    
        return flat_idx;
    }

    // Possibly, implement higher order array elements

    void full(T fill_value){
        vals = std::vector<T>(_size, fill_value);
    }

    void from_vector(std::vector<double>& input){
        // if (input.size() != this.shape) // input.size() != this.size() || 
        //     throw std::runtime_error("Mismatching shape of the array");
        vals = input;
    }

    std::vector<T> to_vector(){
        return vals;
    }

    Array<std::complex<T>> to_complex(){
        Array<std::complex<T>> complex_arr(this->shape);
        for (int internal_idx = 0; internal_idx < this->size; internal_idx++)
            complex_arr.vals[internal_idx] = static_cast <std::complex<T>> (this->vals[internal_idx]);

        return complex_arr;
    }

    // void swap(int first, int second, int axis = 0){
    //     std::iter_swap(vals.begin() + first, vals.begin() + second);
    // }

    void swap(int first, int second, int axis = 0){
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

    T sum(){
        return std::reduce(vals);
    }

    Array<T> apply(std::function<T(T)> func){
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

    double vvprod(Array<T>& arg){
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

    Array<T> operator-(){
        Array<T> result{shape};
        result.from_vector(vals);

        for (int idx = 0; idx < shape[0]; idx++)
        {
            result.vals[idx] *= -1;
        }

        return result;
    }

    Array<T> operator*(Array<T>& arg){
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

    Array<T> operator*(T& arg){
        Array<T> result{shape};
        result.from_vector(vals);

        for (int idx = 0; idx < shape[0]; idx++)
        {
            result.vals[idx] *= arg;
        }
        return result;
    }

    Array<T> power(int exp){
        Array<T> result{shape};
        result.from_vector(vals);

        for (int idx = 0; idx < shape[0]; idx++)
        {
            result.vals[idx] *= std::pow(result.vals[idx], exp);
        }
        return result;
    }

    Array<T> operator+(Array<T>& arg){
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

    Array<T>& operator+=(Array<T>& arg){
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

    Array<T> operator+(T& arg){
        Array<T> result{shape};
        result.from_vector(vals);

        for (int idx = 0; idx < shape[0]; idx++)
        {
            result.vals[idx] += arg;
        }
        return result;
    }

    Array<T>& operator+=(T& arg){
        for (int idx = 0; idx < shape[0]; idx++)
        {
            this->vals[idx] += arg;
        }
        return *this;   
    }

    T& at(int index)
    {
        return vals.at(index);
    }

    T at(int index) const 
    {
        return vals.at(index);
    }

    T& at(index2d index)
    {
        return vals.at(this->get_flat_idx(index));
    }

    T at(index2d index) const 
    {
        return vals.at(this->get_flat_idx(index));
    }    

    Array<T> get_slice(slice_1D indexes)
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

    void set_slice(slice_1D indexes, Array<T>& values)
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


    // Array<T>& at(slice_1D indexes){

    //     return 
    // }

    // Array<T> at(std::tuple<std::tuple<int, int, int>, std::tuple<int, int, int>> indexes){
    //     // Insert logic
    //     int slice_size = static_cast <int> (std::ceil((std::get<1>(indexes) - std::get<0>(indexes))/
    //                                                   std::get<2>(indexes)));
    //     Array<T> res{slice_size};
    //     if (std::get<2>(indexes) == 1)
    //     {
    //         res.from_vector(vals[vals.begin() + std::get<0>(indexes), vals.begin() + std::get<1>(indexes)]); //indexes[0] +
    //     }
    //     else
    //     {
    //         std::vector<T> res_vals = {};
    //         res_vals.reserve(slice_size);
    //         for (int idx = std::get<0>(indexes); idx < std::get<1>(indexes); idx + std::get<2>(indexes)){
    //             res_vals.push_back(vals.at[idx]);
    //         }
    //         res_vals.shrink_to_fit();
    //     }
    //     return res;
    // }

    void append(Array<T> arg){
        shape[0] += arg.shape.at(0);
        _size += arg._size;
        vals.insert(vals.end(), arg.begin(), arg.end());
    }

    void push_back(T elem){
        if (shape.size() == 0)
        {

        }
        if (shape.size() > 1)
            throw std::range_error{"Trying to push_back to an array of dim > 1"};

        _size += 1;    
        shape[0] += 1;
                 
        vals.push_back(elem);
    }

    Array<T> mmprod(Array<T> arg){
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

    std::vector<std::reference_wrapper<T>> getReferenceWrappers()
    {
        return refs(vals.begin(), vals.end());
    }
};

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
Array<T> operator+ (T a, Array<T>& b){
    return b + a;
}

template <typename T> 
Array<T> operator* (T a, Array<T>& b){
    return b * a;
}

template <typename T> 
Array<T> operator- (Array<T>& a, Array<T>& b){
    return a + (-b);
}

template <typename T> 
Array<T> operator- (T a, Array<T>& b){
    return (-b) + a;
}

template <typename T> 
Array<T> operator/ (Array<T>& a, Array<T>& b){
    return b + (-a);
}


} // namespace gallite::array