#include <cstdlib>
#include <cstddef>
#include <stdexcept>

#include <complex>
#include <initializer_list>
#include <vector>
#include <tuple>
#include <functional>
#include <numeric>

namespace gallite::array
{

// Play with references vs. objects

template <typename T> 
Array<T> default_constructor(std::vector<int> shape, T value){
    Array<T> arr(shape);
    arr.full(value);
    return arr;
}

template <typename T> 
Array<T> zeros(std::vector<int> shape){
    return default_constructor(shape, static_cast <T> (0.));
}

template <typename T> 
Array<T> zeros_like(Array<T> like){
    return default_constructor(like.shape, static_cast <T> (0.));
}

template <typename T> 
Array<T> ones(std::vector<int> shape){
    return default_constructor(shape, static_cast <T> (1.));
}

template <typename T> 
Array<T> ones_like(Array<T> like){
    return default_constructor(like.shape, static_cast <T> (1.));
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

template <typename T> 
class Array{
    std::size_t dsize;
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

    Array(int shape) : _size(shape)
    {
        ndim = 1;
        std::vector<int> shape{shape};
        vals.reserve(_size);
    }

    Array(std::vector<int> shape) : shape(shape)
    {
        ndim = shape.size();
        _size = std::reduce(shape.begin(), shape.end());
        vals.reserve(_size);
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

    int get_flat_idx(std::tuple<int, int> idx)
    {
        if (std::get<0>(idx) >= this->shape[0])
            throw std::runtime_error("Accessing element out of allocated range.");        
        
        if (std::get<1>(idx) >= this->shape[1])
            throw std::runtime_error("Accessing element out of allocated range.");        
        int flat_idx = std::get<1>(idx) + std::get<0>(idx) * this->shape[0];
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

    void swap(int first, int second, int axis = 0){
        std::swap(vals.begin() + first, vals.begin() + second);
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

    Array<T> operator+(T& arg){
        Array<T> result{shape};
        result.from_vector(vals);

        for (int idx = 0; idx < shape[0]; idx++)
        {
            result.vals[idx] += arg;
        }
        return result;
    }

    T at(int index){
        return vals.at(index);
    }

    T at(std::tuple<int, int> index){
        return vals.at(this->get_flat_idx(index));
    }

    Array<T> at(std::tuple<int, int, int> indexes){
        int slice_size = static_cast <int> (std::ceil((std::get<1>(indexes) - std::get<0>(indexes))/
                                                      std::get<2>(indexes)));
        Array<T> res{slice_size};
        if (std::get<2>(indexes) == 1)
        {
            res.from_vector(vals[vals.begin() + std::get<0>(indexes), vals.begin() + std::get<1>(indexes)]); //indexes[0] +
        }
        else
        {
            std::vector<T> res_vals = {}; 
            res_vals.reserve(slice_size);
            for (int idx = std::get<0>(indexes); idx < std::get<1>(indexes); idx + std::get<2>(indexes)){
                res_vals.push_back(vals.at[idx]);
            }
            res_vals.shrink_to_fit();
        }
        return res;
    }

    Array<T> at(std::tuple<std::tuple<int, int, int>, std::tuple<int, int, int>> indexes){
        // Insert logic
        int slice_size = static_cast <int> (std::ceil((std::get<1>(indexes) - std::get<0>(indexes))/
                                                      std::get<2>(indexes)));
        Array<T> res{slice_size};
        if (std::get<2>(indexes) == 1)
        {
            res.from_vector(vals[vals.begin() + std::get<0>(indexes), vals.begin() + std::get<1>(indexes)]); //indexes[0] +
        }
        else
        {
            std::vector<T> res_vals = {};
            res_vals.reserve(slice_size);
            for (int idx = std::get<0>(indexes); idx < std::get<1>(indexes); idx + std::get<2>(indexes)){
                res_vals.push_back(vals.at[idx]);
            }
            res_vals.shrink_to_fit();
        }
        return res;
    }

    void append(Array& arg){
        shape[0] += arg.shape.at(0);
        _size += arg._size;
        vals.insert(vals.end(), arg.begin(), arg.end());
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
                for(int k = 0; i < shape[1]; i++){
                    sum += this.vals[i][k] * arg.vals[k][j];
                }
                result.vals[i][j] = sum;
            }
        }
        return result;
    }
    
};

template <typename T> 
struct Array{ // Edit naming 
    std::size_t dsize;
    int _size;

    public:

    int dim = 2;
    std::vector<int> shape;
    std::vector<std::vector<T>> vals;

    Array(std::tuple<int, int> shape) : shape(shape)
    {
        if (shape.size() != 2){
            throw std::runtime_error('2D-array shall be initialized by num of rows and columns')
        }
        int size = std::reduce(shape.begin(), shape.end());
        std::vector<std::vector<T>> vals(size);
    }

    void push_back(T value){
        // check allocated array size vs current size
        vals.push_back(value);
    }

    void from_zeros(){
        // std::vector<std::vector<T>> vals(shape[0], std::vector<T>(shape[1], static_cast <T> (0)));
        std::fill(vals.begin(), vals.end(), 0);
    }

    void from_ones(){
        std::fill(vals.begin(), vals.end(), 1);
    }

    void full(T fill_value){
        std::fill(vals.begin(), vals.end(), fill_value);
    }

    void from_initializer(std::initializer_list<std::initializer_list<T>> input){
        // Add initialization of vector of vals
    }

    vold from_vector(std::vector<std::vector<T>> input){
        if (input.size() != size)
            throw std::runtime_error("Mismatching shape of the array");
        vals = input;
    }



    Array<T> mvprod(Array<T> arg){
        Array<T> result{shape}
        // To implement
    }

    // T &operator[](std::tuple<int, int> index){
    //     return vals.at(index[0]).at(index[1]);
    // }

    // Array<T> &operator[](std::tuple<std::tuple<int, int>, std::tuple<int, int>> indexes){
    //     // modifiy accordingly
    //     Array res{std::tuple(indexes[0][1] - indexes[0][0], indexes[1][1] - indexes[1][0])};
    //     // res.from_vector(vals[vals.begin() + indexes[0], vals.begin() + indexes[0] + indexes[1]]);
    //     // res_vector = e
    //     res.from_vector(vals);
    //     return res;



    // public 
    // Array(std::initializer_list<std::initializer_list<T>>)
    // {
    //     throw std::runtime_error{"Only single dimensional arrays are implemented."};
    // } 
};



} // namespace gallite::array