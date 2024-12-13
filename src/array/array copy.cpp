#include <cstdlib>
#include <cstddef>
#include <stdexcept>
#include <initializer_list>
#include <vector>
#include <tuple>
#include <functional>
#include <numeric>

namespace gallite::array
{

template <typename T> 
Array<T> operator+ (T a, Array<T>& b){
    return b + a;
}

template <typename T> 
Array<T> operator* (T a, Array<T>& b){
    return b * a;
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

    class iterator : public std::iterator{
                                          std::forward_iterator_tag,
                                          // implement iterator
                                         }

    int dim = 1;
    std::vector<int> shape;
    std::vector<T> vals; // Rewrite as array or even as a dynamical array (154)?

    Array(std::vector<int> shape) : shape(shape)
    {
        if (shape.size() != 1){
            throw std::runtime_error('Expected a single integer for an array size.')
        }
        _size = std::reduce(shape.begin(), shape.end());
        vals = {};
    }

    int size(){
        return _size;
    }

    void from_zeros(){
        vals = std::vector<T>(_size, static_cast <T> (0));
    }

    void from_ones(){
        vals = std::vector<T>(_size, static_cast <T> (1));
    }

    void full(T fill_value){
        vals = std::vector<T>(_size, fill_value);
    }

    void from_initializer(std::initializer_list<T> input){
        // Add initialization of vector of vals
    }

    void from_vector(std::vector<double>& input){
        if (input.size() != this.size()){
            throw std::runtime_error("Mismatching shape of the array");
        }
        vals = input;
    }

    std::vector<T> to_vector(){
        return vals;
    }

    void swap(int first, int second, int axis = 0){
        std::swap(vals.begin() + first, vals.begin() + second)
    }

    T sum(){
        return std::reduce(vals);
    }

    Array<T> apply(std::function<T(T)> func){
        // Apply function, passed as **func**, to all elements of the array.
        // Rewrite to transform for better map-reduce matching
        Array result{shape};
        result.from_vector(vals);

        for (int idx = 0; idx < shape[0]; idx++)
        {
            result.vals[idx] = func(vals[idx]);
        }

        return result;
    }

    double vvprod(Array<T>& arg){
        // Scalar vector product, takes two vectors as args, and returns scalar.
        if (arg.shape.size > 1)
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
        if (arg.shape.size > 1)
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
            result.vals[idx] *= std::power(result.vals[idx], exp);
        }
        return result;
    }

    Array<T> operator+(Array<T>& arg){
        if (arg.shape.size > 1)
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

    T &operator[](int index){
        return vals.at(index);
    }

    Array<T> &operator[](std::tuple<int, int, int> indexes){
        int slice_size = static_cast <int> (std::ceil((indexes[1] - indexes[0])/indexes[2]));
        Array res{slice_size};
        if (indexes[2] == 1) 
            res.from_vector(vals[vals.begin() + indexes[0], vals.begin() + indexes[1]]); //indexes[0] +
        else
            std::vector<T> res_vals;
            res_vals.reserve(slice_size);
            for (int idx = indexes[0]; idx < indexes[1]; idx + indexes[2]){
                res_vals.push_back(vals.at[idx]);
            }
            res_vals.shrink_to_fit();
        return res;
    }

    void append(Array& arg){
        shape[0] += arg.shape.at(0);
        _size += arg._size;
        vals.insert(vals.end(), arg.begin(), arg.end());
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

    Array<T> mmprod(Array<T> arg){
        // To improve the performance over the naive approach e.g. Winogradow
        if (arg.shape.size != 2)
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

    Array<T> mvprod(Array<T> arg){
        Array<T> result{shape}
        // To implement
    }

    T &operator[](std::tuple<int, int> index){
        return vals.at(index[0]).at(index[1]);
    }

    Array<T> &operator[](std::tuple<std::tuple<int, int>, std::tuple<int, int>> indexes){
        // modifiy accordingly
        Array res{std::tuple(indexes[0][1] - indexes[0][0], indexes[1][1] - indexes[1][0])};
        // res.from_vector(vals[vals.begin() + indexes[0], vals.begin() + indexes[0] + indexes[1]]);
        // res_vector = e
        res.from_vector(vals);
        return res;
    }



    // public 
    // Array(std::initializer_list<std::initializer_list<T>>)
    // {
    //     throw std::runtime_error{"Only single dimensional arrays are implemented."};
    // } 
};



} // namespace gallite::array