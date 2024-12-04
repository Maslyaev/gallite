#include <cstdlib>
#include <cstddef>
#include <stdexcept>
#include <initializer_list>
#include <vector>
#include <functional>
#include <numeric>       

namespace gallite::array
{

template <typename T> 
Array<double> operator+ (double a, Array<T> b){
    return b + a;
}

template <typename T> 
Array<double> operator* (double a, Array<T> b){
    return b * a;
}

template <typename T> 
class Array{
    std::size_t dsize;
    int _size;

    public:

    int dim = 1;
    std::vector<int> shape;
    std::vector<T> vals; // Rewrite as array or even as a dynamical array (154)?

    Array(std::vector<int> shape) : shape(shape)
    {
        if (shape.size() != 1){
            throw std::runtime_error('Expected a single integer for an array size.')
        }
        int size = std::reduce(shape.begin(), shape.end());
    }

    int size(){
        return _size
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

    void from_vector(std::vector<double> input){
        if (input.size() != this.size()){
            throw std::runtime_error("Mismatching shape of the array");
        }
        vals = input;
    }

    std::vector<T> to_vector(){
        return vals;
    }

    Array<T> apply(std::function<T(T)> func){
        // Apply function, passed as **func**, to all elements of the array.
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
};

template <typename T> 
struct Array{ // Edit naming
    int dim = 2;
    std::vector<int> shape;
    int size;
    std::size_t dsize;
    std::vector<std::vector<T>> vals;

    Array(std::vector<int> shape) : shape(shape)
    {
        if (shape.size() != 2){
            throw std::runtime_error('2D-array shall be initialized by num of rows and columns')
        }
        int size = std::reduce(shape.begin(), shape.end());
    }

    void from_zeros(){
        std::vector<std::vector<T>> vals(shape[0], std::vector<T>(shape[1], static_cast <T> (0)));
    }

    void from_ones(){
        std::vector<std::vector<T>> vals(shape[0], std::vector<T>(shape[1], static_cast <T> (1)));
    }

    void full(T fill_value){
        std::vector<std::vector<T>> vals(shape[0], std::vector<T>(shape[1], fill_value));
    }

    void from_initializer(std::initializer_list<std::initializer_list<T>> input){
        // Add initialization of vector of vals
    }

    vold from_vector(std::vector<std::vector<T>> input){
        if (input.size() != size){
            throw std::runtime_error("Mismatching shape of the array");
        }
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

    }

    // public 
    // Array(std::initializer_list<std::initializer_list<T>>)
    // {
    //     throw std::runtime_error{"Only single dimensional arrays are implemented."};
    // } 
};



} // namespace gallite::array