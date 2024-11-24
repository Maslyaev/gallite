#include <cstdlib>
#include <Python.h>
#include <stdexcept>
#include <complex>

#include <array/array.hpp>
// #include <basisfunc/basis.hpp>

namespace gallite::basisfun{
// Add parent abstract class of basis functions

template <typename T> 
class FourierSeries : BasisFunction {
    int order;
    int dim;

    public:
    FourierSeries(int order, int dim) 
        :order{order}, dim{dim}{ // add domain definition?
    }

    void call(array::Array args){
        // if (args.ndim > 1)
        // {
        //     throw std::runtime_error{"Only single dimensional arrays are implemented."}
        // }
        // std::co
        // return 
    }

    // void ZulLul(int kekw) 
    // : throw std::runtime_error{"kekw, not working"};

};
    
} // namespace gallite::basisfun