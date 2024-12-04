#pragma once

#include <cstdlib>
#include <Python.h>
#include <stdexcept>
#include <complex>
#include <functional>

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
    //     :order{order}, dim{dim}{ // add domain definition?
    // }

    T operator()(T args){

        // if (args.ndim > 1)
        // {
        //     throw std::runtime_error{"Only single dimensional arrays are implemented."}
        // }
        // return: function value at the arg. with type of std::complex (or real value of float?)
        //  
    }

    void operator()(array::Array<T> args){

        // if (args.ndim > 1)
        // {
        //     throw std::runtime_error{"Only single dimensional arrays are implemented."}
        // }
        // return: function value at the arg. with type of std::complex (or real value of float?)
        //  
    }
};
    
} // namespace gallite::basisfun