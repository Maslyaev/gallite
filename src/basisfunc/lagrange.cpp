#pragma once

#include <cstdlib>
// #include <Python.h>
#include <stdexcept>
#include <complex>
#include <functional>

#include <array/array.hpp>
// #include <basisfunc/basis.hpp>

namespace gallite::basisfun{
// Add parent abstract class of basis functions


template <typename T>
class LagrangePolynomial : BasisFunction {
    int order;
    int dim;
    std::vector<T> coeffs_denom;

    std::vector<T> interp_x;
    std::vector<T> interp_y;
    std::function<T(T)> callable_form;

    public:
    LagrangePolynomial(array::Array<T> x, array::Array<T> y) 
    : interp_x{x}, interp_y{y}
    {
        if (x.size() != y.size()){
            throw std::invalid_argument{"x and y must have same lengths."};
        }
        coeffs_denom.reserve(x.size());
        
        for (int idx = 0; idx < x.size(); idx++){
            T c = static_cast <T> (1);
            for (int p_idx = 0; p_idx < x.size(); p_idx++){
                if (p_idx != idx){
                    c = c*(x[idx] - x[p_idx]);
                }
            }
            coeffs_denom.pushback(static_cast <T> (1.) / c);
        }
        coeffs_denom.shrink_to_fit();
    
        callable_form = [this](T arg){
            T sum_val = static_cast <T> (0);
            for (int term_idx = 0; term_idx < this->interp_y.size(); term_idx++){
                T prod_val = this->interp_y[term_idx]/this->coeffs_denom[term_idx];
                for (int factor_idx = 0; factor_idx < this->interp_y.size(); factor_idx++){
                    if (factor_idx != term_idx){
                    prod_val = prod_val * (arg - this->interp_x[factor_idx]);
                    }
                }
                sum_val += prod_val;
            }
            return sum_val;
        }
    }

    T operator()(T arg){
        return callable_form(arg);
    }

    array::Array<T> operator()(array::Array<T> arg){
        return arg.apply(callable_form);
    }
}

}