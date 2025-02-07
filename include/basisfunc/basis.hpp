#pragma once

#include <cstdlib>
#include <functional>
#include <math.h>
#include <complex>

#include <array/array.hpp>

namespace gallite::basisfunc{

template <typename T> 
T heaviside(T arg);

// template <typename T> // , int order
// struct AbstractFunction{
//     // virtual T operator()(T arg) = 0;
//     // virtual diff() = 0;
// };


template <typename T>
struct Monomial{ // : public AbstractFunction
    int power;
    std::function<T(T)> intrinsic_coeff;
    std::function<T(T)> callable;
    std::function<T(T)> on_arg;


    Monomial(int power, std::function<T(T)> intrinsic_coeff = [](T arg){return static_cast <T> (1.);},
             std::function<T(T)> on_arg = [](T arg){return arg;});

    T operator()(T arg) const;

    Monomial<T> diff() const;
};


template <typename T>
struct Harmonic{ // : public AbstractFunction
    T freq;
    T exponent;
    std::function<T(T)> intrinsic_coeff;
    
    Harmonic(T freq, std::function<T(T)> intrinsic_coeff = [](T arg){return static_cast<T> (1.);});

    std::tuple<std::function<T(T)>, T> split_exp() const;

    T operator()(T arg) const;

    Harmonic<T> diff() const;
};


template <typename T>
class BasisFunction{
    // Implemented for further framework development, actualization TBD.
    // Required logic should match CorrectedFourierSeries to-be-child class.
    public:

    virtual void setParameters(std::vector<T> A) = 0;

    virtual std::function<T(T)> create_callable() = 0;

    virtual T get_multipliers(T arg, int idx) = 0;

    virtual T operator()(T arg) = 0;
    
    virtual array::Array<T> operator()(array::Array<T> arg) = 0;

    virtual array::Array<T> grad(T arg) = 0;

    virtual array::Array<std::function<T(T)>> pgrad(T arg, bool full = false) = 0;

    virtual BasisFunction<T> operator+(BasisFunction<T>& other) = 0;
};

}