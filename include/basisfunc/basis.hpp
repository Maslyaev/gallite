#pragma once

#include <cstdlib>
#include <functional>
#include <math.h>
#include <complex>

#include "array/array.hpp"

typedef long int lint;
typedef unsigned int uint;

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

namespace gallite::basisfunc{

template <typename T>
T getPI();

template <typename T> 
T heaviside(T arg);

template <typename T> 
T rvheaviside(T arg);

template <typename T> 
std::complex<T> cvheaviside(std::complex<T> arg);

// template <typename T> // , int order
// struct AbstractFunction{
//     // virtual T operator()(T arg) = 0;
//     // virtual diff() = 0;
// };

template <typename T, typename G>
struct Monomial{ // : public AbstractFunction
    uint power;
    std::function<T(G)> intrinsic_coeff;
    std::function<T(G, luint)> callable;
    std::function<G(G)> on_arg;


    Monomial(uint power, 
             std::function<T(G)> intrinsic_coeff = std::function([](G arg){UNUSED(arg); return static_cast <T> (1.);}),
             std::function<G(G)> on_arg = std::function([](G arg){return arg;}));

    T operator()(G arg, uint d_ord = 0, int power = -1) const;

    T diff(G arg, uint d_ord = 0) const;
};


template <typename T, typename G>
struct Harmonic{ // : public AbstractFunction
    G freq;
    T exponent;
    std::function<T(G)> intrinsic_coeff;
    
    Harmonic(G freq, std::function<T(G)> intrinsic_coeff = std::function<T(G)>([](G arg){UNUSED(arg); return static_cast<T> (1.);}));

    T operator()(G arg, uint d_ord = 0) const;
};

template <typename T, typename G>
Harmonic<T, G> operator*(Harmonic<T, G> left, Harmonic<T, G> right);

template <typename T, typename G>
struct TermExpEvalPart
{
    // A simple container for representation of terms in form of a_1(t) * exp(i a_2 t) * t ** (a_3) 
    // std::tuple<std::vector<std::function<T(G)>>, T, int>* eval_components;
    std::tuple<std::vector<std::function<T(G)>>, T, uint> eval_components;
    std::function<T(G)> term_eval_func;
 
    TermExpEvalPart();

    TermExpEvalPart(std::tuple<std::vector<std::function<T(G)>>, T, uint> eval_components);

    void createEval();

    T operator()(G arg) const;

    std::function<T(G)> getEvalFunc() const;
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