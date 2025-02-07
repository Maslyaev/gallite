#include <cstdlib>
#include <functional>
#include <math.h>
#include <complex>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

namespace gallite::basisfunc{

constexpr double PI = 3.14159265358979323846;
constexpr double E = 2.71828182845904523536;
constexpr std::complex<double> I1(0., 1.);

template <typename T> 
T heaviside(T arg)
{
    if (arg < static_cast <T>(0)){
        return static_cast <T>(0);
    }
    else {
        return static_cast <T>(1);
    };
}


template <typename T>
struct AbstractFunction{
    virtual T operator()(T arg) = 0;
    virtual diff() = 0;
};


template <typename T>
Harmonic<T> operator*(Harmonic<T> left, Harmonic<T> right){
    std::function<T(T)> new_coeff = [cleft = left.intrinsic_coeff, cright = right.intrinsic_coeff](T arg){
        return cleft(arg) * cright(arg)};
    return Harmonic<T>{left.freq + right.freq, new_coeff};
}


// // Rework all coeffs to have double types
// template <typename T>
// struct ProductFunc : public AbstractFunction{
//     std::function<T(T)> intrinsic_coeff;
//     AbstractFunction<T> left;
//     AbstractFunction<T> right;

//     std::function<T(T)> callable;    

//     ProductFunc(AbstractFunction<T> left, AbstractFunction<T> right) 
//     : left(left), right(right)
//     {
//         intrinsic_coeff = [cleft = this->left.intrinsic_coeff, cright = this->right.intrinsic_coeff](T arg){
//             return cleft(arg) * cright(arg)};
//         left.intrinsic_coeff = [=](T arg){return static_cast <T> (1.)};
//         right.intrinsic_coeff = [=](T arg){return static_cast <T> (1.)};

//         std::function<T(T)> callable = [left, right, intrinsic_coeff](T arg)
//         {
//             return intrinsic_coeff(arg) * left(arg) * right(arg);
//         };    
//     }

//     T operator()(T arg) const
//     {
//         return callable(arg);
//     }

//     // std::tuple<std::function<T(T)>, ProductFunc<T>, ProductFunc<T>> diff() const
//     // {
//     //     return 
//     // }

// };


template <typename T>
Monomial<T>::Monomial(int power, std::function<T(T)> intrinsic_coeff = [](T arg){return static_cast <T> (1.);},
                      std::function<T(T)> on_arg = [=](T arg){return arg}) // AbstractFunction -> std::function<T(T)>
: power(power), intrinsic_coeff(intrinsic_coeff), on_arg(on_arg)
{
    // example of an on_arg function is [t_0](T arg){return arg - t_0}
    // that is the linear function with slope = 1., thus its derivative is 1.
    callable = [power = this->power, func = this->on_arg](T arg)
    {
        return intrinsic_coeff(arg) * std::power(func(arg), power);
    };
}

template <typename T>
T Monomial<T>::operator()(T arg) const
{
    return callable(arg);
}

template <typename T>
Monomial<T> Monomial<T>::diff() const
{
    // Modify to return linear func if order is 1 and lower 
    if (power >= 1)
    {
        std::function<T(T)> new_intrinsic_coeff = [pow = this->power, prev_coeff = this->intrinsic_coeff](T arg)
        {
            return pow * prev_coeff(arg);
        };

        return Monomial<T>(power - 1, new_intrinsic_coeff, on_arg);
    }
    else
    {
        std::function<T(T)> new_intrinsic_coeff = [=](T arg){ return 0; };

        return Monomial<T>(0, new_intrinsic_coeff, on_arg);
    }
}


template <typename T>
Harmonic<T>::Harmonic(T freq, std::function<T(T)> intrinsic_coeff  = [](T arg){return static_cast<T> (1.)})
: freq(freq), intrinsic_coeff(intrinsic_coeff)
{
    exponent = I1 * 2 * PI * freq;
}

template <typename T>
T Harmonic<T>::operator()(T arg) const
{
    return intrinsic_coeff(arg) * std::exp(exponent * arg);
}

    // std::tuple<std::function<T(T)>, T> split_exp_coeff() const
    // {
    //     return {intrinsic_coeff, exponent};
    // }


template <typename T>
T Harmonic<T>::operator()(T arg) const
{
    return intrinsic_coeff(arg) * std::exp(exponent * arg);
}

template <typename T>
Harmonic<T> Harmonic<T>::diff() const
{
    std::function<T(T)> new_intrinsic_coeff = [exp = this->exponent, prev_coeff = this->intrinsic_coeff](T arg)
    {
        return exp * prev_coeff(arg);
    };
    return Harmonic<T>(freq, new_intrinsic_coeff);        
}

// template <typename T>
// virtual void BasisFunction<T>::setParameters(std::vector<T> A) = 0;

// template <typename T>
// virtual std::function<T(T)> BasisFunction<T>::createCallable() = 0;

// template <typename T>
// virtual std::complex<T> BasisFunction<T>::getMultipliers(std::complex<T> arg, int idx) = 0;

// template <typename T>
// virtual std::complex<T> BasisFunction<T>::operator()(T arg) = 0;

// template <typename T>
// virtual array::Array<std::complex<T>> BasisFunction<T>::operator()(array::Array<T> arg) = 0;

// template <typename T>
// virtual array::Array<std::complex<T>> BasisFunction<T>::grad(T arg) = 0;

// template <typename T>
// virtual array::Array<std::function<std::complex<T>(std::complex<T>)>> BasisFunction<T>::pgrad(T arg, bool full=false) = 0;

// template <typename T>
// virtual BasisFunction<T> BasisFunction<T>::operator+(BasisFunction<T>& other) = 0;


}