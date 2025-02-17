#include <cstdlib>
#include <functional>
#include <math.h>
#include <complex>

#include "array/array.hpp"
#include "basisfunc/basis.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexl
#define complexl std::complex<long>
#endif

#ifndef complexll
#define complexll std::complex<long long>
#endif

namespace gallite::basisfunc{

constexpr long long PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

constexpr std::complex<double> I1(0., 1.);

template <typename T> 
T heaviside(T arg)
{
    if (arg < static_cast <T>(0))
    {
        return static_cast <T>(0);
    }
    else
    {
        return static_cast <T>(1);
    };
}

template <typename T>
Harmonic<T> operator*(Harmonic<T> left, Harmonic<T> right){
    std::function<T(T)> new_coeff = [cleft = left.intrinsic_coeff, cright = right.intrinsic_coeff](T arg)
                                    {return cleft(arg) * cright(arg);};
    return Harmonic<T>{left.freq + right.freq, new_coeff};
}

template <typename T>
Monomial<T>::Monomial(int power, std::function<T(T)> intrinsic_coeff, std::function<T(T)> on_arg)
: power(power), intrinsic_coeff(intrinsic_coeff), on_arg(on_arg)
{
    // example of an on_arg function is [t_0](T arg){return arg - t_0}
    // that is the linear function with slope = 1., thus its derivative is 1.
    callable = [intrinsic_coeff, power = this->power, func = this->on_arg](T arg)
    {
        return intrinsic_coeff(arg) * std::pow(func(arg), power);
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
Harmonic<T>::Harmonic(T freq, std::function<T(T)> intrinsic_coeff)
: freq(freq), intrinsic_coeff(intrinsic_coeff)
{
    exponent = I1 * T(2.) * getPI<T>() * freq;
}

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

// Explicit declaration for functions

// Heaviside

template double heaviside(double arg);

template long heaviside(long arg);

template long long heaviside(long long arg);

template complexd heaviside(complexd arg);

template complexl heaviside(complexl arg);

template complexll heaviside(complexll arg);

// getPI

template double getPI();

template long getPI();

template long long getPI();

template complexd getPI();

template complexl getPI();

template complexll getPI();

// Explicit declaration for classes

// Monomial function

template struct Monomial<double>;

template struct Monomial<long>;

template struct Monomial<long long>;

template struct Monomial<complexd>;

template struct Monomial<complexl>;

template struct Monomial<complexll>;

// Harmonic function

template struct Harmonic<double>;

template struct Harmonic<long>;

template struct Harmonic<long long>;

template struct Harmonic<complexd>;

template struct Harmonic<complexl>;

template struct Harmonic<complexll>;

// Basis ifunction function

template struct BasisFunction<double>;

template struct BasisFunction<long>;

template struct BasisFunction<long long>;

template struct BasisFunction<complexd>;

template struct BasisFunction<complexl>;

template struct BasisFunction<complexll>;

}