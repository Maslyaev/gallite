#include <cstdlib>
#include <functional>
#include <math.h>
#include <complex>
#include <type_traits>

#include "array/array.hpp"
#include "basisfunc/basis.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite::basisfunc{

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

template <typename T> 
T heaviside(T arg)
{
    if constexpr (std::is_same<T, complexf>::value || std::is_same<T, complexd>::value || std::is_same<T, complexdd>::value)
        return cvheaviside(arg);
    else if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value || std::is_same<T, long double>::value)
        return rvheaviside(arg);
    else
        return static_cast<T> (0.);
}

template <typename T> 
T rvheaviside(T arg)
{
    if (arg < static_cast<T>(0.))
    {
        return static_cast <T>(0.);
    }
    else
    {
        return static_cast <T>(1.);
    };          
}

template <typename T> 
std::complex<T> cvheaviside(std::complex<T> arg)
{
    if (arg.real() < static_cast<T>(0.))
    {
        return static_cast <std::complex<T>>(0.);
    }
    else
    {
        return static_cast <std::complex<T>>(1.);
    };
}


template <typename T, typename G>
Harmonic<T, G> operator*(Harmonic<T, G> left, Harmonic<T, G> right)
{
    std::function<T(G)> new_coeff = [cleft = left.intrinsic_coeff, cright = right.intrinsic_coeff](G arg)
                                    {return cleft(arg) * cright(arg);};
    return Harmonic<T, G>(left.freq + right.freq, new_coeff); // Fixed: change from curly brackets init
}

template <typename T, typename G>
Monomial<T, G>::Monomial(int power, std::function<T(G)> intrinsic_coeff, std::function<G(G)> on_arg)
: power(power), intrinsic_coeff(intrinsic_coeff), on_arg(on_arg)
{
    // example of an on_arg function is [t_0](T arg){return arg - t_0}
    // that is the linear function with slope = 1., thus its derivative is 1.
    callable = [intrinsic_coeff, power = this->power, func = this->on_arg](G arg)
    {
        return intrinsic_coeff(arg) * std::pow(static_cast<T>(func(arg)), power);
    };
}

template <typename T, typename G>
T Monomial<T, G>::operator()(G arg) const
{
    return callable(arg);
}

template <typename T, typename G>
Monomial<T, G> Monomial<T, G>::diff() const
{
    // Modify to return linear func if order is 1 and lower 
    if (power >= 1)
    {
        std::function<T(G)> new_intrinsic_coeff = std::function<T(G)>([pow = this->power, prev_coeff = this->intrinsic_coeff]
                                                                       (G arg)
                                                                       {
                                                                           return static_cast<T>(pow) * prev_coeff(arg);
                                                                       });

        return Monomial<T, G>(power - 1, new_intrinsic_coeff, on_arg);
    }
    else
    {
        std::function<T(G)> new_intrinsic_coeff = [](G arg){return 0;};
        return Monomial<T, G>(0, new_intrinsic_coeff, on_arg);
    }
}

template <typename T, typename G>
Harmonic<T, G>::Harmonic(G freq, std::function<T(G)> intrinsic_coeff)
: freq(freq), intrinsic_coeff(intrinsic_coeff)
{
        T I1(0., 1.);    
    // if (std::is_floating_point<T>::value)
    //     exponent = T(2.) * getPI<T>() * freq; // TODO: rework logic of real-valued coefficients
    // else
        exponent = I1 * T(freq); // * T(2.) * getPI<T>() * 
}

template <typename T, typename G>
T Harmonic<T, G>::operator()(G arg) const
{
    return intrinsic_coeff(arg) * std::exp(exponent * arg);
}


template <typename T, typename G>
Harmonic<T, G> Harmonic<T, G>::diff() const
{
    std::function<T(G)> new_intrinsic_coeff = std::function<T(G)>([exp = this->exponent, prev_coeff = this->intrinsic_coeff]
                                                                  (G arg)
                                                                  {return exp * prev_coeff(arg);});
    return Harmonic<T, G>(freq, new_intrinsic_coeff);        
}

// Explicit instantiation for functions

// Heaviside

template float heaviside(float arg);
template float rvheaviside(float arg);

template double heaviside(double arg);
template double rvheaviside(double arg);

template long double heaviside(long double arg);
template long double rvheaviside(long double arg);

template complexf heaviside(complexf arg);
template complexf cvheaviside(complexf arg);

template complexd heaviside(complexd arg);
template complexd cvheaviside(complexd arg);

template complexdd heaviside(complexdd arg);
template complexdd cvheaviside(complexdd arg);

// getPI

template float getPI();

template double getPI();

template long double getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

// Explicit declaration for classes

// Monomial function

// template struct Monomial<float, float>;

// template struct Monomial<double, double>;

// template struct Monomial<long double, long double>;

template struct Monomial<complexf, float>;

template struct Monomial<complexf, complexf>;

template struct Monomial<complexd, double>;

template struct Monomial<complexd, complexd>;

template struct Monomial<complexdd, long double>;

template struct Monomial<complexdd, complexdd>;

// Harmonic function

// template struct Harmonic<float>;

// template struct Harmonic<double>;

// template struct Harmonic<long double>;

template struct Harmonic<complexf, float>;

template struct Harmonic<complexf, complexf>;

template struct Harmonic<complexd, double>;

template struct Harmonic<complexd, complexd>;

template struct Harmonic<complexdd, long double>;

template struct Harmonic<complexdd, complexdd>;

// Basis ifunction function

template struct BasisFunction<float>;

template struct BasisFunction<double>;

template struct BasisFunction<long double>;

template struct BasisFunction<complexf>;

template struct BasisFunction<complexd>;

template struct BasisFunction<complexdd>;

}