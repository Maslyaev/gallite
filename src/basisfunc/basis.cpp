#include <cstdlib>
#include <functional>
#include <cmath>
#include <complex>
#include <numeric>
#include <type_traits>
#include <iostream>

#include "array/array.hpp"
#include "basisfunc/basis.hpp"

typedef unsigned int uint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;


// #ifndef complexf
// #define complexf std::complex<float>
// #endif

// #ifndef complexd
// #define complexd std::complex<double>
// #endif

// #ifndef complexdd
// #define complexdd std::complex<long double>
// #endif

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
Monomial<T, G>::Monomial(uint power, std::function<T(G)> intrinsic_coeff, std::function<G(G)> on_arg)
: power(power), intrinsic_coeff(intrinsic_coeff), on_arg(on_arg)
{
    // example of an on_arg function is [t_0](T arg){return arg - t_0}
    // that is the linear function with slope = 1., thus its derivative is constant and 1.
    callable = std::function<T(G, int)>([intrinsic_coeff, pow_from_base = this->power, func = this->on_arg]
                                        (G arg, int power = -1)
                                        {
                                            if (power == -1)
                                                power = static_cast<int>(pow_from_base);
                                            T cast_val = static_cast<T>(func(arg));

                                            return intrinsic_coeff(arg) * std::pow(cast_val, T(power));
                                        });
}

template <typename T, typename G>
T Monomial<T, G>::operator()(G arg, uint d_ord, int power) const
{
    if (d_ord == 0)
    {
        if (power == -1)
            power = static_cast<int>(this->power);
        T cast_val = static_cast<T>(this->on_arg(arg));
        T finval = intrinsic_coeff(arg) * std::pow(cast_val, T(power)); 

        return finval;  
    }
    else
    {
        return diff(arg, d_ord);
    }
}

template <typename T, typename G>
T Monomial<T, G>::diff(G arg, uint d_ord) const
{
    // Modify to return linear func if order is 1 and lower 
    if (power >= d_ord)
    {
        int from_powers(1.);
        for (uint ord_f = power; ord_f > power - d_ord; ord_f--)
            from_powers *= ord_f;
        
        return T(from_powers) * this->operator()(arg, 0, static_cast<int>(power - d_ord));
    }
    else
    {
        return T(0.);
    }
}


template <typename T, typename G>
Harmonic<T, G>::Harmonic(G freq, std::function<T(G)> intrinsic_coeff)
: freq(freq), intrinsic_coeff(intrinsic_coeff)
{
        exponent = T(0., 1.) * T(freq); 
}

template <typename T, typename G>
T Harmonic<T, G>::operator()(G arg, uint d_ord) const
{
    if (d_ord == 0)
        return intrinsic_coeff(arg) * std::exp(exponent * arg);
    else
        return std::pow(exponent, T(d_ord)) * intrinsic_coeff(arg) * std::exp(exponent * arg);
}

template <typename T, typename G>
TermExpEvalPart<T, G>::TermExpEvalPart(){} //  : eval_components(nullptr) 

template <typename T, typename G>
TermExpEvalPart<T, G>::TermExpEvalPart(std::tuple<std::vector<std::function<T(G)>>, T, uint> eval_components)
: eval_components(eval_components){}

template <typename T, typename G>
void TermExpEvalPart<T, G>::createEval()
{
    term_eval_func = std::function<T(G)>([eval_components = this->eval_components](G arg)
                                         {
                                            std::function<T(T, std::function<T(G)>)> 
                                                accfunc = std::function<T(T, std::function<T(G)>)>(
                                                    [arg](T accval, std::function<T(G)> next_func)
                                                    {return accval * next_func(arg);});
                                            T coeff_val = std::accumulate(std::get<0>(eval_components).begin(), 
                                                                          std::get<0>(eval_components).end(),
                                                                          T(1.), accfunc);


                                            T res = coeff_val * std::exp(std::get<1>(eval_components) * static_cast<T>(arg)) *
                                                static_cast<T>(std::pow(arg, G(std::get<2>(eval_components)))); 
                                            return res;
                                         });
}

template <typename T, typename G>
T TermExpEvalPart<T, G>::operator()(G arg) const
{
    return term_eval_func(arg);
}

template <typename T, typename G>
std::function<T(G)> TermExpEvalPart<T, G>::getEvalFunc() const
{
    return this->term_eval_func;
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

// TermExpEvalPart

template struct TermExpEvalPart<float, float>;

template struct TermExpEvalPart<complexf, float>;

template struct TermExpEvalPart<complexf, complexf>;

template struct TermExpEvalPart<double, double>;

template struct TermExpEvalPart<complexd, double>;

template struct TermExpEvalPart<complexd, complexd>;

template struct TermExpEvalPart<long double, long double>;

template struct TermExpEvalPart<complexdd, long double>;

template struct TermExpEvalPart<complexdd, complexdd>;

// Basis ifunction function

template struct BasisFunction<float>;

template struct BasisFunction<double>;

template struct BasisFunction<long double>;

template struct BasisFunction<complexf>;

template struct BasisFunction<complexd>;

template struct BasisFunction<complexdd>;

}