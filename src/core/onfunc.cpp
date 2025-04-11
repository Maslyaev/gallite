#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>

#include "core/onfunc.hpp"
// #include "core/pythontools.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite::onfunc
{

// TODO: implement methods, similar to BasicFuncOnFunc, but for TorchFuncOnFunc

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc()
{}

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, 
                                       std::function<T(std::vector<T>)> func,
                                       std::vector<std::function<T(std::vector<T>)>> dfuncs,
                                       bool is_identity)
: vars(vars), func(func), dfuncs(dfuncs), deriv_ord(deriv_orders), is_identity(is_identity)
{
    if (vars.size() != deriv_orders.size() || deriv_orders.size() != dfunc.size())
        throw std::invalid_argument("Detected mismatch between derivative orders, variables and passed derivatives.");
    
}

// template <typename T, typename G>
// void BasicFuncOnFunc<T, G>::setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series)
// {
//     this->series = series;
// }

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::operator()(std::vector<T> arg) const
{
    if (arg.size() != vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg); // Introduce the logic of parsing arguments as a vector into the Factor class
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::getDeriv(std::vector<T> arg, char var, int param_num) const
{

    std::vector<T> res(0.);
    for (int var_idx = 0; var_idx < vars.size(); var_idx++)
    {
        if (vars.at(var_idx) != var)
            continue;
        
        // std::tuple<std::function<T(G)>, T, int> fpart = (*series).at(vars.at(var_idx)).getFactor(param_num,
        //                                                                                          deriv_ord.at(var_idx));
        deriv_val += std::get<0>(fpart)(arg) * static_cast<T>(std::exp(std::get<1>(fpart) * arg)) *
                     std::exp(std::get<1>(fpart) * static_cast<T>(arg)) * series->at(param_num)(arg) *
                     dfuncs.at(var_idx)(arg);
    }

    return deriv_val;
}

template<typename T, typename G>
BasicFuncOnFunc<T, G> identityMap(std::vector<char> vars, std::vector<int> deriv_orders)
{
    if (vars.size() != deriv_orders.size())
        throw std::invalid_argument("Arguments indep functions and derivative orders must match in length.");

    std::function<T(T)> identity = std::function<T(T)>([](T arg){return static_cast <T> (arg);});
    std::function<T(T)> zero = std::function<T(T)>([](T arg){return T(0.);});
    return BasicFuncOnFunc<T, G>(vars, deriv_orders, identity, 
                                 std::vector<std::function<T(T)>>(vars.size()), true);
}

// Explicit instantations

// AbstractFuncOnFunc

template class AbstractFuncOnFunc<float, float>;

template class AbstractFuncOnFunc<complexf, float>;

template class AbstractFuncOnFunc<complexf, complexf>;

template class AbstractFuncOnFunc<double, double>;

template class AbstractFuncOnFunc<complexd, double>;

template class AbstractFuncOnFunc<complexd, complexd>;

template class AbstractFuncOnFunc<long double, long double>;

template class AbstractFuncOnFunc<complexdd, long double>;

template class AbstractFuncOnFunc<complexdd, complexdd>;

// BasicFuncOnFunc

template class BasicFuncOnFunc<float, float>;

template class BasicFuncOnFunc<complexf, float>;

template class BasicFuncOnFunc<complexf, complexf>;

template class BasicFuncOnFunc<double, double>;

template class BasicFuncOnFunc<complexd, double>;

template class BasicFuncOnFunc<complexd, complexd>;

template class BasicFuncOnFunc<long double, long double>;

template class BasicFuncOnFunc<complexdd, long double>;

template class BasicFuncOnFunc<complexdd, complexdd>;

}