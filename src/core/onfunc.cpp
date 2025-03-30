#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>

#include "core/onfunc.hpp"
// #include "core/pythontools.hpp"

namespace gallite::onfunc
{

template <typename T, typename G, typename callable_type>
FuncOnFunc<T, G, callable_type>::FuncOnFunc()
{}

template <typename T, typename G, typename callable_type>
FuncOnFunc<T, G, callable_type>::FuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, callable_type func, 
                                            std::vector<callable_type> derivs,
                                            std::map<char, fourier::CorrectedFourierSeries<T, G>> *series)
: vars(vars), func(func), derivs(derivs), deriv_ord(deriv_orders), series(series)
{} // match variables with parameters

template <typename T, typename G, typename callable_type>
T FuncOnFunc<T, G, callable_type>::operator()(T arg)
{
    return func(arg);
}

template <typename T, typename G, typename callable_type>
T FuncOnFunc<T, G, callable_type>::get_deriv(T arg, int var_idx, int param_num)
{
    std::tuple<std::function<T(G)>, T, int> fpart = (*series).at(vars.at(var_idx)).getFactor(param_num, 
                                                                                             deriv_ord.at(var_idx)); 

    return std::get<0>(fpart)(arg) * static_cast<T>(std::exp(std::get<1>(fpart) * arg)) *
           static_cast<T>(std::exp(std::get<1>(std::get<1>(fpart) * arg))) * derivs.at(param_num)(arg);
}

}