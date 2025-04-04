#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>

#include "core/onfunc.hpp"
// #include "core/pythontools.hpp"

namespace gallite::onfunc
{

// TODO: implement methods, similar to BasicFuncOnFunc, but for TorchFuncOnFunc

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc()
{}

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, 
                                       std::function<T(T)> func,
                                       std::vector<std::function<T(T)>> dfuncs,
                                       bool is_identity)
: vars(vars), func(func), dfuncs(dfuncs), deriv_ord(deriv_orders), is_identity(is_identity)
{}

template <typename T, typename G>
void BasicFuncOnFunc<T, G>::setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series)
{
    this->series = series;
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::operator()(T arg)
{
    return func(arg);
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::getDeriv(T arg, char var, int param_num)
{
    T deriv_val(0.);
    for (int var_idx = 0; var_idx < vars.size(); var_idx++)
    {
        if (vars.at(var_idx) != var)
            continue;
        
        std::tuple<std::function<T(G)>, T, int> fpart = (*series).at(vars.at(var_idx)).getFactor(param_num,
                                                                                                 deriv_ord.at(var_idx));
        deriv_val += std::get<0>(fpart)(arg) * static_cast<T>(std::exp(std::get<1>(fpart) * arg)) *
                     std::exp(std::get<1>(std::get<1>(fpart) * static_cast<T>(arg))) * derivs.at(param_num)(arg) *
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
    return FuncOnFunc<T, G, std::function<T(T)>>(vars, deriv_orders, identity, 
                                                 std::vector<std::function<T(T)>>(vars.size()), true);
}

}