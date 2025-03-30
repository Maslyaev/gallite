#pragma once

#include <complex>
#include <functional>
#include <vector>
#include <map>

#include "basisfunc/fourier.hpp"

namespace gallite::onfunc
{

template <typename T>
class TorchFuncInterfaced
{
    // Introduce logic, maybe using naive Python extension
};

template <typename T, typename G, typename callable_type = std::function<T(T)>>
class FuncOnFunc
{
    std::vector<char> vars;
    std::vector<int> deriv_ord;

    callable_type func;
    std::vector<callable_type> derivs;
    std::map<char, fourier::CorrectedFourierSeries<T, G>> *series;

    public:

    FuncOnFunc();

    FuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, callable_type func, 
               std::vector<callable_type> derivs,
               std::map<char, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(T arg);

    T get_deriv(T arg, int var_idx, int param_num);
};

} // namespace name


