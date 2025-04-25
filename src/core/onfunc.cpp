#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>
#include <iostream>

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
AbstractFuncOnFunc<T, G>::AbstractFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func,
                                             std::vector<calltype> dfuncs, bool is_identity)
: vars(vars), func(func), deriv_orders(deriv_orders), is_identity(is_identity)
{
    for (unsigned int arg_idx = 0; arg_idx < vars.size(); arg_idx++)
    {
        std::pair<char, int> key = std::make_pair(vars[arg_idx], deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, dfuncs[arg_idx]));
    }

    checkIntegrity();
}


template <typename T, typename G>
AbstractFuncOnFunc<T, G>::AbstractFuncOnFunc(){}


template <typename T, typename G>
void AbstractFuncOnFunc<T, G>::checkIntegrity()
{
    unsigned int vsize = vars.size();
    if (vsize != deriv_orders.size() || deriv_orders.size() != dfuncs.size())
    {
        std::cout << "vsize " << vsize << " , d_ord size" << deriv_orders.size() << ", d_func_size" << dfuncs.size() << '\n';
        throw std::invalid_argument("Detected mismatch between derivative orders, variables and passed derivatives.");

    }
    
    for (unsigned int arg_idx = 0; arg_idx < vsize; arg_idx++)
    {
        for (unsigned int other_idx = 0; other_idx < vsize; other_idx++)
        {
            if (arg_idx == other_idx)
                continue;
            else if (vars[arg_idx] == vars[other_idx] && deriv_orders[arg_idx] == deriv_orders[other_idx])
            {
                throw std::invalid_argument("Functions on dep. variables can not have duplicating argument.");
            }
        }
    }
}

template <typename T, typename G>
T AbstractFuncOnFunc<T, G>::operator()(std::vector<T> arg) const
{
    return T(0.);
}

template <typename T, typename G>
T AbstractFuncOnFunc<T, G>::get_deriv(std::vector<T> arg, int var_idx, int param_num) const
{
    return T(0.);
}

template <typename T, typename G>
TorchFuncOnFunc<T, G>::TorchFuncOnFunc()
{}

template <typename T, typename G>
TorchFuncOnFunc<T, G>::TorchFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                                       int nn_output_idx, bool is_identity = false)
: vars(vars), func(func), deriv_orders(deriv_orders), is_identity(is_identity), nn_output_idx(nn_output_idx)
{
    for (unsigned int arg_idx = 0; arg_idx < vars.size(); arg_idx++)
    {
        std::pair<char, int> key = std::make_pair(vars[arg_idx], deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, arg_idx));
    }

    this->checkIntegrity();
}

template <typename T, typename G>
T TorchFuncOnFunc<T, G>::operator()(std::vector<T> arg) const
{
    if (arg.size() != vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg);
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::getDeriv(std::vector<T> arg, char var, int deriv_key) const
{
    if (arg.size() != vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into grad operator of BasicFuncOnFunc.");

    // return dfuncs.at(std::make_pair(var, deriv_key))(arg);
    return func.grad(arg, dfuncs.at(std::make_pair(var, deriv_key)), this->nn_output_idx)
}

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc()
{}

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, 
                                       std::function<T(std::vector<T>)> func,
                                       std::vector<std::function<T(std::vector<T>)>> dfuncs,
                                       bool is_identity) 
: vars(vars), func(func), deriv_orders(deriv_orders), is_identity(is_identity)
{
    for (unsigned int arg_idx = 0; arg_idx < vars.size(); arg_idx++)
    {
        std::pair<char, int> key = std::make_pair(vars[arg_idx], deriv_orders[arg_idx]);
        this->dfuncs.emplace(sdt::make_pair(key, dfuncs[arg_idx]));
    }

    this->checkIntegrity();
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::operator()(std::vector<T> arg) const
{
    if (arg.size() != vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg);
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::getDeriv(std::vector<T> arg, char var, int deriv_key) const
{
    return dfuncs.at(std::make_pair(var, deriv_key))(arg);
}


template<typename T, typename G>
BasicFuncOnFunc<T, G> identityMap(std::vector<char> vars, std::vector<int> deriv_orders)
{
    if (vars.size() != deriv_orders.size())
        throw std::invalid_argument("Arguments indep functions and derivative orders must match in length.");

    std::function<T(std::vector<T>)> identity = std::function<T(std::vector<T>)>([](std::vector<T> arg)
                                                                                 {return static_cast <T> (arg[0]);});
    std::function<T(std::vector<T>)> zero_func = std::function<T(std::vector<T>)>([](std::vector<T> arg){return T(0.);});

    return BasicFuncOnFunc<T, G>(vars, deriv_orders, identity, 
                                 std::vector<std::function<T(std::vector<T>)>>(vars.size(), zero_func), true);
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

// identityMap instantations
// TODO: consider implementing if other mapping are needed, or not

template BasicFuncOnFunc<complexf, float> identityMap<complexf, float>(std::vector<char> vars, std::vector<int> deriv_orders);

template BasicFuncOnFunc<complexd, double> 
    identityMap<complexd, double>(std::vector<char> vars, std::vector<int> deriv_orders);

template BasicFuncOnFunc<complexdd, long double> 
    identityMap<complexdd, long double>(std::vector<char> vars, std::vector<int> deriv_orders);

}