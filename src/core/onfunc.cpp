#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>
#include <iostream>

#include <Python.h>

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

template <typename T>
static constexpr std::function<T(T)> map_ufuncs_callable(const char * name)
{
    if (!strcmp(name, (const char*) "sin"))
        return [](T arg) -> T { return std::sin(arg);};
    else if (!strcmp(name, (const char*) "cos"))
        return [](T arg) -> T { return std::cos(arg);};

    throw std::runtime_error("Missing function name");
    return [](T arg) -> T{ return static_cast <T> (0.);};
}

template <typename T>
static constexpr std::function<T(T)> map_ufuncs_derivs(const char * name)
{
    if (!strcmp(name, (const char*) "sin"))
        return [](T arg) -> T { return std::cos(arg);};
    else if (!strcmp(name, (const char*) "cos"))
        return [](T arg) -> T { return - std::sin(arg);};

    throw std::runtime_error("Missing function name");
    return [](T arg) -> T{ return static_cast <T> (0.);};
}

// TODO: implement methods, similar to BasicFuncOnFunc, but for TorchFuncOnFunc

template <typename T, typename G>
GenericFuncOnFunc<T, G>::GenericFuncOnFunc(){}

template <typename T, typename G>
GenericFuncOnFunc<T, G>::GenericFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, bool is_identity) // , calltype func, std::vector<calltype> dfuncs
: vars(vars), deriv_orders(deriv_orders), is_identity(is_identity) // func(func), 
{
    // for (unsigned int arg_idx = 0; arg_idx < vars.size(); arg_idx++)
    // {
    //     std::pair<char, int> key = std::make_pair(vars[arg_idx], deriv_orders[arg_idx]);
    //     this->dfuncs.emplace(std::make_pair(key, dfuncs[arg_idx]));
    // }

    checkIntegrity(vars.size());
}

template <typename T, typename G>
void GenericFuncOnFunc<T, G>::checkIntegrity(int dfuncs_size)
{
    unsigned int vsize = vars.size();
    if (vsize != deriv_orders.size() || deriv_orders.size() != dfuncs_size)
    {
        std::cout << "vsize " << vsize << " , d_ord size" << deriv_orders.size() << ", d_func_size" << dfuncs_size << '\n';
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
T GenericFuncOnFunc<T, G>::operator()(std::vector<T> arg) const
{
    return T(0.);
}

template <typename T, typename G>
T GenericFuncOnFunc<T, G>::get_deriv(std::vector<T> arg, int var_idx, int param_num) const
{
    return T(0.);
}

template <typename T, typename G>
NumpyUfuncOnFunc<T, G>::NumpyUfuncOnFunc()
{}

template <typename T, typename G>
NumpyUfuncOnFunc<T, G>::NumpyUfuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, PyObject* func, 
                                         PyObject* numpy, bool is_identity)
: GenericFuncOnFunc(vars, deriv_orders, is_identity)
{
    PyObject* ufunc_type = PyDict_GetItemString(numpy, (const char *) "ufunc");
    if (!PyObject_IsInstance(func, ufunc_type))
    {
        Py_DecRef(ufunc_type); Py_DecRef(func); Py_DecRef(numpy); 
        throw std::invalid_argument("Incorrect argument: expected numpy.ufunc object.")
    }

    PyObject *funcname = ;
    char* funcname = PyBytes_AsString(PyUnicode_AsEncodedString(pResultRepr, "utf-8", "ERROR"))
    this->func = map_ufuncs_callable(func)

}

template <typename T, typename G>
TorchFuncOnFunc<T, G>::TorchFuncOnFunc()
{}

template <typename T, typename G>
TorchFuncOnFunc<T, G>::TorchFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, pyonfuncs::TorchNNFunc<T> func,
                                       int nn_output_idx, bool is_identity = false)
: func(func), nn_output_idx(nn_output_idx), GenericFuncOnFunc(vars, deriv_orders, is_identity) // , deriv_orders(deriv_orders), is_identity(is_identity), vars(vars), 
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
: func(func), GenericFuncOnFunc(vars, deriv_orders, is_identity)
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

// GenericFuncOnFunc

template class GenericFuncOnFunc<float, float>;

template class GenericFuncOnFunc<complexf, float>;

template class GenericFuncOnFunc<complexf, complexf>;

template class GenericFuncOnFunc<double, double>;

template class GenericFuncOnFunc<complexd, double>;

template class GenericFuncOnFunc<complexd, complexd>;

template class GenericFuncOnFunc<long double, long double>;

template class GenericFuncOnFunc<complexdd, long double>;

template class GenericFuncOnFunc<complexdd, complexdd>;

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