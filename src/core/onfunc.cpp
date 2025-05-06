#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>
#include <iostream>
#include <string>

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
const std::function<T(T)> mapUfuncsCallable(const char *name)
{
    if (!strcmp(name, (const char*) "sin"))
        return std::function<T(T)>([](T arg) -> T { return std::sin(arg);});
    else if (!strcmp(name, (const char*) "cos"))
        return std::function<T(T)>([](T arg) -> T { return std::cos(arg);});

    throw std::runtime_error("Missing function name");
    return std::function<T(T)>([](T arg) -> T{ return static_cast <T> (0.);});
}

template <typename T>
const std::function<T(T)> mapUfuncsDerivs(const char * name)
{
    if (!strcmp(name, (const char*) "sin"))
        return std::function<T(T)>([](T arg) -> T { return std::cos(arg);});
    else if (!strcmp(name, (const char*) "cos"))
        return std::function<T(T)>([](T arg) -> T { return - std::sin(arg);});

    throw std::runtime_error("Missing function name");
    return std::function<T(T)>([](T arg) -> T{ return static_cast <T> (0.);});
}

// TODO: implement methods, similar to BasicFuncOnFunc, but for TorchFuncOnFunc

template <typename T, typename G>
GenericFuncOnFunc<T, G>::GenericFuncOnFunc(){}

template <typename T, typename G>
GenericFuncOnFunc<T, G>::GenericFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, bool is_identity)
: vars(vars), deriv_orders(deriv_orders), is_identity(is_identity)
{
    this->checkIntegrity(vars.size());
}

template <typename T, typename G>
void GenericFuncOnFunc<T, G>::checkIntegrity(const int dfuncs_size)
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
T GenericFuncOnFunc<T, G>::operator()(const std::vector<T> arg) const
{
    return T(0.);
}

template <typename T, typename G>
T GenericFuncOnFunc<T, G>::getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const
{
    return T(0.);
}

template <typename T, typename G>
NumpyUfuncOnFunc<T, G>::NumpyUfuncOnFunc()
{}

template <typename T, typename G>
NumpyUfuncOnFunc<T, G>::NumpyUfuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, PyObject* func, 
                                         PyObject* numpy, bool is_identity)
: GenericFuncOnFunc<T, G>(vars, deriv_orders, is_identity)
{
    PyObject* ufunc_type = PyDict_GetItemString(numpy, (const char *) "ufunc");
    if (!PyObject_IsInstance(func, ufunc_type))
    {
        Py_DecRef(ufunc_type); Py_DecRef(func); Py_DecRef(numpy); 
        throw std::invalid_argument("Incorrect argument: expected numpy.ufunc object.");
    }

    PyObject *pfuncname = PyObject_GetAttrString(func, (const char*) "__name__");
    char* funcname = strdup(PyBytes_AsString(PyUnicode_AsEncodedString(pfuncname, "utf-8", "ERROR")));
    Py_DecRef(pfuncname);
    this->func = mapUfuncsCallable<T>(funcname);
    this->dfuncs.emplace(std::make_pair(std::make_pair(this->vars[0], this->deriv_orders[0]), mapUfuncsDerivs<T>(funcname)));
}

template <typename T, typename G>
TorchFuncOnFunc<T, G>::TorchFuncOnFunc() : nn_output_idx(0)
{}

template <typename T, typename G>
TorchFuncOnFunc<T, G>::TorchFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, pyonfuncs::TorchNNFunc<T> func,
                                       int nn_output_idx, bool is_identity)
: func(func), nn_output_idx(nn_output_idx), GenericFuncOnFunc<T, G>(vars, deriv_orders, is_identity) // , deriv_orders(deriv_orders), is_identity(is_identity), vars(vars), 
{
    for (unsigned int arg_idx = 0; arg_idx < this->vars.size(); arg_idx++)
    {
        std::pair<int, int> key = std::make_pair(this->vars[arg_idx], this->deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, arg_idx));
    }

    this->checkIntegrity(this->dfuncs.size());
}

template <typename T, typename G>
T TorchFuncOnFunc<T, G>::operator()(const std::vector<T> arg) const
{
    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg);
}

template <typename T, typename G>
T TorchFuncOnFunc<T, G>::getDeriv(const std::vector<T> arg, const int var, const int deriv_key) const
{
    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into grad operator of BasicFuncOnFunc.");

    // return dfuncs.at(std::make_pair(var, deriv_key))(arg);
    return func.grad(arg, dfuncs.at(std::make_pair(var, deriv_key)), this->nn_output_idx);
}

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc()
{}

template <typename T, typename G>
BasicFuncOnFunc<T, G>::BasicFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, 
                                       std::function<T(std::vector<T>)> func,
                                       std::vector<std::function<T(std::vector<T>)>> dfuncs,
                                       bool is_identity) 
: func(func), GenericFuncOnFunc<T, G>(vars, deriv_orders, is_identity)
{
    for (unsigned int arg_idx = 0; arg_idx < this->vars.size(); arg_idx++)
    {
        // int cur_var(this->vars[arg_idx]), cur_ord(this->deriv_orders[arg_idx]);
        std::pair<int, int> key = std::make_pair(this->vars[arg_idx], this->deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, dfuncs[arg_idx]));
    }

    this->checkIntegrity(dfuncs.size());
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::operator()(const std::vector<T> arg) const
{
    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg);
}

template <typename T, typename G>
T BasicFuncOnFunc<T, G>::getDeriv(const std::vector<T> arg, const  int var, const  int deriv_key) const
{
    return dfuncs.at(std::make_pair(var, deriv_key))(arg);
}


template<typename T, typename G>
BasicFuncOnFunc<T, G> identityMap(std::vector<int> vars, std::vector<int> deriv_orders)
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

// mapUfuncCallable

template const std::function<float(float)> mapUfuncsCallable(const char *name);

template const std::function<complexf(complexf)> mapUfuncsCallable(const char *name);

template const std::function<double(double)> mapUfuncsCallable(const char *name);

template const std::function<complexd(complexd)> mapUfuncsCallable(const char *name);

template const std::function<long double(long double)> mapUfuncsCallable(const char *name);

template const std::function<complexdd(complexdd)> mapUfuncsCallable(const char *name);

// mapUfuncsDerivs

template const std::function<float(float)> mapUfuncsDerivs(const char *name);

template const std::function<complexf(complexf)> mapUfuncsDerivs(const char *name);

template const std::function<double(double)> mapUfuncsDerivs(const char *name);

template const std::function<complexd(complexd)> mapUfuncsDerivs(const char *name);

template const std::function<long double(long double)> mapUfuncsDerivs(const char *name);

template const std::function<complexdd(complexdd)> mapUfuncsDerivs(const char *name);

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

// Numpy Ufunc on Func

template class NumpyUfuncOnFunc<float, float>;

template class NumpyUfuncOnFunc<complexf, float>;

template class NumpyUfuncOnFunc<complexf, complexf>;

template class NumpyUfuncOnFunc<double, double>;

template class NumpyUfuncOnFunc<complexd, double>;

template class NumpyUfuncOnFunc<complexd, complexd>;

template class NumpyUfuncOnFunc<long double, long double>;

template class NumpyUfuncOnFunc<complexdd, long double>;

template class NumpyUfuncOnFunc<complexdd, complexdd>;

// Torch ANN on Func

template class TorchFuncOnFunc<float, float>;

template class TorchFuncOnFunc<complexf, float>;

template class TorchFuncOnFunc<complexf, complexf>;

template class TorchFuncOnFunc<double, double>;

template class TorchFuncOnFunc<complexd, double>;

template class TorchFuncOnFunc<complexd, complexd>;

template class TorchFuncOnFunc<long double, long double>;

template class TorchFuncOnFunc<complexdd, long double>;

template class TorchFuncOnFunc<complexdd, complexdd>;

// identityMap instantations
// TODO: consider implementing if other mapping are needed, or not

template BasicFuncOnFunc<complexf, float> identityMap<complexf, float>(std::vector<int> vars, std::vector<int> deriv_orders);

template BasicFuncOnFunc<complexd, double> 
    identityMap<complexd, double>(std::vector<int> vars, std::vector<int> deriv_orders);

template BasicFuncOnFunc<complexdd, long double> 
    identityMap<complexdd, long double>(std::vector<int> vars, std::vector<int> deriv_orders);

}