#include <Python.h>

#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <tuple>
#include <iostream>
#include <string>
#include <type_traits>
#include <memory>

#include "pythontools/pythonmisc.hpp"
#include "core/onfunc.hpp"

typedef unsigned int uint;
typedef long unsigned int luint;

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

namespace gallite::onfunc
{

template <typename T>
const std::function<T(T)> mapUfuncsCallable(const char *name)
{
    if (!strcmp(name, (const char*) "sin"))
    {
        std::cout << "Getting callable of a sing token\n";
        return std::function<T(T)>([](T arg){ return T(std::sin(arg));});
    }
    else if (!strcmp(name, (const char*) "cos"))
    {
        std::cout << "Getting callable of a cos token\n";
        return std::function<T(T)>([](T arg){ return T(std::cos(arg));});
    }

    throw std::runtime_error("Missing function name");
    return std::function<T(T)>([](T arg) {UNUSED(arg); return static_cast <T> (0.);}); // -> T
}

template <typename T>
const std::function<T(T)> mapUfuncsDerivs(const char * name)
{
    if (!strcmp(name, (const char*) "sin"))
    {
        std::cout << "Getting deriv of a sin token\n";
        return std::function<T(T)>([](T arg){ return T(std::cos(arg));});
    }
    else if (!strcmp(name, (const char*) "cos"))
    {
        std::cout << "Getting deriv of a cos token\n";
        return std::function<T(T)>([](T arg){ return - T(std::sin(arg));});        
    }

    throw std::runtime_error("Missing function name");
    return std::function<T(T)>([](T arg) {UNUSED(arg); return static_cast <T> (0.);}); // -> T
}


template <typename T>
AbstractCoeff<T>::AbstractCoeff()
: raw_func(0.)
{
    func = std::function<T(const T)>([val = this->raw_func](T arg){UNUSED(arg); return val;});
}

template <typename T>
void AbstractCoeff<T>::setIndepFuncRecalcParams(T a, T b)
{
    UNUSED(a); UNUSED(b);
}

template <typename T>
T AbstractCoeff<T>::operator()(const T arg) const
{
    return this->func(arg);
}

template <typename T>
array::Array<T> AbstractCoeff<T>::getGridVals(bool for_fft)
{
    if (for_fft)
    {
        array::Array<T> temp = this->grid_points_val;
        return temp.get_slice(std::make_tuple(0, -2, 1), std::make_tuple(0, -1, 1));

    }
    else
        return this->grid_points_val;
}

template <typename T>
std::function<T(const T)>& AbstractCoeff<T>::getEvalFunc()
{
    return this->func;
}

template <typename T>
void AbstractCoeff<T>::setValuesOnDomain(const prod::Domain1D<T>& domain, bool include_discont, T eps)
{
    std::tie(this->quad_points_val, this->grid_points_val, this->discont_based_val) = 
        domain.valsFromFunc(this->func, include_discont, eps); // Check, of the values are really to be called for fft

    this->coeff_quad_points = 
        std::function<T(std::tuple<luint, luint>)>([arg_arr = &(this->quad_points_val)](std::tuple<luint, luint> arg)
                                                   {
                                                       return (*arg_arr).at(arg);
                                                   });

    this->coeff_main_nodes = 
        std::function<T(std::tuple<luint, luint>)>([arg_arr = &(this->grid_points_val)](std::tuple<luint, luint> arg)
                                                   {
                                                       return (*arg_arr).at(arg);
                                                   });

    this->coeff_discont_based = 
        std::function<T(std::tuple<luint, luint>)>([arg_arr = &(this->discont_based_val)](std::tuple<luint, luint> arg)
                                                   {
                                                       return (*arg_arr).at(arg);
                                                   });
}


template <typename T>
std::function<T(std::tuple<luint, luint>)> AbstractCoeff<T>::callOnDomain(int mode, bool for_fft)
{
    if (for_fft && (mode == 0 || mode == 2))
        throw std::runtime_error("CallOnDomain is called for fft, while requiring other, than on grid vals");

    switch (mode)
    {
    case 0:
        return this->coeff_quad_points;
    case 1:
        return this->coeff_main_nodes;
    case 2:
        return this->coeff_discont_based;        
    default:
        return std::function<T(std::tuple<luint, luint>)>([](std::tuple<luint, luint> arg){UNUSED(arg); return T(0.);});
    }    
}


template <typename T>
LambdaCoeff<T>::LambdaCoeff()
: AbstractCoeff<T>(), raw_func(std::function<T(const T)>([](T arg){UNUSED(arg); return T(1.);}))
{
    setIndepFuncRecalcParams();
}

template <typename T>
LambdaCoeff<T>::LambdaCoeff(std::function<T(const T)> func)
: AbstractCoeff<T>(), raw_func(func)
{
    setIndepFuncRecalcParams();
}

template <typename T>
LambdaCoeff<T>::~LambdaCoeff() = default;

template <typename T>
T LambdaCoeff<T>::operator()(const T arg) const
{
    return this->func(arg);
}

template <typename T>
std::function<T(const T)>& LambdaCoeff<T>::getEvalFunc()
{
    return this->func;
}

template <typename T>
void LambdaCoeff<T>::setIndepFuncRecalcParams(T a, T b)
{
    this->func = std::function<T(const T)>([a, b, raw_func = &(this->raw_func)](const T arg)
                                           {return (*raw_func)(a * arg + b);});
}

template <typename T>
LambdaCoeff<T> *noEvalCoeff()
{
    return new LambdaCoeff<T>(std::function<T(T)>([](const T arg){UNUSED(arg); return T(1.);}));
}

template <typename T>
PyCallableCoeff<T>::PyCallableCoeff()
: raw_func(nullptr)
{
    setIndepFuncRecalcParams();    
}

template <typename T>
PyCallableCoeff<T>::PyCallableCoeff(PyObject* raw_func)
: AbstractCoeff<T>(), raw_func(nullptr)
{
    const_cast<PyObject* &>(this->raw_func) = Py_NewRef(raw_func); 
    Py_IncRef(raw_func);

    setIndepFuncRecalcParams();        
}

template <typename T>
PyCallableCoeff<T>::~PyCallableCoeff()
{
    Py_DecRef(raw_func);
}

template <typename T>
std::function<T(const T)>& PyCallableCoeff<T>::getEvalFunc()
{
    return this->func;
}

template <typename T>
T PyCallableCoeff<T>::operator()(const T arg) const
{
    return this->func(arg);
}

template <typename T>
void PyCallableCoeff<T>::setIndepFuncRecalcParams(T a, T b)
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, long double>)
    {
        this->func = std::function<T(const T)>([a, b, raw_func = &(this->raw_func)](T arg)
                                               {
                                                T res = T(PyFloat_AsDouble(PyObject_CallOneArg(*raw_func,
                                                                                              PyFloat_FromDouble(a * arg + b)))); 
                                                return res;});
    }
    else
    {
        this->func = std::function<T(const T)>([a, b, raw_func = &(this->raw_func)](T arg)
                                               {
                                                T res = pythontools::pyComplex_AsTrueCComplex<T>(PyObject_CallOneArg(*raw_func, 
                                                           pythontools::floatOrComplexToPythoic<T>(a * arg + b)));
                                                return res;});
    }
}


// TODO: implement methods, similar to BasicFuncOnFunc, but for TorchFuncOnFunc

template <typename T>
AbstractFuncOnFunc<T>::AbstractFuncOnFunc() : is_identity(false) {}

template <typename T>
AbstractFuncOnFunc<T>::AbstractFuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, bool is_identity)
: vars(vars), deriv_orders(deriv_orders), is_identity(is_identity)
{
    this->checkIntegrity(vars.size());
}

template <typename T>
void AbstractFuncOnFunc<T>::checkIntegrity(luint dfuncs_size)
{
    luint vsize = vars.size();
    if (vsize != deriv_orders.size() || deriv_orders.size() != dfuncs_size)
    {
        std::cout << "vsize " << vsize << " , d_ord size" << deriv_orders.size() << ", d_func_size" << dfuncs_size << '\n';
        throw std::invalid_argument("Detected mismatch between derivative orders, variables and passed derivatives.");
    }
    
    for (luint arg_idx = 0; arg_idx < vsize; arg_idx++)
    {
        for (luint other_idx = 0; other_idx < vsize; other_idx++)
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

template <typename T>
T AbstractFuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    UNUSED(arg);
    std::cout << "Warning! Calling genetic function on equation factors instead of particular one!\n";
    return T(0.);
}

template <typename T>
T AbstractFuncOnFunc<T>::getDeriv(const std::vector<T> arg, uint var_idx, uint deriv_key) const
{
    UNUSED(arg); UNUSED(var_idx); UNUSED(deriv_key);
    std::cout << "Warning! Calling genetic function on equation factors instead of particular one!\n";    
    return T(0.);
}

template <typename T>
NumpyUfuncOnFunc<T>::NumpyUfuncOnFunc()
{}

template <typename T>
NumpyUfuncOnFunc<T>::NumpyUfuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, PyObject* func, 
                                      bool is_identity)
: AbstractFuncOnFunc<T>(vars, deriv_orders, is_identity)
{
    PyObject *pfuncname = PyObject_GetAttrString(func, (const char*) "__name__");
    char* funcname = strdup(PyBytes_AsString(PyUnicode_AsEncodedString(pfuncname, "utf-8", "ERROR")));
    Py_DecRef(pfuncname);

    this->func = mapUfuncsCallable<T>(funcname);
    this->dfuncs.emplace(std::make_pair(std::make_pair(this->vars[0], this->deriv_orders[0]), mapUfuncsDerivs<T>(funcname)));
}

template <typename T>
T NumpyUfuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    if (arg.size() != 1)
        std::cout << "Warning: numpy ufunc shall have a single argument!\n";

    return func(arg.at(0));
}

template <typename T>
T NumpyUfuncOnFunc<T>::getDeriv(const std::vector<T> arg, uint var, uint deriv_key) const
{
    if (arg.size() != 1)
        std::cout << "Warning: numpy ufunc shall have a single argument!\n";

    return dfuncs.at(std::make_pair(var, deriv_key))(arg.at(0));
}


template <typename T>
TorchFuncOnFunc<T>::TorchFuncOnFunc() : nn_output_idx(0)
{}

template <typename T>
TorchFuncOnFunc<T>::TorchFuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, pyonfuncs::TorchNNFunc<T> func,
                                    uint nn_output_idx, bool is_identity)
: AbstractFuncOnFunc<T>(vars, deriv_orders, is_identity), func(func), nn_output_idx(nn_output_idx) // , deriv_orders(deriv_orders), is_identity(is_identity), vars(vars), 
{
    for (uint arg_idx = 0; arg_idx < this->vars.size(); arg_idx++)
    {
        std::pair<uint, uint> key = std::make_pair(this->vars[arg_idx], this->deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, arg_idx));
    }

    this->checkIntegrity(this->dfuncs.size());
}

template <typename T>
T TorchFuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg);
}

template <typename T>
T TorchFuncOnFunc<T>::getDeriv(const std::vector<T> arg, uint var, uint deriv_key) const
{
    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into grad operator of BasicFuncOnFunc.");

    return func.grad(arg, dfuncs.at(std::make_pair(var, deriv_key)), this->nn_output_idx);
}

template <typename T>
BasicFuncOnFunc<T>::BasicFuncOnFunc()
{}

template <typename T>
BasicFuncOnFunc<T>::BasicFuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, 
                                    std::function<T(std::vector<T>)> func,
                                    std::vector<std::function<T(std::vector<T>)>> dfuncs,
                                    bool is_identity) 
: AbstractFuncOnFunc<T>(vars, deriv_orders, is_identity), func(func)
{
    for (uint arg_idx = 0; arg_idx < this->vars.size(); arg_idx++)
    {
        std::pair<uint, uint> key = std::make_pair(this->vars[arg_idx], this->deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, dfuncs[arg_idx]));
    }

    this->checkIntegrity(dfuncs.size());
}

template <typename T>
T BasicFuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    if (arg.size() != this->vars.size())
    {
        std::cout << arg.size() << ' ' << this->vars.size() << '\n';
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");
    }

    return func(arg);
}

template <typename T>
T BasicFuncOnFunc<T>::getDeriv(const std::vector<T> arg, uint var, uint deriv_key) const
{
    return dfuncs.at(std::make_pair(var, deriv_key))(arg);
}


template<typename T>
BasicFuncOnFunc<T> *identityMap(std::vector<uint> vars, std::vector<uint> deriv_orders)
{
    if (vars.size() != deriv_orders.size())
    {
        std::cout << "Got " << vars.size() << " vars and " << deriv_orders.size() << " deriv orders;\n";
        throw std::invalid_argument("Arguments indep functions and derivative orders must match in length.");

    }

    std::function<T(std::vector<T>)> identity = std::function<T(std::vector<T>)>([](std::vector<T> arg)
                                                                                 {return static_cast <T> (arg[0]);});
    std::function<T(std::vector<T>)> idfunc = std::function<T(std::vector<T>)>([](std::vector<T> arg){UNUSED(arg);
                                                                                                      return T(1.);});

    return new BasicFuncOnFunc<T>(vars, deriv_orders, identity, 
                                  std::vector<std::function<T(std::vector<T>)>>(vars.size(), idfunc), true);
}

// Explicit instantations

// AbstractCoeff

template class AbstractCoeff<float>;

template class AbstractCoeff<double>;

template class AbstractCoeff<long double>;

template class AbstractCoeff<complexf>;

template class AbstractCoeff<complexd>;

template class AbstractCoeff<complexdd>;

// LambdaCoeff

template class LambdaCoeff<float>;

template class LambdaCoeff<double>;

template class LambdaCoeff<long double>;

template class LambdaCoeff<complexf>;

template class LambdaCoeff<complexd>;

template class LambdaCoeff<complexdd>;

// noEvalCoeff

template LambdaCoeff<float>* noEvalCoeff<float>();

template LambdaCoeff<double>* noEvalCoeff<double>();

template LambdaCoeff<long double>* noEvalCoeff<long double>();

template LambdaCoeff<complexf>* noEvalCoeff<complexf>();

template LambdaCoeff<complexd>* noEvalCoeff<complexd>();

template LambdaCoeff<complexdd>* noEvalCoeff<complexdd>();

// PyCallableCoeff

template class PyCallableCoeff<float>;

template class PyCallableCoeff<double>;

template class PyCallableCoeff<long double>;

template class PyCallableCoeff<complexf>;

template class PyCallableCoeff<complexd>;

template class PyCallableCoeff<complexdd>;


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

// AbstractFuncOnFunc

template class AbstractFuncOnFunc<complexf>;

template class AbstractFuncOnFunc<complexd>;

template class AbstractFuncOnFunc<complexdd>;

// BasicFuncOnFunc

template class BasicFuncOnFunc<complexf>;

template class BasicFuncOnFunc<complexd>;

template class BasicFuncOnFunc<complexdd>;

// Numpy Ufunc on Func

template class NumpyUfuncOnFunc<complexf>;

template class NumpyUfuncOnFunc<complexd>;

template class NumpyUfuncOnFunc<complexdd>;

// Torch ANN on Func

template class TorchFuncOnFunc<complexf>;

template class TorchFuncOnFunc<complexd>;

template class TorchFuncOnFunc<complexdd>;

// identityMap instantations
// TODO: consider implementing if other mapping are needed, or not

template BasicFuncOnFunc<complexf> *identityMap<complexf>(std::vector<uint> vars, std::vector<uint> deriv_orders);

template BasicFuncOnFunc<complexd> 
    *identityMap<complexd>(std::vector<uint> vars, std::vector<uint> deriv_orders);

template BasicFuncOnFunc<complexdd> 
    *identityMap<complexdd>(std::vector<uint> vars, std::vector<uint> deriv_orders);

}