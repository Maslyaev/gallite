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
    {
        std::cout << "Got sine function \n";
        return std::function<T(T)>([](T arg){ return T(std::sin(arg));});
    }
    else if (!strcmp(name, (const char*) "cos"))
    {
        std::cout << "Got cosine function \n";
        return std::function<T(T)>([](T arg){ return T(std::cos(arg));});
    }

    throw std::runtime_error("Missing function name");
    return std::function<T(T)>([](T arg) -> T{ return static_cast <T> (0.);});
}

template <typename T>
const std::function<T(T)> mapUfuncsDerivs(const char * name)
{
    if (!strcmp(name, (const char*) "sin"))
    {
        std::cout << "Got sine function as deriv \n";
        return std::function<T(T)>([](T arg){ return T(std::cos(arg));});
    }
    else if (!strcmp(name, (const char*) "cos"))
    {
        std::cout << "Got cosine function as deriv \n";
        return std::function<T(T)>([](T arg){ return - T(std::sin(arg));});        
    }

    throw std::runtime_error("Missing function name");
    return std::function<T(T)>([](T arg) -> T{ return static_cast <T> (0.);});
}


template <typename T>
AbstractCoeff<T>::AbstractCoeff()
: raw_func(0.)
{
    func = std::function<T(const T)>([val = this->raw_func](T arg){return val;});
}

template <typename T>
void AbstractCoeff<T>::setIndepFuncRecalcParams(T a, T b){}

template <typename T>
T AbstractCoeff<T>::operator()(const T arg) const
{
    return this->func(arg);
}

template <typename T>
array::Array<T>& AbstractCoeff<T>::getGridVals()
{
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
        domain.valsFromFunc(this->func, include_discont, eps);

    this->coeff_quad_points = std::function<T(std::tuple<int, int>)>([arg_arr = &(this->quad_points_val)](std::tuple<int, int> arg)
                                                                     {
                                                                         return (*arg_arr).at(arg);
                                                                     });

    this->coeff_init_end = std::function<T(std::tuple<int, int>)>([arg_arr = &(this->grid_points_val)](std::tuple<int, int> arg)
                                                                  {
                                                                      return (*arg_arr).at(arg);
                                                                  });

    this->coeff_discont_based = std::function<T(std::tuple<int, int>)>([arg_arr = &(this->discont_based_val)](std::tuple<int, int> arg)
                                                                       {
                                                                           return (*arg_arr).at(arg);
                                                                       });
}


template <typename T>
std::function<T(std::tuple<int, int>)> AbstractCoeff<T>::callOnDomain(int mode)
{
    // std::cout << "Don't call me, I'm abstract! \n";
    // return std::function<T(std::tuple<int, int>)>([](std::tuple<int, int> arg){return T(0.);});
    switch (mode)
    {
    case 0:
        // std::cout << "this->coeff_quad_points sample " << this->coeff_quad_points(std::make_tuple(0, 0)) << '\n';
        return this->coeff_quad_points;
        // break;
    case 1:
        // std::cout << "this->coeff_init_end sample " << this->coeff_init_end(std::make_tuple(0, 0)) << '\n';
        return this->coeff_init_end;
        // break;
    case 2:
        return this->coeff_discont_based;        
        // break;    
    default:
        // std::cout << "AbstractCoeff<T>::callOnDomain mode should be 1 (Gaussian quadrature points), 2 (initial/end points )"
        return std::function<T(std::tuple<int, int>)>([](std::tuple<int, int> arg){return T(0.);});
    }    
}


template <typename T>
LambdaCoeff<T>::LambdaCoeff()
: raw_func(std::function<T(const T)>([](T arg){return T(1.);})), AbstractCoeff<T>() 
{
    setIndepFuncRecalcParams();
    // this->func = raw_func;
}

template <typename T>
LambdaCoeff<T>::LambdaCoeff(std::function<T(const T)> func)
: raw_func(func), AbstractCoeff<T>()
{
    setIndepFuncRecalcParams();
    // this->func = func;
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

// template <typename T>
// T LambdaCoeff<T>::operator()(const T arg) const
// {
//     return this->func(arg);
// }

// template <typename T>
// void LambdaCoeff<T>::setValuesOnDomain(const prod::Domain1D<T>& domain, bool include_discont, T eps)
// {
//     std::tie(this->quad_points_val, this->grid_points_val, this->discont_based_val) = 
//         domain.valsFromFunc(this->func, include_discont, eps);

//     this->coeff_quad_points = std::function<T(std::tuple<int, int>)>([arg_arr = &(this->quad_points_val)](std::tuple<int, int> arg)
//                                                                      {
//                                                                          return (*arg_arr).at(arg);
//                                                                      });

//     this->coeff_init_end = std::function<T(std::tuple<int, int>)>([arg_arr = &(this->grid_points_val)](std::tuple<int, int> arg)
//                                                                   {
//                                                                       return (*arg_arr).at(arg);
//                                                                   });

//     this->coeff_discont_based = std::function<T(std::tuple<int, int>)>([arg_arr = &(this->grid_points_val)](std::tuple<int, int> arg)
//                                                                        {
//                                                                            return (*arg_arr).at(arg);
//                                                                        });
// }

// template <typename T>
// std::function<T(std::tuple<int, int>)> LambdaCoeff<T>::callOnDomain(int mode)
// {
//     switch (mode)
//     {
//     case 1:
//         return this->coeff_quad_points;
//         // break;
//     case 2:
//         return this->coeff_init_end;
//         // break;
//     case 3:
//         return this->coeff_point_based_diffs;        
//         // break;    
//     default:
//         // std::cout << "AbstractCoeff<T>::callOnDomain mode should be 1 (Gaussian quadrature points), 2 (initial/end points )"
//         return std::function<T(std::tuple<int, int>)>([](std::tuple<int, int> arg){return T(0.);});
//     }
// }


template <typename T>
LambdaCoeff<T> *noEvalCoeff()
{
    return new LambdaCoeff<T>(std::function<T(T)>([](const T arg){return T(1.);}));
}

template <typename T>
PyCallableCoeff<T>::PyCallableCoeff()
: raw_func(nullptr)
{
    setIndepFuncRecalcParams();    
}

template <typename T>
PyCallableCoeff<T>::PyCallableCoeff(PyObject* raw_func)
: raw_func(nullptr), AbstractCoeff<T>()
{
    std::cout << "Constructing PyCallableCoeff!\n";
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
                                                // std::cout << "PyFunc at " << arg << " : " << res << " having a, b = " << a << ' ' << b << '\n';
                                                return res;});
    }
    else
    {
        this->func = std::function<T(const T)>([a, b, raw_func = &(this->raw_func)](T arg)
                                               {
                                                T res = pythontools::pyComplex_AsTrueCComplex<T>(PyObject_CallOneArg(*raw_func, 
                                                           pythontools::floatOrComplexToPythoic<T>(a * arg + b)));
                                                // std::cout << "PyFunc at " << arg << " : " << res << " having a, b = " << a << ' ' << b << '\n';
                                                return res;});
    }
}

// template <typename T>
// T PyCallableCoeff<T>::operator()(const T arg) const
// {
//     // T res;

//     // if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, long double>)
//     // {
//     //     res = T(PyFloat_AsDouble(PyObject_CallOneArg(func, PyFloat_FromDouble(arg))));
//     // }
//     // else
//     // {
//     //     res =  pythontools::pyComplex_AsTrueCComplex<T>(PyObject_CallOneArg(func, pythontools::floatOrComplexToPythoic<T>(arg)));
//     // }

//     // return res;
//     return this->func(arg);
// }


// TODO: implement methods, similar to BasicFuncOnFunc, but for TorchFuncOnFunc

template <typename T>
AbstractFuncOnFunc<T>::AbstractFuncOnFunc() : is_identity(false) {}

template <typename T>
AbstractFuncOnFunc<T>::AbstractFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, bool is_identity)
: vars(vars), deriv_orders(deriv_orders), is_identity(is_identity)
{
    this->checkIntegrity(vars.size());
}

// template <typename T>
// void AbstractFuncOnFunc<T>::setIndepValLinearFunc(T a, T b) // TODO: implement function with inputs, cons. of mixed dep. & indep. args
// {
//     this->indep_val_linear_func = std::make_pair(a, b);
// }

template <typename T>
void AbstractFuncOnFunc<T>::checkIntegrity(const int dfuncs_size)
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

// template <typename T>
// AbstractFuncOnFunc<T>::~AbstractFuncOnFunc()
// {
//     std::cout << "Calling virtual destructor of AbstractFuncOnFunc\n";
// }

template <typename T>
T AbstractFuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    std::cout << "Warning! Calling genetic function on equation factors instead of particular one!\n";
    return T(0.);
}

template <typename T>
T AbstractFuncOnFunc<T>::getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const
{
    std::cout << "Warning! Calling genetic function on equation factors instead of particular one!\n";    
    return T(0.);
}

template <typename T>
NumpyUfuncOnFunc<T>::NumpyUfuncOnFunc()
{}

template <typename T>
NumpyUfuncOnFunc<T>::NumpyUfuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, PyObject* func, 
                                      bool is_identity)
: AbstractFuncOnFunc<T>(vars, deriv_orders, is_identity)
{
    // std::cout << "in NumpyUfuncOnFunc constructor!\n";
    // PyObject* ufunc_type = PyDict_GetItemString(numpy, (const char *) "ufunc");
    // if (!PyObject_IsInstance(func, ufunc_type))
    // {
    //     Py_DecRef(ufunc_type); Py_DecRef(func); Py_DecRef(numpy); 
    //     throw std::invalid_argument("Incorrect argument: expected numpy.ufunc object.");
    // }

    // std::cout << "ufunc_type obtained\n";

    PyObject *pfuncname = PyObject_GetAttrString(func, (const char*) "__name__");
    char* funcname = strdup(PyBytes_AsString(PyUnicode_AsEncodedString(pfuncname, "utf-8", "ERROR")));
    Py_DecRef(pfuncname);
    this->func = mapUfuncsCallable<T>(funcname);
    // std::cout << "ufunc mapped\n";
    this->dfuncs.emplace(std::make_pair(std::make_pair(this->vars[0], this->deriv_orders[0]), mapUfuncsDerivs<T>(funcname)));
    // std::cout << "ufunc emplaced\n";

}

template <typename T>
T NumpyUfuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    // if (arg.size() != this->vars.size())
    //     throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    // std::cout << "Calling numpy ufunc on equation factors!\n";

    if (arg.size() != 1)
        std::cout << "Warning: numpy ufunc shall have a single argument!\n";

    // std::cout << "Func on " << arg.at(0) << " yielded " << func(arg.at(0)) << '\n'; 
    return func(arg.at(0));
}

template <typename T>
T NumpyUfuncOnFunc<T>::getDeriv(const std::vector<T> arg, const int var, const int deriv_key) const
{
    // if (arg.size() != this->vars.size())
    //     throw std::invalid_argument("Incorrect number of arguments, passed into grad operator of BasicFuncOnFunc.");

    // return dfuncs.at(std::make_pair(var, deriv_key))(arg);

    // std::cout << "Calling derivative of numpy ufunc on equation factors!\n";

    if (arg.size() != 1)
        std::cout << "Warning: numpy ufunc shall have a single argument!\n";

    // std::cout << "NumpyUfuncOnFunc<T>::getDeriv vals at " << arg.at(0) << " with " << dfuncs.at(std::make_pair(var, deriv_key))(arg.at(0)) << '\n';
    // std::cout << "Test evals: at 0: " << dfuncs.at(std::make_pair(var, deriv_key))(T(0.)) << ", at approx. PI/2: " << dfuncs.at(std::make_pair(var, deriv_key))(T(1.5708)) << '\n';

    return dfuncs.at(std::make_pair(var, deriv_key))(arg.at(0));
}


template <typename T>
TorchFuncOnFunc<T>::TorchFuncOnFunc() : nn_output_idx(0)
{}

template <typename T>
TorchFuncOnFunc<T>::TorchFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, pyonfuncs::TorchNNFunc<T> func,
                                       int nn_output_idx, bool is_identity)
: func(func), nn_output_idx(nn_output_idx), AbstractFuncOnFunc<T>(vars, deriv_orders, is_identity) // , deriv_orders(deriv_orders), is_identity(is_identity), vars(vars), 
{
    for (unsigned int arg_idx = 0; arg_idx < this->vars.size(); arg_idx++)
    {
        std::pair<int, int> key = std::make_pair(this->vars[arg_idx], this->deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, arg_idx));
    }

    this->checkIntegrity(this->dfuncs.size());
}

template <typename T>
T TorchFuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    // std::cout << "Calling torch sequential-like on equation factors!\n";

    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");

    return func(arg);
}

template <typename T>
T TorchFuncOnFunc<T>::getDeriv(const std::vector<T> arg, const int var, const int deriv_key) const
{
    // std::cout << "Calling derivative of torch sequential-like on equation factors!\n";

    if (arg.size() != this->vars.size())
        throw std::invalid_argument("Incorrect number of arguments, passed into grad operator of BasicFuncOnFunc.");

    // return dfuncs.at(std::make_pair(var, deriv_key))(arg);
    return func.grad(arg, dfuncs.at(std::make_pair(var, deriv_key)), this->nn_output_idx);
}

template <typename T>
BasicFuncOnFunc<T>::BasicFuncOnFunc()
{}

template <typename T>
BasicFuncOnFunc<T>::BasicFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, 
                                    std::function<T(std::vector<T>)> func,
                                    std::vector<std::function<T(std::vector<T>)>> dfuncs,
                                    bool is_identity) 
: func(func), AbstractFuncOnFunc<T>(vars, deriv_orders, is_identity)
{
    for (unsigned int arg_idx = 0; arg_idx < this->vars.size(); arg_idx++)
    {
        // int cur_var(this->vars[arg_idx]), cur_ord(this->deriv_orders[arg_idx]);
        std::pair<int, int> key = std::make_pair(this->vars[arg_idx], this->deriv_orders[arg_idx]);
        this->dfuncs.emplace(std::make_pair(key, dfuncs[arg_idx]));
    }

    this->checkIntegrity(dfuncs.size());
}

template <typename T>
T BasicFuncOnFunc<T>::operator()(const std::vector<T> arg) const
{
    // std::cout << "Calling BasicFuncOnFunc<T>::operator()!\n";
    throw std::runtime_error("Not fully implemented yet.");
    if (arg.size() != this->vars.size())
    {
        std::cout << arg.size() << ' ' << this->vars.size() << '\n';
        throw std::invalid_argument("Incorrect number of arguments, passed into call operator of BasicFuncOnFunc.");
    }

    return func(arg);
}

template <typename T>
T BasicFuncOnFunc<T>::getDeriv(const std::vector<T> arg, const  int var, const  int deriv_key) const
{
    // std::cout << "Calling BasicFuncOnFunc<T>::operator()!\n";
    throw std::runtime_error("Not fully implemented yet.");    
    return dfuncs.at(std::make_pair(var, deriv_key))(arg);
}


template<typename T>
BasicFuncOnFunc<T> *identityMap(std::vector<int> vars, std::vector<int> deriv_orders)
{
    if (vars.size() != deriv_orders.size())
    {
        std::cout << "Got " << vars.size() << " vars and " << deriv_orders.size() << " deriv orders;\n";
        throw std::invalid_argument("Arguments indep functions and derivative orders must match in length.");

    }

    std::function<T(std::vector<T>)> identity = std::function<T(std::vector<T>)>([](std::vector<T> arg)
                                                                                 {return static_cast <T> (arg[0]);});
    std::function<T(std::vector<T>)> zero_func = std::function<T(std::vector<T>)>([](std::vector<T> arg){return T(0.);});

    return new BasicFuncOnFunc<T>(vars, deriv_orders, identity, 
                                  std::vector<std::function<T(std::vector<T>)>>(vars.size(), zero_func), true);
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

// template class AbstractFuncOnFunc<float>;

template class AbstractFuncOnFunc<complexf>;

// template class AbstractFuncOnFunc<double>;

template class AbstractFuncOnFunc<complexd>;

// template class AbstractFuncOnFunc<long double>;

template class AbstractFuncOnFunc<complexdd>;

// BasicFuncOnFunc

// template class BasicFuncOnFunc<float>;

template class BasicFuncOnFunc<complexf>;

// template class BasicFuncOnFunc<double>;

template class BasicFuncOnFunc<complexd>;

// template class BasicFuncOnFunc<long double>;

template class BasicFuncOnFunc<complexdd>;

// Numpy Ufunc on Func

// template class NumpyUfuncOnFunc<float>;

template class NumpyUfuncOnFunc<complexf>;

// template class NumpyUfuncOnFunc<double>;

template class NumpyUfuncOnFunc<complexd>;

// template class NumpyUfuncOnFunc<long double>;

template class NumpyUfuncOnFunc<complexdd>;

// Torch ANN on Func

// template class TorchFuncOnFunc<float, float>;

// template class TorchFuncOnFunc<float>;

template class TorchFuncOnFunc<complexf>;

// template class TorchFuncOnFunc<double, double>;

// template class TorchFuncOnFunc<double>;

template class TorchFuncOnFunc<complexd>;

// template class TorchFuncOnFunc<long double, long double>;

// template class TorchFuncOnFunc<long double>;

template class TorchFuncOnFunc<complexdd>;

// identityMap instantations
// TODO: consider implementing if other mapping are needed, or not

template BasicFuncOnFunc<complexf> *identityMap<complexf>(std::vector<int> vars, std::vector<int> deriv_orders);

template BasicFuncOnFunc<complexd> 
    *identityMap<complexd>(std::vector<int> vars, std::vector<int> deriv_orders);

template BasicFuncOnFunc<complexdd> 
    *identityMap<complexdd>(std::vector<int> vars, std::vector<int> deriv_orders);

}