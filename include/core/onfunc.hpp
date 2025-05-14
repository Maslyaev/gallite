#pragma once

#include <iostream>

#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <string>
#include <memory>

#include <Python.h>

#include "basisfunc/fourier.hpp"
#include "pythontools/pyonfunc.hpp"

namespace gallite::onfunc
{

template <typename T>
const std::function<T(T)> mapUfuncsCallable(const char *name); // static 

template <typename T>
const std::function<T(T)> mapUfuncsDerivs(const char * name); // static 


template <typename T> 
class AbstractCoeff
{
    private:
    using calltype = T;

    calltype func; // const 

    public:
    
    AbstractCoeff();

    // AbstractCoeff(calltype func);

    virtual T operator()(const T arg = 0) const; // const!
};

template <typename T> 
class LambdaCoeff : public AbstractCoeff<T>
{
    private:
    using calltype = std::function<T(T)>;

    calltype func; // const 

    public:
    LambdaCoeff();

    LambdaCoeff(calltype func);

    ~LambdaCoeff();

    T operator()(const T arg) const override; // const!
};

template <typename T>
std::unique_ptr<LambdaCoeff<T>> noEvalCoeff();

template <typename T>
class PyCallableCoeff : public AbstractCoeff<T>
{
    private:
    using calltype = PyObject*;

    calltype func; // const

    public:
    PyCallableCoeff();

    PyCallableCoeff(calltype func);

    ~PyCallableCoeff();

    T operator()(const T arg) const override; // const!
};


template <typename T> // Is abstract class necessary
class GenericFuncOnFunc
{
    protected:
    using calltype = std::function<T(std::vector<T>)>;
    std::pair<T, T> indep_val_linear_func = std::pair<T, T>(T(1.), T(0.));

    const std::vector<int> vars;
    const std::vector<int> deriv_orders;

    // const calltype func;
    // std::map<std::pair<int, int>, calltype> dfuncs;

    public:

    bool is_identity;

    GenericFuncOnFunc();

    GenericFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, bool is_identity = false); //  = 0 virtual ~
    //  calltype func, std::vector<calltype> dfuncs, 

    // void setIndepValLinearFunc(T a, T b);

    void checkIntegrity(const int dfuncs_size); // virtual  = 0
    
    T operator()(const std::vector<T> arg) const; // = 0 = 0 virtual 

    T getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const; // = 0 virtual   = 0
};


template <typename T>
class NumpyUfuncOnFunc : public GenericFuncOnFunc<T>
{
    using calltype = std::function<T(T)>;

    // const std::vector<int> vars;
    // const std::vector<int> deriv_orders;

    calltype func;
    std::map<std::pair<int, int>, calltype> dfuncs;

    public:

    NumpyUfuncOnFunc();

    NumpyUfuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, PyObject* func, 
                     PyObject* numpy, bool is_identity = false);

    T operator()(const std::vector<T> arg) const;

    T getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const;
};


template <typename T>
class TorchFuncOnFunc : public GenericFuncOnFunc<T>
{
    // Placeholder logic, TODO: implement interface to python's torch nn sequentials/lists
    using calltype = pyonfuncs::TorchNNFunc<T>;

    // const std::vector<int> vars;
    // const std::vector<int> deriv_orders;

    const calltype func;
    std::map<std::pair<int, int>, int> dfuncs;
    const int nn_output_idx;

    public:

    // bool is_identity = false;

    TorchFuncOnFunc();

    TorchFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, calltype func, 
                    int nn_output_idx, bool is_identity = false); //   std::vector<calltype> dfuncs

    T operator()(const std::vector<T> arg) const;

    T getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const;
};


template <typename T>
class BasicFuncOnFunc : public GenericFuncOnFunc<T>
{
    using calltype = std::function<T(std::vector<T>)>;

    // const std::vector<int> vars;
    // const std::vector<int> deriv_orders;

    const calltype func;
    std::map<std::pair<int, int>, calltype> dfuncs;

    public:

    // bool is_identity;    

    BasicFuncOnFunc();

    BasicFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, calltype func,
                    std::vector<calltype> dfuncs, bool is_identity = false);

    // void checkIntegrity();

    // void setSeries(std::map<int, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(const std::vector<T> arg) const;

    T getDeriv(const std::vector<T> arg, const int var, const int param_idx) const;
};


template <typename T>
BasicFuncOnFunc<T> identityMap(std::vector<int> vars, std::vector<int> deriv_orders);

} // namespace gallite::onfunc