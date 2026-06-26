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
#include "basisfunc/prod.hpp"
#include "pythontools/pyonfunc.hpp"

typedef unsigned int uint;
typedef long unsigned int luint;

namespace gallite::onfunc
{

template <typename T>
const std::function<T(T)> mapUfuncsCallable(const char *name);

template <typename T>
const std::function<T(T)> mapUfuncsDerivs(const char * name);

template <typename T> 
class AbstractCoeff
{
    private:
    using calltype = T;

    calltype raw_func;

    protected:
    array::Array<T> quad_points_val, grid_points_val, discont_based_val;
    std::function<T(std::tuple<luint, luint>)> coeff_quad_points, coeff_main_nodes, coeff_discont_based;

    std::function<T(const T)> func;

    public:
    AbstractCoeff();

    array::Array<T> getGridVals(bool for_fft);

    virtual std::function<T(const T)>& getEvalFunc();

    virtual void setIndepFuncRecalcParams(T a = T(1.), T b = T(0.));

    virtual T operator()(const T arg = 0) const; // virtual

    void setValuesOnDomain(const prod::Domain1D<T>& domain, bool include_discont = false, T eps = T(1E-7)); // virtual 

    std::function<T(std::tuple<luint, luint>)> callOnDomain(int mode, bool for_fft = false);
};

template <typename T>
class LambdaCoeff : public AbstractCoeff<T>
{
    private:
    using calltype = std::function<T(const T)>;

    calltype raw_func;

    public:
    LambdaCoeff();

    LambdaCoeff(calltype raw_func);

    ~LambdaCoeff();

    std::function<T(const T)>& getEvalFunc() override;

    void setIndepFuncRecalcParams(T a = T(1.), T b = T(0.)) override;

    T operator()(const T arg) const override;
};

template <typename T>
LambdaCoeff<T>* noEvalCoeff();

template <typename T>
class PyCallableCoeff : public AbstractCoeff<T>
{
    private:
    using calltype = PyObject*;

    calltype raw_func;

    public:
    PyCallableCoeff();

    PyCallableCoeff(calltype raw_func);

    ~PyCallableCoeff();

    std::function<T(const T)>& getEvalFunc() override;    

    void setIndepFuncRecalcParams(T a = T(1.), T b = T(0.)) override;

    T operator()(const T arg) const override;
};


template <typename T> // Is abstract class necessary
class AbstractFuncOnFunc
{
    protected:
    using calltype = std::function<T(std::vector<T>)>;
    std::pair<T, T> indep_val_linear_func = std::pair<T, T>(T(1.), T(0.));

    const std::vector<uint> vars;
    const std::vector<uint> deriv_orders;

    public:

    const bool is_identity;

    AbstractFuncOnFunc();

    AbstractFuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, bool is_identity = false); //  = 0 virtual ~

    void checkIntegrity(luint dfuncs_size); // virtual  = 0
    
    virtual T operator()(const std::vector<T> arg) const ; // = 0 = 0 virtual 

    virtual T getDeriv(const std::vector<T> arg, uint var_idx, uint deriv_key) const; // = 0 virtual   = 0
};


template <typename T>
class NumpyUfuncOnFunc : public AbstractFuncOnFunc<T>
{
    using calltype = std::function<T(T)>;

    calltype func;
    std::map<std::pair<uint, uint>, calltype> dfuncs;

    public:

    NumpyUfuncOnFunc();

    NumpyUfuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, PyObject* func, 
                     bool is_identity = false);

    T operator()(const std::vector<T> arg) const override;

    T getDeriv(const std::vector<T> arg, uint var_idx, uint deriv_key) const override;
};


template <typename T>
class TorchFuncOnFunc : public AbstractFuncOnFunc<T>
{
    // Placeholder logic, TODO: implement interface to python's torch nn sequentials/lists
    using calltype = pyonfuncs::TorchNNFunc<T>;

    const calltype func;
    std::map<std::pair<uint, uint>, uint> dfuncs;
    const uint nn_output_idx;

    public:

    TorchFuncOnFunc();

    TorchFuncOnFunc(std::vector<uint> vars,
                    std::vector<uint> deriv_orders,
                    calltype func, uint nn_output_idx, bool is_identity = false);

    T operator()(const std::vector<T> arg) const override;

    T getDeriv(const std::vector<T> arg, uint var, uint deriv_key) const override;
};


template <typename T>
class BasicFuncOnFunc : public AbstractFuncOnFunc<T>
{
    using calltype = std::function<T(std::vector<T>)>;

    const calltype func;
    std::map<std::pair<uint, uint>, calltype> dfuncs;

    public:

    BasicFuncOnFunc();

    BasicFuncOnFunc(std::vector<uint> vars, std::vector<uint> deriv_orders, calltype func,
                    std::vector<calltype> dfuncs, bool is_identity = false);

    // void checkIntegrity();

    // void setSeries(std::map<int, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(const std::vector<T> arg) const override;

    T getDeriv(const std::vector<T> arg, uint var, uint deriv_key) const override;
};


template <typename T>
BasicFuncOnFunc<T> *identityMap(std::vector<uint> vars, std::vector<uint> deriv_orders);

} // namespace gallite::onfunc