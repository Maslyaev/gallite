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

namespace gallite::onfunc
{

template <typename T>
const std::function<T(T)> mapUfuncsCallable(const char *name); // static 

template <typename T>
const std::function<T(T)> mapUfuncsDerivs(const char * name); // static 

// template <typename T, typename G> // avoid typename G, if possible
// class GridEvaluatedCoeff
// {
//     array::Array<T> coeff_vals_legendre;
//     // 2D arr, [i, j] - coefficients, evaluated at j-th root of Legendre polynomial in subdomain i. Size: n_subdomains x legendre_poly_order

//     std::pair<T, T> limits;

//     array::Array<T> point_based_diffs; 
//     // 2D arr, [i, j] - coefficients, evaluated at +- eps from the heaviside function departure points;

//     // prod::Domain1D<G>* domain;

//     public:

//     GridEvaluatedCoeff();

//     GridEvaluatedCoeff(AbstractCoeff<T>* coeff, prod::Domain1D<G>* domain, bool include_pbd = false, G eps = 1E-7);

//     // Consider implementing separate eval on domain func

//     T operator()(std::tuple<int, int> arg);

//     // T operator()(G arg);
// };

template <typename T> 
class AbstractCoeff
{
    private:
    using calltype = T;

    // std::pair<T, T> indep_func_recalc = std::pair<G, G>(G(1.), G(0.));
    calltype raw_func;

    protected:
    array::Array<T> quad_points_val, grid_points_val, discont_based_val;
    std::function<T(std::tuple<int, int>)> coeff_quad_points, coeff_init_end, coeff_discont_based;

    std::function<T(const T)> func;

    public:
    AbstractCoeff();

    array::Array<T>& getGridVals();

    virtual std::function<T(const T)>& getEvalFunc();

    virtual void setIndepFuncRecalcParams(T a = T(1.), T b = T(0.));

    virtual T operator()(const T arg = 0) const; // virtual

    void setValuesOnDomain(const prod::Domain1D<T>& domain, bool include_discont = false, T eps = T(1E-7)); // virtual 

    std::function<T(std::tuple<int, int>)> callOnDomain(int mode);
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

    // void setValuesOnDomain(const prod::Domain1D<T>& domain, bool include_discont = false, T eps = T(1E-7)) override;

    // std::function<T(std::tuple<int, int>)> callOnDomain(int mode) override;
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

    // void setValuesOnDomain(const prod::Domain1D<T>& domain, bool include_discont = false, T eps = T(1E-7)) override;

    // std::function<T(std::pair<int, int>)> callOnDomain(int mode) override;
};


template <typename T> // Is abstract class necessary
class AbstractFuncOnFunc
{
    protected:
    using calltype = std::function<T(std::vector<T>)>;
    std::pair<T, T> indep_val_linear_func = std::pair<T, T>(T(1.), T(0.));

    const std::vector<int> vars;
    const std::vector<int> deriv_orders;

    public:

    const bool is_identity;

    AbstractFuncOnFunc();

    AbstractFuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, bool is_identity = false); //  = 0 virtual ~

    void checkIntegrity(const int dfuncs_size); // virtual  = 0
    
    virtual T operator()(const std::vector<T> arg) const ; // = 0 = 0 virtual 

    virtual T getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const; // = 0 virtual   = 0
};


template <typename T>
class NumpyUfuncOnFunc : public AbstractFuncOnFunc<T>
{
    using calltype = std::function<T(T)>;

    calltype func;
    std::map<std::pair<int, int>, calltype> dfuncs;

    public:

    NumpyUfuncOnFunc();

    NumpyUfuncOnFunc(std::vector<int> vars, std::vector<int> deriv_orders, PyObject* func, 
                     PyObject* numpy, bool is_identity = false);

    T operator()(const std::vector<T> arg) const override;

    T getDeriv(const std::vector<T> arg, const int var_idx, const int param_num) const override;
};


template <typename T>
class TorchFuncOnFunc : public AbstractFuncOnFunc<T>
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

    T operator()(const std::vector<T> arg) const override;

    T getDeriv(const std::vector<T> arg, const int var, const int deriv_key) const override;
};


template <typename T>
class BasicFuncOnFunc : public AbstractFuncOnFunc<T>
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

    T operator()(const std::vector<T> arg) const override;

    T getDeriv(const std::vector<T> arg, const int var, const int param_idx) const override;
};


template <typename T>
BasicFuncOnFunc<T> *identityMap(std::vector<int> vars, std::vector<int> deriv_orders);

} // namespace gallite::onfunc