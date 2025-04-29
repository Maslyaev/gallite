#pragma once

#include <iostream>

#include <complex>
#include <functional>
#include <vector>
#include <map>
#include <string>

#include <Python.h>

#include "basisfunc/fourier.hpp"
#include "pythontools/pyonfunc.hpp"

namespace gallite::onfunc
{


template <typename T, typename G> // Is abstract class necessary
class GenericFuncOnFunc
{
    protected:
    using calltype = std::function<T(std::vector<T>)>;

    const std::vector<char> vars;
    const std::vector<int> deriv_orders;

    // const calltype func;
    // std::map<std::pair<char, int>, calltype> dfuncs;

    public:

    bool is_identity;

    GenericFuncOnFunc();

    GenericFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders,bool is_identity = false); //  = 0 virtual ~
    //  calltype func, std::vector<calltype> dfuncs, 

    void checkIntegrity(int dfuncs_size); // virtual  = 0
    
    T operator()(std::vector<T> arg) const; // = 0 = 0 virtual 

    T get_deriv(std::vector<T> arg, int var_idx, int param_num) const; // = 0 virtual   = 0
};

template <typename T, typename G>
class NumpyUfuncOnFunc : public GenericFuncOnFunc<T, G>
{
    using calltype = std::function<T(T)>;

    // const std::vector<char> vars;
    // const std::vector<int> deriv_orders;

    calltype func;
    std::map<std::pair<char, int>, calltype> dfuncs;

    NumpyUfuncOnFunc();

    NumpyUfuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, PyObject* func, 
                     PyObject* numpy, bool is_identity = false);

    T operator()(std::vector<T> arg) const;

    T get_deriv(std::vector<T> arg, int var_idx, int param_num) const;
};

template <typename T, typename G>
class TorchFuncOnFunc : public GenericFuncOnFunc<T, G>
{
    // Placeholder logic, TODO: implement interface to python's torch nn sequentials/lists
    using calltype = pyonfuncs::TorchNNFunc<T>;

    // const std::vector<char> vars;
    // const std::vector<int> deriv_orders;

    const calltype func;
    std::map<std::pair<char, int>, int> dfuncs;
    const int nn_output_idx;

    public:

    // bool is_identity = false;

    TorchFuncOnFunc();

    TorchFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                    int nn_output_idx, bool is_identity = false); //   std::vector<calltype> dfuncs

    T operator()(std::vector<T> arg) const;

    T get_deriv(std::vector<T> arg, int var_idx, int param_num) const;
};

template <typename T, typename G>
class BasicFuncOnFunc : public GenericFuncOnFunc<T, G>
{
    using calltype = std::function<T(std::vector<T>)>;

    // const std::vector<char> vars;
    // const std::vector<int> deriv_orders;

    const calltype func;
    const std::map<std::pair<char, int>, calltype> dfuncs;

    public:

    // bool is_identity;    

    BasicFuncOnFunc();

    BasicFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func,
                    std::vector<calltype> dfuncs, bool is_identity = false);

    // void checkIntegrity();

    // void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(const std::vector<T> arg) const;

    T getDeriv(const std::vector<T> arg, const char var, const int param_idx) const;
};

template <typename T, typename G>
BasicFuncOnFunc<T, G> identityMap(std::vector<char> vars, std::vector<int> deriv_orders);

} // namespace gallite::onfunc