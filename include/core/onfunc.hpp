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

template <typename T, typename G> // Is abstract class necessary
class AbstractFuncOnFunc {
    using calltype = std::function<T(std::vector<T>)>;

    std::vector<char> vars;
    std::vector<int> deriv_orders;

    calltype func;
    std::map<std::pair<char, int>, calltype> dfuncs;

    public:

    bool is_identity;

    AbstractFuncOnFunc();

    AbstractFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                       std::vector<calltype> dfuncs, bool is_identity = false); //  = 0 virtual ~

    void checkIntegrity(); // virtual  = 0
    
    T operator()(std::vector<T> arg) const; // = 0 = 0 virtual 

    T get_deriv(std::vector<T> arg, int var_idx, int param_num) const; // = 0 virtual   = 0
};

template <typename T, typename G>
class TorchFuncOnFunc : public AbstractFuncOnFunc<T, G>
{
    // Placeholder logic, TODO: implement interface to python's torch nn sequentials/lists
    using calltype = std::function<T(std::vector<T>)>;

    std::vector<char> vars;
    std::vector<int> deriv_ord;

    calltype func;
    std::vector<calltype> dfuncs;
    // std::map<char, fourier::CorrectedFourierSeries<T, G>> *series;

    public:

    bool is_identity = false;

    TorchFuncOnFunc();

    TorchFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                    std::vector<calltype> dfuncs);

    // void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(std::vector<T> arg) const;

    T get_deriv(std::vector<T> arg, int var_idx, int param_num) const;
};

template <typename T, typename G>
class BasicFuncOnFunc : public AbstractFuncOnFunc<T, G>
{
    using calltype = std::function<T(std::vector<T>)>;

    std::vector<char> vars;
    std::vector<int> deriv_orders;

    calltype func;
    std::map<std::pair<char, int>, calltype> dfuncs;
    // std::map<char, fourier::CorrectedFourierSeries<T, G>> *series;

    public:

    bool is_identity;    

    BasicFuncOnFunc();

    BasicFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                    std::vector<calltype> dfuncs, bool is_identity = false);

    // void checkIntegrity();

    // void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(std::vector<T> arg) const;

    T getDeriv(std::vector<T> arg,  char var, int param_idx) const;
};

template<typename T, typename G>
BasicFuncOnFunc<T, G> identityMap(std::vector<char> vars, std::vector<int> deriv_orders);

} // namespace name


