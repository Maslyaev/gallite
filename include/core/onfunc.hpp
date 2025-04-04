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
    public:
    
    virtual ~AbstractFuncOnFunc(){};

    virtual void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series) = 0;
    
    virtual T operator()(T arg) = 0;

    virtual T get_deriv(T arg, int var_idx, int param_num) = 0;
};

template <typename T, typename G>
class TorchFuncOnFunc : AbstractFuncOnFunc<T, G>
{
    using calltype = std::function<T(T)>;

    bool is_identity(false);

    std::vector<char> vars;
    std::vector<int> deriv_ord;

    calltype func;
    std::vector<calltype> dfuncs;
    std::map<char, fourier::CorrectedFourierSeries<T, G>> *series;

    public:

    TorchFuncOnFunc();

    TorchFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                    std::vector<calltype> dfuncs);

    void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(T arg);

    T get_deriv(T arg, int var_idx, int param_num);
};

template <typename T, typename G>
class BasicFuncOnFunc : AbstractFuncOnFunc<T, G>
{
    using calltype = std::function<T(T)>;

    bool is_identity;

    std::vector<char> vars;
    std::vector<int> deriv_ord;

    calltype func;
    std::vector<calltype> dfuncs;
    std::map<char, fourier::CorrectedFourierSeries<T, G>> *series;

    public:

    BasicFuncOnFunc();

    BasicFuncOnFunc(std::vector<char> vars, std::vector<int> deriv_orders, calltype func, 
                    std::vector<calltype> dfuncs, bool is_identity = false);

    void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *series);

    T operator()(T arg);

    T getDeriv(T arg,  char var, int param_num);
};

template<typename T, typename G>
BasicFuncOnFunc<T, G> identityMap(std::vector<char> vars, std::vector<int> deriv_orders);

} // namespace name


