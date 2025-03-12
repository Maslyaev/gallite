#pragma once

#include <vector>
#include <map>
#include <functional>

#include "array/array.hpp"
#include "core/equation.hpp"

namespace gallite::discrepancies{

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

template <typename T>
class EvalFunc
{
    private:

    public:

    const std::vector<T> *precalculated_multipliers;
    const T *precalculated_additive;
    const std::map<std::pair<char, int>, int> *param_idxs;

    const std::vector<std::vector<std::pair<char, int>>> *parameters_keys;
    const std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> *unrewritable_parts;

    EvalFunc();

    EvalFunc(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers, 
             const std::vector<std::vector<std::pair<char, int>>> *parameters_keys, 
             const std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> *unrewritable_parts, 
             const std::map<std::pair<char, int>, int> *param_idxs);

    T operator()(PARAMARR(T) parameters) const;
};


template <typename T>
class EvalJacob
{
    private:

    int dpi;

    const std::vector<T> *precalculated_multipliers;
    const T *precalculated_additive;
    const std::map<std::pair<char, int>, int> *param_idxs;

    const std::vector<std::vector<std::pair<char, int>>> *parameters_keys;
    const std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> *unrewritable_parts;

    public:

    EvalJacob();

    EvalJacob(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers,
              const std::vector<std::vector<std::pair<char, int>>> *parameters_keys,
              const std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> *unrewritable_parts,
              const std::map<std::pair<char, int>, int> *param_idxs, int deriv_param_idx);

    T operator()(PARAMARR(T) parameters) const;
};


template <typename T, typename G>
class Discrepancy{
    protected:

    void setGradLambdas();

    void setEvalLambda();

    EvalJacob<T> partialDeriv(int deriv_param_idx);

    public:

    std::vector<T> precalculated_multipliers;     
    T precalculated_additive = static_cast <T> (0);
    std::map<std::pair<char, int>, int> param_idxs;

    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    EvalFunc<T> eval_lambda;
    std::vector<EvalJacob<T>> grad_lambdas;

    Discrepancy();

    void constructParamIdxs(const equation::Equation<T, G>& input_equation);

    T eval(PARAMARR(T) parameters);

    T diff(PARAMARR(T) parameters, int param_idx);

    void createLambdas();

    EvalFunc<T>& getEvalLambda(); //  const

    std::vector<EvalJacob<T>>& getGradLambda(); //  const
};


template <typename T, typename G>
class OperatorDiscrepancy : public Discrepancy<T, G>{
    public:
    OperatorDiscrepancy();

    OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, int harmonic_idx,
                        const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                        const equation::Equation<T, G>& input_equation,
                        const prod::Domain1D<G>& domain);
};


template <typename T, typename G>
class ConsistencyDiscrepancy : public Discrepancy<T, G>{
    std::pair<G, G> loc;

    public:
    ConsistencyDiscrepancy();

    ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                           const equation::Equation<T, G>& input_equation,
                           std::pair<G, G> loc);
};


template <typename T, typename G>
class InitialCondDiscrepancy : public Discrepancy<T, G>{
    public:
    InitialCondDiscrepancy();

    InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                           const equation::Equation<T, G>& input_equation, char var, int ord, G loc, T val
                           );
};

}