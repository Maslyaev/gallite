#pragma once

#include <vector>
#include <map>
#include <functional>

#include "types.hpp"

#include "array/array.hpp"

#include "core/equation.hpp"


namespace gallite::discrepancies{

using namespace gallite::types;

#ifndef unred_info_tuple
#define unred_info_tuple(G) std::tuple<bool, bool, luint, std::pair<G, G>>
// Information about unreduced part: 1 - bool, if unreducible part is even present (e.g. false for BC-based discrepancy) 
//                                   2 - bool, true if apply FFT
//                                   3 - int, number of FFT comp, if 1st is false, it does not matter
//                                   4 - pair of G, location of unreduced part evaluation for consistency conditions
#endif


#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

template <typename T, typename G>
class EvalFunc
{
    private:

    const T *precalculated_additive;
    const std::vector<T> *precalculated_multipliers;
    const std::vector<std::vector<std::pair<uint, luint>>> *parameters_keys;

    const equation::UnreducedPart<T, G> *unreducible_parts;
    const std::map<std::pair<luint, luint>, luint> *param_idxs;
    unred_info_tuple(G) unred_part_info;

    public:

    EvalFunc();

    EvalFunc(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers,
             const std::vector<std::vector<std::pair<uint, luint>>> *parameters_keys,
             const equation::UnreducedPart<T, G> *unreducible_parts,
             const std::map<std::pair<luint, luint>, luint> *param_idxs,
             unred_info_tuple(G) unred_part_info = std::make_tuple<bool, bool, luint, std::pair<G, G>>(false, false, 0, 
                                                                                                       std::make_pair(G(0.),
                                                                                                                      G(0.))));

    T operator()(PARAMARR(T) parameters) const;
};


template <typename T, typename G>
class EvalJacob
{
    private:
    const T *precalculated_additive;
    const std::vector<T> *precalculated_multipliers;
    const std::vector<std::vector<std::pair<uint, luint>>> *parameters_keys;
    const equation::UnreducedPart<T, G> *unreducible_parts;

    const std::map<std::pair<luint, luint>, luint> *param_idxs;
    luint dpi;
    unred_info_tuple(G) unred_part_info;    

    public:

    EvalJacob();

    EvalJacob(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers,
              const std::vector<std::vector<std::pair<uint, luint>>> *parameters_keys,
              const equation::UnreducedPart<T, G> *unreducible_parts,
              const std::map<std::pair<luint, luint>, luint> *param_idxs, luint deriv_param_idx,
              unred_info_tuple(G) unred_part_info = std::make_tuple<bool, bool, luint, std::pair<G, G>>(false, false, 0, 
                                                                                                        std::make_pair<G(0.),
                                                                                                                       G(0.)>));

    T operator()(PARAMARR(T) parameters) const;
};


template <typename T, typename G>
class Discrepancy{
    protected:

    void setGradLambdas();

    void setEvalLambda();

    EvalJacob<T, G> partialDeriv(luint deriv_param_idx);

    public:

    std::vector<T> precalculated_multipliers;     
    T precalculated_additive = static_cast <T> (0);
    std::map<std::pair<luint, luint>, luint> param_idxs;

    std::vector<std::vector<std::pair<uint, luint>>> parameters_keys;
    const equation::UnreducedPart<T, G> *unreducible_parts; // Unreducible parts have to be separated from equations.
    unred_info_tuple(G) unred_part_info;

    EvalFunc<T, G> eval_lambda;
    std::vector<EvalJacob<T, G>> grad_lambdas;

    Discrepancy();

    void constructParamIdxs(std::map<uint, fourier::CorrectedFourierSeries<T, G>> solution_series);

    T eval(PARAMARR(T) parameters);

    T diff(PARAMARR(T) parameters, luint param_idx);

    void createLambdas();

    EvalFunc<T, G>& getEvalLambda(); //  const

    std::vector<EvalJacob<T, G>>& getGradLambda(); //  const
};


template <typename T, typename G>
class OperatorDiscrepancy : public Discrepancy<T, G>{
    public:
    OperatorDiscrepancy();

    OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, luint harmonic_idx,
                        const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                        const equation::Equation<T, G>& input_equation,
                        const prod::Domain1D<G>& domain);
};


template <typename T, typename G>
class ConsistencyDiscrepancy : public Discrepancy<T, G>{
    std::pair<G, G> loc;

    public:
    ConsistencyDiscrepancy();

    ConsistencyDiscrepancy(const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                           const equation::Equation<T, G>& input_equation,
                           std::pair<G, G> loc, const prod::Domain1D<G>& domain); // TODO: refactor loc into <luint, luint> 
};


template <typename T, typename G>
class InitialCondDiscrepancy : public Discrepancy<T, G>{
    // T equalizing_multiplier;
    unred_info_tuple(G) unred_part_info = std::make_tuple(0, 0, 0, std::make_pair(G(0.), G(0.)));
    equation::UnreducedPart<T, G> unreducible_parts = equation::UnreducedPart<T, G>();
    
    public:
    InitialCondDiscrepancy();

    InitialCondDiscrepancy(const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                           uint var, uint ord, G loc, T val); // , T equalizing_multiplier = T(50.)
};


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
class NonlinearSolvable{
    std::vector<discrepancy_type> func;
    std::vector<std::vector<jacob_type>> jacobian;

    std::vector<equation::UnreducedPart<T, G>*> updatables;

    std::function<array::Array<T>(int, int)> param_multipl_funcs; // std::vector<> But why is vector here?

    // ADD POINTER TO UPDATABLE OBJ, AFFECTING FUNC & JACOBIAN

    public:

    luint fsize;    

    NonlinearSolvable();

    NonlinearSolvable(std::vector<discrepancy_type>& func,
                      std::vector<std::vector<jacob_type>>& jacobian,
                      std::function<array::Array<T>(int, int)> param_multipl_funcs, // std::vector<
                      std::vector<equation::UnreducedPart<T, G> *> updatable_objs = std::vector<equation::UnreducedPart<T, G> *>());

    void update();

    void recalcValues(array::Array<T>& prev_vals, const array::Array<T> params) const;

    void recalcValues(array::Array<T>& prev_vals, const array::Array<T> params, const std::vector<luint> idxs) const;

    void recalcJacobian(array::Array<T>& prev_vals, const array::Array<T> params) const;

    void recalcJacobian(array::Array<T>& prev_vals, const array::Array<T> params, 
                        const std::vector<luint> discr_idxs, const std::vector<luint> var_idxs) const;

    array::Array<T> getParamMultipliers(const uint epoch, const uint epoch_max) const;
};

}