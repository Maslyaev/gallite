#include <vector>
#include <map>
#include <functional>
#include <tuple>
#include <numeric>
#include <iostream>
#include <cmath>

#include "array/array.hpp"
#include "core/equation.hpp"

#include "core/discrepancies.hpp"

typedef unsigned int uint;
typedef long unsigned int luint;

typedef long double ldouble;
typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

namespace gallite::discrepancies{

#ifndef unred_info_tuple
#define unred_info_tuple(G) std::tuple<bool, bool, luint, std::pair<G, G>>
#endif

// Information about unreduced part: 1 - bool, if unreducible part is even present (e.g. false for BC-based discrepancy) 
//                                   2 - bool, true if apply FFT
//                                   3 - long unsigned int, number of FFT comp, if 1st is false, it does not matter
//                                   4 - G, location of unreduced part evaluation

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

template <typename T, typename G>
EvalFunc<T, G>::EvalFunc(){}

template <typename T, typename G>
EvalFunc<T, G>::EvalFunc(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers, 
                         const std::vector<std::vector<std::pair<uint, luint>>> *parameters_keys, 
                         const equation::UnreducedPart<T, G> *unreducible_parts,
                         const std::map<std::pair<luint, luint>, luint> *param_idxs,
                         unred_info_tuple(G) unred_part_info)
: precalculated_additive(precalculated_additive), 
  precalculated_multipliers(precalculated_multipliers),
  parameters_keys(parameters_keys),
  unreducible_parts(unreducible_parts),
  param_idxs(param_idxs),
  unred_part_info(unred_part_info)
{}

template <typename T, typename G>
T EvalFunc<T, G>::operator()(PARAMARR(T) parameters) const
{

    T value = *precalculated_additive;
    for (luint precalc_idx = 0; precalc_idx < (*precalculated_multipliers).size(); precalc_idx++)
    {
        T params_vals = static_cast <T> (1.);
        for (auto const& param_pair : (*parameters_keys).at(precalc_idx))
            params_vals *= parameters.at((*param_idxs).at(param_pair));

        value += (*precalculated_multipliers).at(precalc_idx) * params_vals;
    }

    if (std::get<0>(unred_part_info)) // Check if unreducible part is even present. I.e. not BC-based one 
    {
        if (std::get<1>(unred_part_info)) // Check, if the discrepancy uses FFT (only for operator ones)
        {
            value += unreducible_parts->getFourier(std::get<2>(unred_part_info));
        }
        else
        {
            value += unreducible_parts->compute(std::get<3>(unred_part_info).second) -
                     unreducible_parts->compute(std::get<3>(unred_part_info).first);
        }
    }

    return value;
}

template <typename T, typename G>
EvalJacob<T, G>::EvalJacob(){}

template <typename T, typename G>
EvalJacob<T, G>::EvalJacob(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers,
                           const std::vector<std::vector<std::pair<uint, luint>>> *parameters_keys,
                           const equation::UnreducedPart<T, G> *unreducible_parts,
                           const std::map<std::pair<luint, luint>, luint> *param_idxs, luint deriv_param_idx,
                           unred_info_tuple(G) unred_part_info)
: precalculated_additive(precalculated_additive),
  precalculated_multipliers(precalculated_multipliers),
  parameters_keys(parameters_keys),
  unreducible_parts(unreducible_parts),
  param_idxs(param_idxs),
  dpi(deriv_param_idx),
  unred_part_info(unred_part_info)
{}


template <typename T, typename G>
T EvalJacob<T, G>::operator()(PARAMARR(T) parameters) const 
{

    T sum = static_cast <T> (0.);
    for (luint multipl_idx = 0; multipl_idx < (*parameters_keys).size(); multipl_idx++)
    {
        T multipler_based_sum = static_cast <T> (0.);
        for (luint param_idx = 0; param_idx < (*parameters_keys)[multipl_idx].size(); param_idx++)
        {
            std::pair<luint, luint> param_pair_idx;
            for (auto const& [param_pair_idx_internal, param_idx_internal] : *param_idxs)
            {
                if (param_idx_internal == dpi)
                {
                    param_pair_idx = param_pair_idx_internal;
                    break;
                }
            }
                
            if ((*parameters_keys)[multipl_idx][param_idx].first  != param_pair_idx.first ||
                (*parameters_keys)[multipl_idx][param_idx].second != param_pair_idx.second)
                continue;
            
            T multiplier_val = (*precalculated_multipliers)[multipl_idx];
            for (luint other_param_idx = 0; other_param_idx < (*parameters_keys)[multipl_idx].size(); other_param_idx++)
            {
                if (other_param_idx == param_idx)
                    continue;

                multiplier_val *= parameters.at((*param_idxs).at((*parameters_keys)[multipl_idx][other_param_idx]));
            }
            multipler_based_sum += multiplier_val; 
        }
        sum += multipler_based_sum;
    }

    if (std::get<0>(unred_part_info)) // Check if unreducible part is even present. I.e. not BC-based one 
    {
        if (std::get<1>(unred_part_info)) // Check, if the discrepancy uses FFT (only for operator ones)
            sum += unreducible_parts->getDerivFourier(std::get<2>(unred_part_info), dpi);
        else
            sum += unreducible_parts->computeDeriv(std::get<3>(unred_part_info).second, dpi) -
                   unreducible_parts->computeDeriv(std::get<3>(unred_part_info).first, dpi);
    }

    return sum;
}


template <typename T, typename G>
Discrepancy<T, G>::Discrepancy(){}


template <typename T, typename G>
void Discrepancy<T, G>::constructParamIdxs(std::map<uint, fourier::CorrectedFourierSeries<T, G>> solution_series)
{
    this->param_idxs = std::map<std::pair<luint, luint>, luint>();
    luint global_idx = 0;
    for (auto const& [key, series] : solution_series)
    {
        luint param_num = series.getParamCount();
        for (luint series_param_idx = 0; series_param_idx < param_num; series_param_idx++)
        {
            this->param_idxs.emplace(std::make_pair(key, series_param_idx), global_idx);
            global_idx++;
        }
    }
}


template <typename T, typename G>
void Discrepancy<T, G>::setGradLambdas()
{
    this->grad_lambdas.reserve(param_idxs.size());

    for (luint deriv_param_idx = 0; deriv_param_idx < param_idxs.size(); deriv_param_idx++)
    {
        grad_lambdas.push_back(this->partialDeriv(deriv_param_idx));
    }
}


template <typename T, typename G>
void Discrepancy<T, G>::setEvalLambda()
{
    if (precalculated_multipliers.size() != parameters_keys.size())
    {
        std::cout << "Parameters number:" << precalculated_multipliers.size() << " vs " << this->parameters_keys.size() << '\n';
        throw std::runtime_error{"Mismatch of param multipliers & their keys."};
    }

    this->eval_lambda = EvalFunc<T, G>(&(this->precalculated_additive), &(this->precalculated_multipliers),
                                       &(this->parameters_keys), this->unreducible_parts,
                                       &(this->param_idxs), this->unred_part_info);
}


template <typename T, typename G>
EvalJacob<T, G> Discrepancy<T, G>::partialDeriv(luint deriv_param_idx)
{
    return EvalJacob<T, G>(&(this->precalculated_additive), &(this->precalculated_multipliers),
                           &(this->parameters_keys), this->unreducible_parts,
                           &(this->param_idxs), deriv_param_idx, 
                           this->unred_part_info);
}


template <typename T, typename G>
T Discrepancy<T, G>::eval(PARAMARR(T) parameters)
{
    return this->eval_lambda(parameters);
}


template <typename T, typename G>
T Discrepancy<T, G>::diff(PARAMARR(T) parameters, luint param_idx)
{
    return this->grad_lambdas.at(param_idx)(parameters);
}

template <typename T, typename G>
void Discrepancy<T, G>::createLambdas()
{
    this->setEvalLambda();
    this->setGradLambdas();
}

template <typename T, typename G>
EvalFunc<T, G>& Discrepancy<T, G>::getEvalLambda()
{
    return this->eval_lambda;
}

template <typename T, typename G>
std::vector<EvalJacob<T, G>>& Discrepancy<T, G>::getGradLambda()
{
    return this->grad_lambdas;
}


template <typename T, typename G>
OperatorDiscrepancy<T, G>::OperatorDiscrepancy(){}

template <typename T, typename G>
OperatorDiscrepancy<T, G>::OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, luint harmonic_idx,
                                               const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                                               const equation::Equation<T, G>& input_equation, const prod::Domain1D<G>& domain)
{
    this->constructParamIdxs(series);
    this->parameters_keys = input_equation.getParametersKeys();

    auto precalc = input_equation.getODParamMultipliers(basis_exp, harmonic_idx, series, 
                                                        this->parameters_keys, domain);
    
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;
        
    this->unred_part_info = std::make_tuple(1, 1, harmonic_idx, std::make_pair(G(0.), G(0.)));
    this->unreducible_parts = &input_equation.unreduced_part;
}

template <typename T, typename G>
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(){}

template <typename T, typename G>
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     const equation::Equation<T, G>& input_equation, std::pair<G, G> loc)
{
    this->constructParamIdxs(series);

    this->parameters_keys = input_equation.getParametersKeys();
    auto precalc = input_equation.getCParamMultipliers(series, this->parameters_keys, loc.first, loc.second);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;

    this->unred_part_info = std::make_tuple(1, 0, 0, loc);    
    this->unreducible_parts = &input_equation.unreduced_part;
}

template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(){}

template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     uint var, uint ord, G loc, T val) // TODO: implement arbitrary operator form
{
    luint condition_param_count = series.at(var).getParamCount();
    this->parameters_keys.reserve(condition_param_count);
    this->constructParamIdxs(series);

    this->precalculated_additive = -val;
    this->precalculated_multipliers.reserve(condition_param_count);

    for (luint param_idx = 0; param_idx < condition_param_count; param_idx++) // series.at(condition_param_count)
    {
        const std::tuple<std::function<T(G)>, T, uint> factor_comp = series.at(var).getFactor(param_idx, ord);

        if (std::get<2>(factor_comp) == 0)
            this->precalculated_multipliers.push_back(std::get<0>(factor_comp)(loc) *
                                                      static_cast<T>(std::exp(std::get<1>(factor_comp)*loc)));
        else
            this->precalculated_multipliers.push_back(std::get<0>(factor_comp)(loc) *
                                                      static_cast<T>(std::pow(loc, G(std::get<2>(factor_comp)))));

        this->parameters_keys.push_back(std::vector<std::pair<uint, luint>>{std::make_pair(var, param_idx)});
    }
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
NonlinearSolvable<T, G, discrepancy_type, jacob_type>::NonlinearSolvable() {}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
NonlinearSolvable<T, G, discrepancy_type, jacob_type>::NonlinearSolvable(std::vector<discrepancy_type>& func,
                                                                         std::vector<std::vector<jacob_type>>& deriv,
                                                                         std::function<array::Array<T>(int, int)> param_multipl_funcs,
                                                                         std::vector<equation::UnreducedPart<T, G> *> updatable_objs)
: func(func), jacobian(deriv), updatables(updatable_objs), param_multipl_funcs(param_multipl_funcs)
{
    this->fsize = func.size();
}


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
void NonlinearSolvable<T, G, discrepancy_type, jacob_type>::update()
{
    for (luint upd_idx = 0; upd_idx < updatables.size(); upd_idx++)
        (updatables.at(upd_idx))->update();
}


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
void NonlinearSolvable<T, G, discrepancy_type, jacob_type>::recalcValues(array::Array<T>& prev_vals,
                                                                         const array::Array<T> params) const
{
    luint p_size = prev_vals.size();
    luint comp_idx;

    #pragma omp parallel for shared(prev_vals, func, params, p_size) private(comp_idx)
    for (comp_idx = 0; comp_idx < p_size; comp_idx++)
    {  
        prev_vals.at(comp_idx) = func.at(comp_idx)(params);
    }
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
void NonlinearSolvable<T, G, discrepancy_type, jacob_type>::recalcValues(array::Array<T>& prev_vals,
                                                                         const array::Array<T> params,
                                                                         const std::vector<luint> idxs) const
{
    luint p_size = prev_vals.size();
    if (p_size != idxs.size())
        throw std::runtime_error("prev_values array in NonlinearSolvable does not match length of indexes.");
 
    luint comp_idx;

    #pragma omp parallel for shared(prev_vals, func, params, p_size, idxs) private(comp_idx)    
    for (comp_idx = 0; comp_idx < idxs.size(); comp_idx++)
    {  
        prev_vals.at(comp_idx) = func.at(idxs.at(comp_idx))(params);
    }
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
void NonlinearSolvable<T, G, discrepancy_type, jacob_type>::recalcJacobian(array::Array<T>& prev_vals,
                                                                           const array::Array<T> params) const
{
    if (prev_vals.ndim != 2 || params.ndim != 1)
        throw std::runtime_error("Jacobian of discrepances has to be passed as 2d array::Array object \
                                  and params must be passed as a 1D array::Array.");

    luint jacsize = std::accumulate(jacobian.begin(), jacobian.end(),
                                    0, [](luint prev, std::vector<jacob_type> next)
                                       {return prev + next.size();});

    if (prev_vals.size() != jacsize)
    {
        std::cout << prev_vals.size() << " vs " << jacsize << '\n';
        throw std::out_of_range("Size of previously calculated jacobian and the passed eval functions mismatch.");
    }

    luint discr_idx;
    luint j_size = jacobian.size();

    for (luint var_idx = 0; var_idx < j_size; var_idx++)
    {
        // TODO: implement GIL ensurings and releases, if structure of the equation contains pythonic funcs-on-functions
        #pragma omp parallel for shared(prev_vals, var_idx, jacobian, params, j_size) private(discr_idx) 
        for (discr_idx = 0; discr_idx < j_size; discr_idx++)
        {
            T jval = jacobian.at(discr_idx).at(var_idx)(params);
            prev_vals.at({discr_idx, var_idx}) = jval;
        }
    }
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
void NonlinearSolvable<T, G, discrepancy_type, jacob_type>::recalcJacobian(array::Array<T>& prev_vals,
                                                                           const array::Array<T> params,
                                                                           const std::vector<luint> discr_idxs,
                                                                           const std::vector<luint> var_idxs) const
{
    if (prev_vals.ndim != 2 || params.ndim != 1)
        throw std::runtime_error("Jacobian of discrepances has to be passed as 2d array::Array object \
                                  and params must be passed as a 1D array::Array.");

    if (discr_idxs.size() != var_idxs.size())
    {
        std::cout << discr_idxs.size() << " vs " << var_idxs.size() << '\n';
        throw std::out_of_range("Lengths of vectors of equations and parameters indexes mismatch.");
    }    

    if (prev_vals.shape.at(0) != var_idxs.size())
    {
        std::cout << prev_vals.shape.at(0) << " vs " << var_idxs.size() << '\n';
        throw std::out_of_range("Size of previously calculated jacobian at dim 0 and the passed eval functions idxs mismatch.");
    }    

    if (prev_vals.shape.at(1) != var_idxs.size())
    {
        std::cout << prev_vals.shape.at(1) << " vs " << var_idxs.size() << '\n';
        throw std::out_of_range("Size of previously calculated jacobian at dim 1 and the passed eval functions idxs mismatch.");
    }

    luint discr_idx;

    for (luint var_idx = 0; var_idx < var_idxs.size(); var_idx++)
    {
        // TODO: implement GIL ensurings and releases, if structure of the equation contains pythonic funcs-on-functions
        #pragma omp parallel for shared(prev_vals, var_idx, jacobian, params, var_idxs, discr_idxs) private(discr_idx) // j_size,  
        for (discr_idx = 0; discr_idx < discr_idxs.size(); discr_idx++)
        {
            T jval = jacobian.at(discr_idxs.at(discr_idx)).at(var_idxs.at(var_idx))(params);
            prev_vals.at({discr_idx, var_idx}) = jval;
        }
    }
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> NonlinearSolvable<T, G, discrepancy_type, jacob_type>::getParamMultipliers(const uint epoch, 
                                                                                           const uint epoch_max) const
{
    return param_multipl_funcs(epoch, epoch_max);
}

// EvalFunc

template class EvalFunc<complexf, float>;

template class EvalFunc<complexf, complexf>;

template class EvalFunc<complexd, double>;

template class EvalFunc<complexd, complexd>;

template class EvalFunc<complexdd, ldouble>;

template class EvalFunc<complexdd, complexdd>;

// EvalJacob

template class EvalJacob<complexf, float>;

template class EvalJacob<complexf, complexf>;

template class EvalJacob<complexd, double>;

template class EvalJacob<complexd, complexd>;

template class EvalJacob<complexdd, ldouble>;

template class EvalJacob<complexdd, complexdd>;

// Discrepancy

template class Discrepancy<complexf, float>;

template class Discrepancy<complexf, complexf>;

template class Discrepancy<complexd, double>;

template class Discrepancy<complexd, complexd>;

template class Discrepancy<complexdd, ldouble>;

template class Discrepancy<complexdd, complexdd>;

// OperatorDiscrepancy

template class OperatorDiscrepancy<complexf, float>;

template class OperatorDiscrepancy<complexf, complexf>;

template class OperatorDiscrepancy<complexd, double>;

template class OperatorDiscrepancy<complexd, complexd>;

template class OperatorDiscrepancy<complexdd, ldouble>;

template class OperatorDiscrepancy<complexdd, complexdd>;

// ConsistencyDiscrepancy

template class ConsistencyDiscrepancy<complexf, float>;

template class ConsistencyDiscrepancy<complexf, complexf>;

template class ConsistencyDiscrepancy<complexd, double>;

template class ConsistencyDiscrepancy<complexd, complexd>;

template class ConsistencyDiscrepancy<complexdd, ldouble>;

template class ConsistencyDiscrepancy<complexdd, complexdd>;

// InitialCondDiscrepancy

template class InitialCondDiscrepancy<complexf, float>;

template class InitialCondDiscrepancy<complexf, complexf>;

template class InitialCondDiscrepancy<complexd, double>;

template class InitialCondDiscrepancy<complexd, complexd>;

template class InitialCondDiscrepancy<complexdd, ldouble>;

template class InitialCondDiscrepancy<complexdd, complexdd>;

// NonlinearSolvable]

template class NonlinearSolvable<complexf, float, std::function<complexf(array::Array<complexf>)>, 
                                 std::function<complexf(array::Array<complexf>)>>;

template class NonlinearSolvable<complexf, float, discrepancies::EvalFunc<complexf, float>,
                                 discrepancies::EvalJacob<complexf, float>>;

template class NonlinearSolvable<complexf, complexf, std::function<complexf(array::Array<complexf>)>, 
                                 std::function<complexf(array::Array<complexf>)>>;

template class NonlinearSolvable<complexf, complexf, discrepancies::EvalFunc<complexf, complexf>,
                                 discrepancies::EvalJacob<complexf, complexf>>;

template class NonlinearSolvable<complexd, double, std::function<complexd(array::Array<complexd>)>,
                                 std::function<complexd(array::Array<complexd>)>>;

template class NonlinearSolvable<complexd, double, discrepancies::EvalFunc<complexd, double>,
                                 discrepancies::EvalJacob<complexd, double>>;

template class NonlinearSolvable<complexd, complexd, std::function<complexd(array::Array<complexd>)>,
                                 std::function<complexd(array::Array<complexd>)>>;

template class NonlinearSolvable<complexd, complexd, discrepancies::EvalFunc<complexd, complexd>,
                                 discrepancies::EvalJacob<complexd, complexd>>;


template class NonlinearSolvable<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>,
                                 std::function<complexdd(array::Array<complexdd>)>>;

template class NonlinearSolvable<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, 
                                 discrepancies::EvalJacob<complexdd, ldouble>>;

template class NonlinearSolvable<complexdd, complexdd, std::function<complexdd(array::Array<complexdd>)>,
                                 std::function<complexdd(array::Array<complexdd>)>>;

template class NonlinearSolvable<complexdd, complexdd, discrepancies::EvalFunc<complexdd, complexdd>,
                                 discrepancies::EvalJacob<complexdd, complexdd>>;

}