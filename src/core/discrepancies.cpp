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


#ifndef ldouble
#define ldouble long double
#endif

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<ldouble>
#endif

namespace gallite::discrepancies{

#ifndef unred_info_tuple
#define unred_info_tuple(G) std::tuple<bool, bool, int, std::pair<G, G>>
#endif
// Information about unreduced part: 1 - bool, if unreducible part is even present (e.g. false for BC-based discrepancy) 
//                                   2 - bool, true if apply FFT
//                                   3 - int, number of FFT comp, if 1st is false, it does not matter
//                                   4 - G, location of unreduced part evaluation

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

// equation::

template <typename T, typename G>
EvalFunc<T, G>::EvalFunc(){}

template <typename T, typename G>
EvalFunc<T, G>::EvalFunc(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers, 
                         const std::vector<std::vector<std::pair<int, int>>> *parameters_keys, 
                         const equation::UnreducedPart<T, G> *unreducible_parts,
                         const std::map<std::pair<int, int>, int> *param_idxs,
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
    for (int precalc_idx = 0; precalc_idx < (*precalculated_multipliers).size(); precalc_idx++)
    {
        T params_vals = static_cast <T> (1.);
        for (auto const& param_pair : (*parameters_keys).at(precalc_idx))
            params_vals *= parameters.at((*param_idxs).at(param_pair));

        value += (*precalculated_multipliers).at(precalc_idx) * params_vals;
    }

    // std::cout << "Value is " << value << " from precal add " << *precalculated_additive << ' '; 

    if (std::get<0>(unred_part_info)) // Check if unreducible part is even present. I.e. not BC-based one 
    {
        if (std::get<1>(unred_part_info)) // Check, if the discrepancy uses FFT (only for operator ones)
        {
            value += unreducible_parts->getFourier(std::get<2>(unred_part_info));
            // std::cout << unreducible_parts->getFourier(std::get<2>(unred_part_info));
        }
        else
        {
            value += unreducible_parts->compute(std::get<3>(unred_part_info).second) -
                     unreducible_parts->compute(std::get<3>(unred_part_info).first);
            // std::cout << unreducible_parts->compute(std::get<3>(unred_part_info).second) << " right - left " << unreducible_parts->compute(std::get<3>(unred_part_info).first);
        }
    }
    // std::cout << '\n';

    return value;
}

template <typename T, typename G>
EvalJacob<T, G>::EvalJacob(){}

template <typename T, typename G>
EvalJacob<T, G>::EvalJacob(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers,
                           const std::vector<std::vector<std::pair<int, int>>> *parameters_keys,
                           const equation::UnreducedPart<T, G> *unreducible_parts, // std::function<T(std::map<int, PARAMARR(T)>)>
                           const std::map<std::pair<int, int>, int> *param_idxs, int deriv_param_idx,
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
    for (int multipl_idx = 0; multipl_idx < (*parameters_keys).size(); multipl_idx++)
    {
        T multipler_based_sum = static_cast <T> (0.);
        for (int param_idx = 0; param_idx < (*parameters_keys)[multipl_idx].size(); param_idx++)
        {
            std::pair<int, int> param_pair_idx;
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
            for (int other_param_idx = 0; other_param_idx < (*parameters_keys)[multipl_idx].size(); other_param_idx++)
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
void Discrepancy<T, G>::constructParamIdxs(std::map<int, fourier::CorrectedFourierSeries<T, G>> solution_series)
{
    this->param_idxs = std::map<std::pair<int, int>, int>();
    int global_idx = 0;
    for (auto const& [key, series] : solution_series)
    {
        int param_num = series.getParamCount();
        for (int series_param_idx = 0; series_param_idx < param_num; series_param_idx++)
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

    for (int deriv_param_idx = 0; deriv_param_idx < param_idxs.size(); deriv_param_idx++)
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
EvalJacob<T, G> Discrepancy<T, G>::partialDeriv(int deriv_param_idx)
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
T Discrepancy<T, G>::diff(PARAMARR(T) parameters, int param_idx)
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
OperatorDiscrepancy<T, G>::OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, int harmonic_idx,
                                               const std::map<int, fourier::CorrectedFourierSeries<T, G>>& series,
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
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(const std::map<int, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     const equation::Equation<T, G>& input_equation, std::pair<G, G> loc)
{
    this->constructParamIdxs(series);

    this->parameters_keys = input_equation.getParametersKeys(); // std::vector<std::vector<std::pair<int, int>>> 
    auto precalc = input_equation.getCParamMultipliers(series, this->parameters_keys, loc.first, loc.second);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;

    this->unred_part_info = std::make_tuple(1, 0, 0, loc);    
    this->unreducible_parts = &input_equation.unreduced_part;
}

template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(){}

template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(const std::map<int, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     int var, int ord, G loc, T val) // TODO: implement arbitrary operator form
{
    // std::cout << "Constructed bcond at " << loc << " with val " << val << "and var - ord of " << var << ' ' << ord << '\n';

    int condition_param_count = series.at(var).getParamCount();
    this->parameters_keys.reserve(condition_param_count);
    this->constructParamIdxs(series);

    this->precalculated_additive = -val;
    this->precalculated_multipliers.reserve(condition_param_count);

    for (int param_idx = 0; param_idx < condition_param_count; param_idx++) // series.at(condition_param_count)
    {
        const std::tuple<std::function<T(G)>, T, int> factor_comp = series.at(var).getFactor(param_idx, ord);

        if (std::get<2>(factor_comp) == 0)
            this->precalculated_multipliers.push_back(std::get<0>(factor_comp)(loc) *
                                                      static_cast<T>(std::exp(std::get<1>(factor_comp)*loc)));
        else
            this->precalculated_multipliers.push_back(std::get<0>(factor_comp)(loc) *
                                                      static_cast<T>(std::pow(loc, std::get<2>(factor_comp))));

        this->parameters_keys.push_back(std::vector<std::pair<int, int>>{std::make_pair(var, param_idx)});
    }
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
NonlinearSolvable<T, G, discrepancy_type, jacob_type>::NonlinearSolvable() {}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
NonlinearSolvable<T, G, discrepancy_type, jacob_type>::NonlinearSolvable(std::vector<discrepancy_type>& func,
                                                                         std::vector<std::vector<jacob_type>>& deriv, 
                                                                         std::vector<equation::UnreducedPart<T, G> *> updatable_objs)
: func(func), jacobian(deriv), updatables(updatable_objs)
{
    this->fsize = func.size();
}


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
void NonlinearSolvable<T, G, discrepancy_type, jacob_type>::update()
{
    for (int upd_idx = 0; upd_idx < updatables.size(); upd_idx++)
        (updatables.at(upd_idx))->update();
}


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> NonlinearSolvable<T, G, discrepancy_type, jacob_type>::recalcValues(array::Array<T> prev_vals,
                                                                                    const array::Array<T> params) const
{
    int p_size = prev_vals.size();
    int comp_idx;

    #pragma omp parallel for shared(prev_vals, func, params, p_size) private(comp_idx)    
    for (comp_idx = 0; comp_idx < p_size; comp_idx++)
    {  
        prev_vals.at(comp_idx) = func.at(comp_idx)(params);
    }

    return prev_vals;
}


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> NonlinearSolvable<T, G, discrepancy_type, jacob_type>::recalcJacobian(array::Array<T> prev_vals,
                                                                                      const array::Array<T> params) const
{
    if (prev_vals.ndim != 2 || params.ndim != 1)
        throw std::runtime_error("Jacobian of discrepances has to be passed as 2d array::Array object \
                                  and params must be passed as a 1D array::Array.");

    unsigned int jacsize = std::accumulate(jacobian.begin(), jacobian.end(),
                                           0, [](int prev, std::vector<jacob_type> next)
                                              {return prev + next.size();});

    if (prev_vals.size() != jacsize)
    {
        std::cout << prev_vals.size() << " vs " << jacsize << '\n';
        throw std::out_of_range("Size of previously calculated jacobian and the passed eval functions mismatch.");
    }

    int discr_idx;
    int j_size = jacobian.size();

    // std::cout << "Discrepancy calc: \n";
    // std::cout << "np.array([";

    for (int var_idx = 0; var_idx < j_size; var_idx++)
    {
        // std::cout << "[";
        // TODO: implement GIL ensurings and releases, if structure of the equation contains pythonic funcs-on-functions
        #pragma omp parallel for shared(prev_vals, var_idx, jacobian, params, j_size) private(discr_idx) 
        for (discr_idx = 0; discr_idx < j_size; discr_idx++)
        {
            T jval = jacobian.at(discr_idx).at(var_idx)(params);
            // std::cout << "complex" << jval;
            prev_vals.at({discr_idx, var_idx}) = jval;
            // if (discr_idx != j_size - 1)
            //     std::cout << ", ";
        }
        // if (var_idx != j_size - 1)
        //     std::cout << "],\n";
    }
    // std::cout << "]])\n";

    return prev_vals;
}


// EvalFunc

// template class EvalFunc<float, float>;

template class EvalFunc<complexf, float>;

template class EvalFunc<complexf, complexf>;

// template class EvalFunc<double, double>;

template class EvalFunc<complexd, double>;

template class EvalFunc<complexd, complexd>;

// template class EvalFunc<ldouble, ldouble>;

template class EvalFunc<complexdd, ldouble>;

template class EvalFunc<complexdd, complexdd>;

// EvalJacob

// template class EvalJacob<float, float>;

template class EvalJacob<complexf, float>;

template class EvalJacob<complexf, complexf>;

// template class EvalJacob<double, double>;

template class EvalJacob<complexd, double>;

template class EvalJacob<complexd, complexd>;

// template class EvalJacob<ldouble, ldouble>;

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

// template class NonlinearSolvable<float, float, std::function<float(array::Array<float>)>, 
//                                  std::function<float(array::Array<float>)>>;

// template class NonlinearSolvable<float, float, discrepancies::EvalFunc<float, float>,
//                                  discrepancies::EvalJacob<float, float>>;

template class NonlinearSolvable<complexf, float, std::function<complexf(array::Array<complexf>)>, 
                                 std::function<complexf(array::Array<complexf>)>>;

template class NonlinearSolvable<complexf, float, discrepancies::EvalFunc<complexf, float>,
                                 discrepancies::EvalJacob<complexf, float>>;

template class NonlinearSolvable<complexf, complexf, std::function<complexf(array::Array<complexf>)>, 
                                 std::function<complexf(array::Array<complexf>)>>;

template class NonlinearSolvable<complexf, complexf, discrepancies::EvalFunc<complexf, complexf>,
                                 discrepancies::EvalJacob<complexf, complexf>>;

// template class NonlinearSolvable<double, double, std::function<double(array::Array<double>)>,
//                                  std::function<double(array::Array<double>)>>;

// template class NonlinearSolvable<double, double, discrepancies::EvalFunc<double, double>,
//                                  discrepancies::EvalJacob<double, double>>;

template class NonlinearSolvable<complexd, double, std::function<complexd(array::Array<complexd>)>,
                                 std::function<complexd(array::Array<complexd>)>>;

template class NonlinearSolvable<complexd, double, discrepancies::EvalFunc<complexd, double>,
                                 discrepancies::EvalJacob<complexd, double>>;

template class NonlinearSolvable<complexd, complexd, std::function<complexd(array::Array<complexd>)>,
                                 std::function<complexd(array::Array<complexd>)>>;

template class NonlinearSolvable<complexd, complexd, discrepancies::EvalFunc<complexd, complexd>,
                                 discrepancies::EvalJacob<complexd, complexd>>;

// template class NonlinearSolvable<ldouble, ldouble, std::function<ldouble(array::Array<ldouble>)>, 
//                                  std::function<ldouble(array::Array<ldouble>)>>;

// template class NonlinearSolvable<ldouble, ldouble, discrepancies::EvalFunc<ldouble, ldouble>,
//                                  discrepancies::EvalJacob<ldouble, ldouble>>;

template class NonlinearSolvable<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>,
                                 std::function<complexdd(array::Array<complexdd>)>>;

template class NonlinearSolvable<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, 
                                 discrepancies::EvalJacob<complexdd, ldouble>>;

template class NonlinearSolvable<complexdd, complexdd, std::function<complexdd(array::Array<complexdd>)>,
                                 std::function<complexdd(array::Array<complexdd>)>>;

template class NonlinearSolvable<complexdd, complexdd, discrepancies::EvalFunc<complexdd, complexdd>,
                                 discrepancies::EvalJacob<complexdd, complexdd>>;

}