#include <vector>
#include <map>
#include <functional>

#include "array/array.hpp"
#include "core/equation.hpp"

#include "core/discrepancies.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite::discrepancies{

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

template <typename T>
EvalFunc<T>::EvalFunc(){}

template <typename T>
EvalFunc<T>::EvalFunc(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers, 
                      const std::vector<std::vector<std::pair<char, int>>> *parameters_keys, 
                      const std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> *unrewritable_parts, 
                      const std::map<std::pair<char, int>, int> *param_idxs)
: precalculated_additive(precalculated_additive), 
  precalculated_multipliers(precalculated_multipliers),
  parameters_keys(parameters_keys),
  unrewritable_parts(unrewritable_parts),
  param_idxs(param_idxs)
{
    // std::cout << "precalc additive: " << *precalculated_additive << " in " << precalculated_additive;
    // std::cout << " precalc mult 1: " << (*precalculated_multipliers).size() << " in " << precalculated_multipliers  << '\n';
    // std::cout << (*parameters_keys).size() << ' ' << (*parameters_keys).size() << " " << (*param_idxs).size() << '\n';
}

template <typename T>
T EvalFunc<T>::operator()(PARAMARR(T) parameters) const
{
    // std::cout << "precalc additive: " << *precalculated_additive << " in " << precalculated_additive;
    // std::cout << " precalc mult 1: " << (*precalculated_multipliers).size() << " in " << precalculated_multipliers  << '\n';
    // std::cout << (*parameters_keys).size() << ' ' << (*parameters_keys).size() << " " << (*param_idxs).size() << '\n';

    T value = *precalculated_additive;
    for (int precalc_idx = 0; precalc_idx < (*precalculated_multipliers).size(); precalc_idx++)
    {
        T params_vals = static_cast <T> (1.);
        for (auto const& param_pair : (*parameters_keys).at(precalc_idx)) // TODO: verify correctness
            params_vals *= parameters.at((*param_idxs).at(param_pair)); // ).at(

        value += (*precalculated_multipliers).at(precalc_idx) * params_vals;
        // std::cout << "| " << precalc_idx << " : " << (*precalculated_multipliers).at(precalc_idx) << " with " << params_vals << "|";
    }
    // std::cout << '\n'

    // if (true)//std::abs(value) < std::abs(T(1E-20)))
    // {
    //     T max(0.);
    //     std::cout << "Obtained " << std::abs(value) << " values from: \n"; 
    //     for (int precalc_idx = 0; precalc_idx < (*precalculated_multipliers).size(); precalc_idx++)
    //     {
    //         std::cout << (*precalculated_multipliers).at(precalc_idx) << ' ';
    //         if 
    //     }
    //     std::cout << '\n';
    // }
    return value;        
}

template <typename T>
EvalJacob<T>::EvalJacob(){}

template <typename T>
EvalJacob<T>::EvalJacob(const T *precalculated_additive, const std::vector<T> *precalculated_multipliers,
                        const std::vector<std::vector<std::pair<char, int>>> *parameters_keys,
                        const std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> *unrewritable_parts,
                        const std::map<std::pair<char, int>, int> *param_idxs, int deriv_param_idx)
: precalculated_additive(precalculated_additive),
  precalculated_multipliers(precalculated_multipliers),
  parameters_keys(parameters_keys),
  unrewritable_parts(unrewritable_parts),
  param_idxs(param_idxs),
  dpi(deriv_param_idx)
{
    // std::cout << "precalc additive: " << *precalculated_additive << " precalc mult 1: " << (*precalculated_multipliers).at(0) << '\n';
    // std::cout << (*parameters_keys).at(0).at(0).first << ' ' << (*parameters_keys).at(0).at(0).second << " " << (*param_idxs).size() << '\n';
}


template <typename T>
T EvalJacob<T>::operator()(PARAMARR(T) parameters) const 
{

    T sum = static_cast <T> (0.);
    for (int multipl_idx = 0; multipl_idx < (*parameters_keys).size(); multipl_idx++)
    {
        T multipler_based_sum = static_cast <T> (0.);
        for (int param_idx = 0; param_idx < (*parameters_keys)[multipl_idx].size(); param_idx++)
        {
            std::pair<char, int> param_pair_idx;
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
    return sum;
}


template <typename T, typename G>
Discrepancy<T, G>::Discrepancy(){}


template <typename T, typename G>
void Discrepancy<T, G>::constructParamIdxs(std::map<char, fourier::CorrectedFourierSeries<T, G>> solution_series)
{
    this->param_idxs = std::map<std::pair<char, int>, int>();
    int global_idx = 0;
    for (auto const& [key, series] : solution_series)
    {
        // int param_num = series.getParamCount();
        int param_num = series.getParamCount();
        for (int series_param_idx = 0; series_param_idx < param_num; series_param_idx++)
        {
            this->param_idxs.emplace(std::make_pair(key, series_param_idx), global_idx);
            global_idx++;
        }
    }
}


template <typename T, typename G>
void Discrepancy<T, G>::setGradLambdas() // int param_num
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
    // std::cout << "In disr interface precalc additive: " << &(this->precalculated_additive);
    // std::cout << " precalc mult 1: " << &(this->precalculated_multipliers) << '\n';   

    this->eval_lambda = EvalFunc<T>(&(this->precalculated_additive), &(this->precalculated_multipliers),
                                    &(this->parameters_keys), &(this->unrewritable_parts),
                                    &(this->param_idxs));
}


template <typename T, typename G>
EvalJacob<T> Discrepancy<T, G>::partialDeriv(int deriv_param_idx)
{
    return EvalJacob<T>(&(this->precalculated_additive), &(this->precalculated_multipliers),
                        &(this->parameters_keys), &(this->unrewritable_parts),
                        &(this->param_idxs), deriv_param_idx);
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
    // std::cout << "In OperatorDiscrepancy: " << &(this->precalculated_additive) << ' ' << &(this->precalculated_multipliers);
    // std::cout << ' ' << &(this->parameters_keys) << '\n';

    this->setEvalLambda();
    this->setGradLambdas();
}

template <typename T, typename G>
EvalFunc<T>& Discrepancy<T, G>::getEvalLambda()
{
    return this->eval_lambda;
}

template <typename T, typename G>
std::vector<EvalJacob<T>>& Discrepancy<T, G>::getGradLambda()
{
    return this->grad_lambdas;
}


template <typename T, typename G>
OperatorDiscrepancy<T, G>::OperatorDiscrepancy(){}

template <typename T, typename G>
OperatorDiscrepancy<T, G>::OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, int harmonic_idx,
                                               const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                               const equation::Equation<T, G>& input_equation, const prod::Domain1D<G>& domain)
{
    this->constructParamIdxs(series);
    this->parameters_keys = input_equation.getParametersKeys(); // std::vector<std::vector<std::pair<char, int>>> 
    // std::cout << "boop!\n";    
    auto precalc = input_equation.getODParamMultipliers(basis_exp, harmonic_idx, series, 
                                                        this->parameters_keys, domain);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;

    // T max(0.);
    // std::cout << "In OperatorDiscr with b.f. " << harmonic_idx << " : " << this->precalculated_additive << '\n';
    // for (auto const& mult : this->precalculated_multipliers)
    // {
    //     if (std::abs(mult) > std::abs(max))
    //         max = mult;
    //     std::cout << mult << ' '; 
    // }

    // std::cout << "with max = " << max << '\n';

        
    this->unrewritable_parts = std::vector<std::function<T(std::map<char, PARAMARR(T)>)>>();
}

template <typename T, typename G>
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(){}

template <typename T, typename G>
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     const equation::Equation<T, G>& input_equation, std::pair<G, G> loc)
{
    this->constructParamIdxs(series);

    this->parameters_keys = input_equation.getParametersKeys(); // std::vector<std::vector<std::pair<char, int>>> 
    auto precalc = input_equation.getCParamMultipliers(series, this->parameters_keys, loc.first, loc.second);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;
    this->unrewritable_parts = std::vector<std::function<T(std::map<char, PARAMARR(T)>)>>();
}

template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(){}

template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     char var, int ord, G loc, T val) // TODO: implement arbitrary operator form
{
    int condition_param_count = series.at(var).getParamCount();
    this->parameters_keys.reserve(condition_param_count);
    this->constructParamIdxs(series);

    this->unrewritable_parts = std::vector<std::function<T(std::map<char, PARAMARR(T)>)>>();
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

        this->parameters_keys.push_back(std::vector<std::pair<char, int>>{std::make_pair(var, param_idx)});
    }
}


// EvalFunc

template class EvalFunc<float>;

template class EvalFunc<complexf>;

template class EvalFunc<double>;

template class EvalFunc<complexd>;

template class EvalFunc<long double>;

template class EvalFunc<complexdd>;

// EvalJacob

template class EvalJacob<float>;

template class EvalJacob<complexf>;

template class EvalJacob<double>;

template class EvalJacob<complexd>;

template class EvalJacob<long double>;

template class EvalJacob<complexdd>;


// Discrepancy

template class Discrepancy<complexf, float>;

template class Discrepancy<complexf, complexf>;

template class Discrepancy<complexd, double>;

template class Discrepancy<complexd, complexd>;

template class Discrepancy<complexdd, long double>;

template class Discrepancy<complexdd, complexdd>;

// OperatorDiscrepancy

template class OperatorDiscrepancy<complexf, float>;

template class OperatorDiscrepancy<complexf, complexf>;

template class OperatorDiscrepancy<complexd, double>;

template class OperatorDiscrepancy<complexd, complexd>;

template class OperatorDiscrepancy<complexdd, long double>;

template class OperatorDiscrepancy<complexdd, complexdd>;

// ConsistencyDiscrepancy

template class ConsistencyDiscrepancy<complexf, float>;

template class ConsistencyDiscrepancy<complexf, complexf>;

template class ConsistencyDiscrepancy<complexd, double>;

template class ConsistencyDiscrepancy<complexd, complexd>;

template class ConsistencyDiscrepancy<complexdd, long double>;

template class ConsistencyDiscrepancy<complexdd, complexdd>;

// InitialCondDiscrepancy

template class InitialCondDiscrepancy<complexf, float>;

template class InitialCondDiscrepancy<complexf, complexf>;

template class InitialCondDiscrepancy<complexd, double>;

template class InitialCondDiscrepancy<complexd, complexd>;

template class InitialCondDiscrepancy<complexdd, long double>;

template class InitialCondDiscrepancy<complexdd, complexdd>;

}