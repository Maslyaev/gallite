#include <algorithm>
#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <numeric>
#include <utility>
#include <complex>

#include <iostream>

#include "core/equation.hpp"
#include "core/operator.hpp"

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "array/optimize.hpp"

#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

#ifndef DEFFUNC
#define DEFFUNC(T) T<T>
#endif

#ifndef index2d
#define index2d std::tuple<int, int>
#endif

// #define param_triplet std::tuple<char, int, int>

namespace gallite::equation{

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#define PARAMARR(T) array::Array<T>

template <typename RangeType>
std::vector<RangeType> cartprod_by_elem(std::vector<RangeType> const &r1, RangeType const &r2)
{
    // Modified tool from reference in https://stackoverflow.com/questions/29451291/cartesian-product-in-c
    std::vector<RangeType> res;
    auto inserter = std::back_inserter(res);
    for (auto i = std::begin(r1); i < std::end(r1); ++i)
    {
        for (auto j = std::begin(r2); j < std::end(r2); ++j)
        {
            RangeType cur_elem = *i;
            cur_elem.push_back(*j);
            *inserter++ = cur_elem;
        }
    }
    return res;
}


template <typename RangeType>
std::vector<RangeType> cartesian_product(std::vector<RangeType> const &args)
{
    std::vector<RangeType> res;
    for (auto const& elem : args[0])
    {
        RangeType elem_vectorized = {elem};
        res.push_back(elem_vectorized);        
    }
    for (auto arg_pointer = std::begin(args) + 1; arg_pointer < std::end(args); ++arg_pointer)
        res = cartprod_by_elem(res, *arg_pointer);
    return res;
}

template <typename T, typename G>
ParamInitializer<T, G>::ParamInitializer(int param_count, const prod::Domain1D<G>& domain,
                                         const std::vector<operators::BoundaryCond<G, T>>& operators, int n_freq)
: param_count(param_count), domain(domain)
{
    int dsize = domain.size();
    if (n_freq <= 0 || n_freq > dsize)
        n_freq = domain.size();
    
    for (operators::BoundaryCond<G, T> const& bc : operators)
    {
        if (bc.bctype == operators::CondType::Dirichlet)
            dirichlet_bc.push_back(bc);
        else if (bc.bctype == operators::CondType::Neumann)
            neumann_bc.push_back(bc);
        else
            throw std::runtime_error("Operator & Periodic BC not yet implemented, use Neumann or Dirichlet ones instead.");
    }

    if (neumann_bc.size() == 0)
    {
        if (dirichlet_bc.size() == 1)
        {    
            array::Array<T> fparams = fourier::fft<T>(array::full_like<T, G>(domain.grid, dirichlet_bc.at(0).value))/T(dsize);
            
            parameters.append(fparams.get_slice(std::make_tuple(0, int(n_freq/2), 1)));

            parameters.append(fparams.get_slice(std::make_tuple(dsize - int(n_freq/2), dsize, -1)));

            parameters.append(array::zeros<T>(param_count - n_freq));
        }

        else if (dirichlet_bc.size() == 2)
        {
            array::Array<T> interp_vals = array::linspace<T>(0, 1, dsize);
            for (auto it=interp_vals.begin(); it != interp_vals.end(); ++it)
            {
                *it = (T(1.) - *it) * dirichlet_bc.at(0).value + *it * dirichlet_bc.at(1).value;
            }
            array::Array<T> fparams = fourier::fft(interp_vals)/T(dsize);
            
            parameters.append(fparams.get_slice(std::make_tuple(0, int(n_freq/2), 1)));
            parameters.append(fparams.get_slice(std::make_tuple(dsize - int(n_freq/2), dsize, -1)));

            parameters.append(array::zeros<T>(param_count - n_freq));

        }
        else
        {
            throw std::runtime_error("Selected BC is not yet implemented.");
        }
    }
    else if (neumann_bc.size() == 1)
    {
        if (dirichlet_bc.size() == 1)
        {
            array::Array<G> grid = domain.grid;
            array::Array<T> interp_vals = array::matchTypes<T, G>(grid);
            interp_vals.apply([b = dirichlet_bc.at(0).value, k = neumann_bc.at(0).value](T arg)
                              {return arg * k + b;});
            array::Array<T> fparams = fourier::fft(interp_vals)/T(dsize);
            
            parameters.append(fparams.get_slice(std::make_tuple(0, int(n_freq/2), 1)));
            parameters.append(fparams.get_slice(std::make_tuple(dsize - int(n_freq/2), dsize, -1)));

            array::Array<T> param_poly = array::zeros<T>(param_count - n_freq);
            param_poly.at(0) = neumann_bc.at(0).value;
            parameters.append(param_poly);
            parameters.append(array::zeros<T>(param_count - parameters.size()));
        }
    }
    else
    {
        throw std::runtime_error("Selected BC is not yet implemented.");
    }        
}

template <typename T, typename G>
PARAMARR(T)& ParamInitializer<T, G>::getParams()
{
    return parameters;
}

template <typename T, typename G>
Equation<T, G>::Equation(std::vector<Term<T, G>> terms, prod::Domain1D<G> domain)
: terms(terms) //, solution_series(solution_series)
{
    std::vector<Term<T, G>> indep_func_terms;
    indep_func_terms.reserve(terms.size());
    params_occurence.reserve(terms.size()); // Detect parameter occurence in equation

    for (Term<T, G> const& term : terms)
    {
        std::pair<std::vector<char>, std::vector<int>> term_vec = term.getFactorKeys();

        std::sort(term_vec.first.begin(), term_vec.first.end(),
                    [](unsigned char c1, unsigned char c2){ return std::tolower(c1) < std::tolower(c2);});            
        if (std::find(params_occurence.begin(), params_occurence.end(), term_vec.first) == params_occurence.end())
            params_occurence.push_back(term_vec.first);
        if (term.no_derivs)
            indep_func_terms.push_back(term);
    }
    params_occurence.shrink_to_fit();
    indep_func_terms.shrink_to_fit();

    indep_part = EquationIndepPart<T, G>(indep_func_terms, domain);
}

template <typename T, typename G>
void Equation<T, G>::setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *solution_series)
{
    this->solution_series = solution_series;
}

template <typename T, typename G>
int Equation<T, G>::getParamCount()
{
    int accum_vals = 0;
    for (auto const& [key, spec_series] : *solution_series)
    {
        accum_vals += spec_series.getParamCount();
    }
    return accum_vals;
}

template <typename T, typename G>
std::vector<std::vector<std::pair<char, int>>> Equation<T, G>::getParametersKeys() const // int param_num
{
    if (params_occurence.size() == 0)
        throw std::runtime_error("Vector of parameter occurence in equation has not been constructed yet.");
    std::vector<std::vector<std::pair<char, int>>> keys;
    for (std::vector<char> const& vec : params_occurence)
    {
        std::vector<std::vector<std::pair<char, int>>> param_keys;
        for (char var : vec)
        {
            std::vector<std::pair<char, int>> var_param_keys;
            for (int idx_coef = 0; idx_coef < (*solution_series).at(var).getParamCount(); idx_coef++)
            {
                std::pair<char, int> pair = std::make_pair(var, idx_coef);

                var_param_keys.push_back(pair);
            }
            param_keys.push_back(var_param_keys);
        }
        param_keys = cartesian_product(param_keys);

        keys.insert(keys.end(), param_keys.begin(), param_keys.end());
    }
    return keys;
}

template <typename T, typename G>
std::pair<T, std::vector<T>> 
    Equation<T, G>::getODParamMultipliers(const basisfunc::Harmonic<T, G>& basis_exp, int exp_idx,
                                          const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                          const std::vector<std::vector<std::pair<char, int>>>& keys, 
                                          const prod::Domain1D<G>& domain) const
{
    std::vector<T> multipliers(keys.size(), static_cast <T> (0.));

    T additive_val = indep_part.getFourier(exp_idx, basis_exp.freq);
    
    for (Term<T, G> const& term : terms)
    {
        if (term.no_derivs)
            continue;

        std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
        
        std::vector<std::vector<std::pair<char, int>>> mentioned_terms;
        mentioned_terms.reserve(term_info.first.size());
        for (char key : term_info.first)
        {
            int params_num = series.at(key).getParamCount(); // std::get<0>(series.at(key).comp_num);
            std::vector<std::pair<char, int>> term_params_keys_matched;
            term_params_keys_matched.reserve(params_num);
            for (int param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched.push_back(std::make_pair(key, param_idx));
            mentioned_terms.push_back(term_params_keys_matched);
        }

        mentioned_terms = cartesian_product<std::vector<std::pair<char, int>>>(mentioned_terms);

        for (auto const& term_repr_for_parsing : mentioned_terms)
        {
            std::vector<std::function<T(G)>> intrinsic_coeffs; //  = {}
            intrinsic_coeffs.reserve(term_repr_for_parsing.size());
            T exponential = basis_exp.exponent;
            int power = 0;

            for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<std::function<T(G)>, T, int> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));
                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
        
            }
            std::function<T(G)> eval_fun = fourier::constructEvalFunc<T, G>(intrinsic_coeffs, exponential, power);   

            int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();          
            multipliers[multiplier_idx] += prod::integrate<T, G>(eval_fun, domain);               
        }
    }
    return std::make_pair(additive_val, multipliers);
}


template <typename T, typename G>
std::pair<T, std::vector<T>> 
    Equation<T, G>::getCParamMultipliers(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                         const std::vector<std::vector<std::pair<char, int>>>& keys,
                                         G left, G right) const
{
    // This method differs from the getODParamMultipliers only by the lack on Fourier domain integration
    std::vector<T> multipliers(keys.size(), static_cast <T> (0.));
    T additive_val = indep_part.getCallable()(right);

    for (Term<T, G> const& term : terms)
    {
        if (term.no_derivs)
            continue;

        std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
        
        std::vector<std::vector<std::pair<char, int>>> mentioned_terms;
        mentioned_terms.reserve(term_info.first.size());
        for (char key : term_info.first)
        {
            int params_num = series.at(key).getParamCount(); // std::get<0>(series.at(key).comp_num);
            std::vector<std::pair<char, int>> term_params_keys_matched;
            term_params_keys_matched.reserve(params_num);
            for (int param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched.push_back(std::make_pair(key, param_idx));
            mentioned_terms.push_back(term_params_keys_matched);
        }

        mentioned_terms = cartesian_product<std::vector<std::pair<char, int>>>(mentioned_terms);
        
        for (auto const& term_repr_for_parsing : mentioned_terms)
        {
            std::vector<std::function<T(G)>> intrinsic_coeffs;
            intrinsic_coeffs.reserve(term_repr_for_parsing.size());
            T exponential(0.);
            int power = 0;

            for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<std::function<T(G)>, T, int> factor_eval_parts = 
                series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                             term_info.second.at(factor_idx));
                
                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
            }

            std::function<T(G)> eval_fun = fourier::constructEvalFunc(intrinsic_coeffs, exponential, power); 
                
            int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();
            multipliers[multiplier_idx] += (eval_fun(right) - eval_fun(left));
        }
    }
    return std::make_pair(additive_val, multipliers);
}

template <typename T, typename G> 
std::function<T(G)> getElementaryCallable(Term<T, G>& term)
{
    return std::function<T(G)>([const_part = term.coeff_const_part, func_part = term.coeff_eval_part](G arg)
                               {return const_part * T(func_part(arg));});
}

template <typename T, typename G>
EquationIndepPart<T, G>::EquationIndepPart(){}

template <typename T, typename G>
EquationIndepPart<T, G>::EquationIndepPart(std::vector<Term<T, G>> terms, prod::Domain1D<G>& domain)
{
    elementary_callables.reserve(terms.size());
    std::transform(terms.begin(), terms.end(), elementary_callables.begin(), getElementaryCallable<T, G>); 
                //    std::function<std::function<T(G)>(Term<T, G>)>([](Term<T, G>& term)
                //                                                   {;})); // [=]

    array::Array<G> values = domain.grid;
    // fftfreq = domain.getFreqs();

    fourier_repr = array::apply(values, this->getCallable()); // create array as arg for fourier_repr
    fourier_repr = fourier::fft(fourier_repr);
}

template <typename T, typename G>
std::function<T(G)> EquationIndepPart<T, G>::getCallable() const
{
    if (this->elementary_callables.size() > 0)
        return std::function<T(G)>([this](G arg)
                                   {
                                        return std::accumulate(this->elementary_callables.begin(),
                                                               this->elementary_callables.end(),
                                                               T(0.), [arg](T prev_vals, std::function<T(G)> cur_callable)
                                                                      {return prev_vals + cur_callable(arg);});
                                   });
    else
        return std::function<T(G)>([this](G arg){return T(0.);});
}

template <typename T, typename G>
T EquationIndepPart<T, G>::operator()(G arg) const
{
    return this->getCallable()(arg);
}

template <typename T, typename G>
T EquationIndepPart<T, G>::getFourier(int comp_idx, G freq) const
{
    // if (this->fftfreq.at(comp_idx) != freq)
// 
        // throw std::runtime_error(" Frequecies of decomposition does not match Fourier basis freq");
    return fourier_repr.at(comp_idx);
}

template <typename T, typename G>
Term<T, G>::Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow,
                 std::vector<DEFFUNC(T)> funcs_on_factors,
                 std::tuple<T, std::function<T(G)>> coeff)
: vars(vars), deriv_keys(deriv_keys), pow(pow), functions_on_factors(funcs_on_factors)
{
    coeff_const_part = std::get<0>(coeff);
    coeff_eval_part = std::get<1>(coeff);

    no_derivs = std::all_of(pow.begin(), pow.end(), std::bind(std::equal_to<>(), std::placeholders::_1, 0));
}

template <typename T, typename G>
std::pair<std::vector<char>, std::vector<int>> Term<T, G>::getFactorKeys() const
{
    std::vector<char> resulting_factors(std::reduce(pow.begin(), pow.end()));
    std::vector<int>  resulting_deriv_ords(std::reduce(pow.begin(), pow.end()));
    int outer_idx = 0; // A workaround, TODO: less code swell 
    for (int term_var_idx = 0; term_var_idx < vars.size(); term_var_idx++)
    {
        for (int internal_pow = 0; internal_pow < pow[term_var_idx]; internal_pow++)
        {
            resulting_factors.at(outer_idx) = vars[term_var_idx];
            resulting_deriv_ords.at(outer_idx) = deriv_keys[term_var_idx];
            outer_idx++;
        }
    }
    return std::make_pair(resulting_factors, resulting_deriv_ords);
}


template <typename T, typename G>
Discrepancy<T, G>::Discrepancy(){}

template <typename T, typename G>
void Discrepancy<T, G>::constructParamIdxs(const Equation<T, G>& input_equation)
{
    this->param_idxs = std::map<std::pair<char, int>, int>();
    int global_idx = 0;
    for (auto const& [key, series] : *(input_equation.solution_series))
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
    this->eval_lambda = [pa = this->precalculated_additive, pm = this->precalculated_multipliers, 
                         pk = this->parameters_keys, up = this->unrewritable_parts, idxs = this->param_idxs]
                        // (array::Array<std::reference_wrapper<T>> parameters)
                        (PARAMARR(T) parameters)
                        {
                            T value = pa;
                            for (int precalc_idx = 0; precalc_idx < pm.size(); precalc_idx++)
                            {
                                T params_vals = static_cast <T> (1.);
                                for (auto const& param_pair : pk.at(precalc_idx)) // TODO: verify correctness
                                    params_vals *= parameters.at(idxs.at(param_pair)); // ).at(

                                value += pm.at(precalc_idx) * params_vals;
                            }
                            // for (auto const& func : unrewritable_parts) TODO: implement arbitrary funcs on arguments
                            //     value += func(parameters);              TODO: currently just a placeholder
                            return value;
                        };
}

template <typename T, typename G>
std::function<T(PARAMARR(T))> Discrepancy<T, G>::partialDeriv(int deriv_param_idx)
{
    return [pa = this->precalculated_additive, pm = this->precalculated_multipliers, pk = this->parameters_keys,
            up = this->unrewritable_parts, idxs = this->param_idxs, dpi = deriv_param_idx]
            (PARAMARR(T) parameters) // std::map<char, PARAMARR(T)>
            {
                T sum = static_cast <T> (0.);
                for (int multipl_idx = 0; multipl_idx < pk.size(); multipl_idx++)
                {
                    T multipler_based_sum = static_cast <T> (0.);
                    for (int param_idx = 0; param_idx < pk[multipl_idx].size(); param_idx++)
                    {
                        // std::pair<char, int> param_pair_idx = param_idxs.at(distance(param_idxs.begin(), 
                        //                                                     param_idxs.find(deriv_param_idx))); // TODO: prone to error, 
                        //          
                        std::pair<char, int> param_pair_idx;                                                                               // rethink and validate logic
                        for (auto const& [param_pair_idx_internal, param_idx_internal] : idxs)
                        {
                            if (param_idx_internal == dpi)
                            {
                                param_pair_idx = param_pair_idx_internal;
                                break;
                            }
                        }
                            
                        if (pk[multipl_idx][param_idx].first  != param_pair_idx.first ||
                            pk[multipl_idx][param_idx].second != param_pair_idx.second)
                            continue;
                        
                        T multiplier_val = pm[multipl_idx];
                        for (int other_param_idx = 0; other_param_idx < pk[multipl_idx].size(); other_param_idx++)
                        {
                            if (other_param_idx == param_idx)
                                continue;
                            // std::pair<char, int> other_param_key = pk[multipl_idx][other_param_idx];
                            multiplier_val *= parameters.at(idxs.at(pk[multipl_idx][other_param_idx]));
                        }
                        multipler_based_sum += multiplier_val; 
                    }
                    sum += multipler_based_sum;
                }
                return sum;
            };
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
OperatorDiscrepancy<T, G>::OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, int harmonic_idx,
                                               const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                               const Equation<T, G>& input_equation, const prod::Domain1D<G>& domain)
{
    this->constructParamIdxs(input_equation);
    
    this->parameters_keys = input_equation.getParametersKeys(); // std::vector<std::vector<std::pair<char, int>>> 
    auto precalc = input_equation.getODParamMultipliers(basis_exp, harmonic_idx, series, 
                                                        this->parameters_keys, domain);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;


    this->setEvalLambda();
    this->setGradLambdas();
}


template <typename T, typename G>
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     const Equation<T, G>& input_equation, std::pair<G, G> loc)
{
    this->constructParamIdxs(input_equation);

    this->parameters_keys = input_equation.getParametersKeys(); // std::vector<std::vector<std::pair<char, int>>> 
    auto precalc = input_equation.getCParamMultipliers(series, this->parameters_keys, loc.first, loc.second);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;

    this->setEvalLambda();
    this->setGradLambdas();
}


template <typename T, typename G>
InitialCondDiscrepancy<T, G>::InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                                                     const Equation<T, G>& input_equation, char var, int ord, G loc, T val) // TODO: implement arbitrary operator form
{
    int condition_param_count = series.at(var).getParamCount();
    this->parameters_keys.reserve(condition_param_count);
    this->constructParamIdxs(input_equation);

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

    this->setEvalLambda();
    this->setGradLambdas();    
}

template <typename T, typename G>
Integrate<T, G>::Integrate(std::vector<Equation<T, G>> equations, prod::Domain1D<G> domain, 
                           std::vector<char> variables, std::vector<int> orders,
                           std::vector<operators::BoundaryCond<G, T>> bconds, 
                           int n_freq, bool include_heaviside) // , int n_freq = 0 matches full domain
: variables(variables), domain(domain)
{

    array::Array<G> freq = domain.getFreqs();
    int freq_size = freq.size();
    if (n_freq <= 0)
        n_freq = freq.size();
    harmonic_basis.reserve(n_freq);
    std::cout << "Included heaviside terms in the sol. series: " << include_heaviside << " in setting freqs ";
    for (int idx = 0; idx < int(n_freq/2); idx++) // TODO: maybe rework order logic
    {
        std::cout << freq.at(idx) << ' ';
        harmonic_basis.push_back(basisfunc::Harmonic<T, G>(freq.at(idx)));
    }

    for (int idx = 0; idx < int(n_freq/2); idx++) // TODO: maybe rework order logic
    {
        std::cout << " at " << freq_size - 1 - idx << ' ' << freq.at(freq_size - 1 - idx) << ' ';
        harmonic_basis.push_back(basisfunc::Harmonic<T, G>(freq.at(freq_size - 1 - idx)));
    }  
    std::cout << '\n';   

    std::cout << "harmonic_basis of size: " << harmonic_basis.size() << " vs n_freq " << n_freq << '\n';
    // SETTING FOURIER SERIES OF THE REQUIRED LENGTHS AND COMPOSITION
    for (int var_idx = 0; var_idx < variables.size(); var_idx++)
    {
        series.emplace(variables.at(var_idx), fourier::CorrectedFourierSeries<T, G>(variables.at(var_idx), orders.at(var_idx),
                                                                                    domain, harmonic_basis));
    }

    int cur_init_pos(0);
    int heaviside_params_count(0);
    if (include_heaviside)
        heaviside_params_count = domain.grid.size() - 2;
    int total_params((n_freq + heaviside_params_count) * variables.size() +
                      std::reduce(orders.begin(), orders.end()) + orders.size());
    // work on append logic: unexpected segfault         
    for (int var_idx = 0; var_idx < variables.size(); var_idx++)// (char key : variables)
    {   
        int param_count = n_freq +    // Fourier components
                          orders.at(var_idx) + 1 +    // Polynomial components of the series
                          heaviside_params_count; // Heaviside terms, used to model discontinuities in right part/coeffs

        ParamInitializer<T, G> param_init(param_count, domain, bconds, n_freq);
        parameters.append(param_init.getParams());

        int rel_end_pos = param_init.getParams().size();

        PARAMREF(T) ref(parameters.begin() + cur_init_pos, parameters.begin() + cur_init_pos + rel_end_pos);
        
        series.at(variables.at(var_idx)).setCoeffRef(ref);
        cur_init_pos += rel_end_pos;
    }


    for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        equations.at(eq_idx).setSeries(&series);

    discrepancies.reserve(total_params);
    discrepancies_jac.reserve(total_params);
    // SETTING DISCREPANCIES & THEIR CONTAINMENT ARRAYS
    // SETTING DISCREPANCIES JACOBIAN & THEIR CONTAINMENT ARRAYS

    setDisrepancies(bconds, equations, harmonic_basis, include_heaviside);
}

template <typename T, typename G>
std::map<char, fourier::CorrectedFourierSeries<T, G>> Integrate<T, G>::solve(int epochs)
{
    // In the further reworks after tests: merge logic with constructor's one and split into multiple methods.
    newton_raphson_solve(double(1E-7), epochs); // Run multiple solutions with different initializer params, 
                                    // if the max number of factors in terms not "1"
    return series;
}

template <typename T, typename G>
void Integrate<T, G>::setDisrepancies(std::vector<operators::BoundaryCond<G, T>> bconds, 
                                      std::vector<Equation<T, G>> equations, 
                                      std::vector<basisfunc::Harmonic<T, G>> basis,
                                      bool include_heaviside)
{
    discrepancies.reserve(equations.size() + 1 + bconds.size() + int(include_heaviside) * (domain.grid.size() - 2));
    discrepancies_jac.reserve(equations.size() + 1 + bconds.size() + int(include_heaviside) * (domain.grid.size() - 2));


    for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
    {
        for (int harmonic_idx = 0; harmonic_idx < basis.size(); harmonic_idx++)
        {
            OperatorDiscrepancy<T, G> discr_constructor(basis.at(harmonic_idx), harmonic_idx, series, 
                                                        equations.at(eq_idx), domain);                     
            discrepancies.push_back(discr_constructor.eval_lambda);
            discrepancies_jac.push_back(discr_constructor.grad_lambdas);
        }

        ConsistencyDiscrepancy<T, G> 
        consistency_discr(series, equations.at(eq_idx), std::make_pair(domain.left(), domain.right()));
        discrepancies.push_back(consistency_discr.eval_lambda);
        discrepancies_jac.push_back(consistency_discr.grad_lambdas);

        if (include_heaviside)
        {
            for (int discont_idx = 1; discont_idx < domain.grid.size() - 1; discont_idx++)
            {
                G proportion = 1E-5;
                G EPS = proportion * ((domain.right() - domain.left()) /
                        static_cast<G> (domain.grid.size() - 1));

                ConsistencyDiscrepancy<T, G> 
                consistency_discr(series, equations.at(eq_idx), std::make_pair(domain.grid.at(discont_idx) - EPS,
                                                    domain.grid.at(discont_idx) + EPS));
                discrepancies.push_back(consistency_discr.eval_lambda);
                discrepancies_jac.push_back(consistency_discr.grad_lambdas);                
            }
        }
        


        for (operators::BoundaryCond<G, T> const& cond : bconds)
        {
            InitialCondDiscrepancy<T, G> cond_discr(series, equations.at(eq_idx), cond.var, 
                                                    cond.diff_axes.size(), cond.loc, cond.value);

            discrepancies.push_back(cond_discr.eval_lambda);
            discrepancies_jac.push_back(cond_discr.grad_lambdas);
        }                
    }
    discrepancies.shrink_to_fit();
    discrepancies_jac.shrink_to_fit();
}


template <typename T, typename G>
PARAMARR(T)& Integrate<T, G>::getParams()
{
    return this->parameters;
}

template <typename T, typename G>
std::map<char, fourier::CorrectedFourierSeries<T, G>>& Integrate<T, G>::getSeries()
{
    return this->series;
}

template <typename T, typename G>
void Integrate<T, G>::newton_raphson_solve(double eps, int epochs_max) //  = 1E5 int include_fourier, int include_poly, int include_discont
{
    std::cout << "Initiating discrepancy & consistency equation solution with Newton-Raphson method on ";
    std::cout << epochs_max << " epochs.\n";
    parameters = optimize::newton_opt(discrepancies, discrepancies_jac, parameters, eps, epochs_max);
}

// Explicit instantiation

template std::vector<std::vector<std::pair<char, int>>>
    cartprod_by_elem<std::vector<std::pair<char, int>>>(std::vector<std::vector<std::pair<char, int>>> const &r1,
                                                        std::vector<std::pair<char, int>> const &r2);

template std::vector<std::vector<std::pair<char, int>>> 
    cartesian_product<std::vector<std::pair<char, int>>>(std::vector<std::vector<std::pair<char, int>>> const &args);

// TODO: Implement other templates of cartesian product, if needed

// Terms

template struct Term<complexf, float>;

template struct Term<complexf, complexf>;

template struct Term<complexd, double>;

template struct Term<complexd, complexd>;

template struct Term<complexdd, long double>;

template struct Term<complexdd, complexdd>;

// ParamInitializer

template class ParamInitializer<complexf, float>;

template class ParamInitializer<complexf, complexf>;

template class ParamInitializer<complexd, double>;

template class ParamInitializer<complexd, complexd>;

template class ParamInitializer<complexdd, long double>;

template class ParamInitializer<complexdd, complexdd>;

// EquationIndepPart

template class EquationIndepPart<complexf, float>;

template class EquationIndepPart<complexf, complexf>;

template class EquationIndepPart<complexd, double>;

template class EquationIndepPart<complexd, complexd>;

template class EquationIndepPart<complexdd, long double>;

template class EquationIndepPart<complexdd, complexdd>;


// Equation

template class Equation<complexf, float>;

template class Equation<complexf, complexf>;

template class Equation<complexd, double>;

template class Equation<complexd, complexd>;

template class Equation<complexdd, long double>;

template class Equation<complexdd, complexdd>;

// getElementaryCallable

template std::function<complexf(float)> getElementaryCallable<complexf, float>(Term<complexf, float>& term);

template std::function<complexf(complexf)> getElementaryCallable<complexf, complexf>(Term<complexf, complexf>& term);

template std::function<complexd(double)> getElementaryCallable<complexd, double>(Term<complexd, double>& term);

template std::function<complexd(complexd)> getElementaryCallable<complexd, complexd>(Term<complexd, complexd>& term);

template std::function<complexdd(long double)> 
    getElementaryCallable<complexdd, long double>(Term<complexdd, long double>& term);

template std::function<complexdd(complexdd)> 
    getElementaryCallable<complexdd, complexdd>(Term<complexdd, complexdd>& term);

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

// Integrate

template class Integrate<complexf, float>;

template class Integrate<complexf, complexf>;

template class Integrate<complexd, double>;

template class Integrate<complexd, complexd>;

template class Integrate<complexdd, long double>;

template class Integrate<complexdd, complexdd>;

} // namespace gallite::equation