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

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

#ifndef DEFFUNC
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

#ifndef DEFFUNC
#define PARAMARR(T) array::Array<T>
#endif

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
ParamInitializer<T, G>::ParamInitializer(int param_count, char var_name, const prod::Domain1D<G>& domain,
                                         const std::vector<operators::BoundaryCond<G, T>>& operators, int n_freq)
: param_count(param_count), domain(domain)
{
    int dsize = domain.size();
    if (n_freq <= 0 || n_freq > dsize)
        n_freq = domain.size();
    
    for (operators::BoundaryCond<G, T> const& bc : operators)
    {
        if ((bc.bctype == operators::CondType::Dirichlet) && (bc.var == var_name))
            dirichlet_bc.push_back(bc);
        else if ((bc.bctype == operators::CondType::Neumann) && (bc.var == var_name))
            neumann_bc.push_back(bc);
        // else
        //     throw std::runtime_error("Operator & Periodic BC not yet implemented, use Neumann or Dirichlet ones instead.");
    }

    if (neumann_bc.size() == 0)
    {
        if (dirichlet_bc.size() == 1)
        {    
            // array::Array<T> 
            //     fparams = fourier::fourierCoeffToIntegration(fourier::fft<T>(array::full_like<T, G>(domain.grid, 
            //                                                                                         dirichlet_bc.at(0).value)),
            //                                                  domain);

            array::Array<T> 
                fparams = fourier::fft<T>(array::full_like<T, G>(domain.grid, dirichlet_bc.at(0).value))/T(dsize);
                         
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
            // array::Array<T> fparams = fourier::fourierCoeffToIntegration(fourier::fft(interp_vals), domain)
            array::Array<T> fparams = fourier::fft(interp_vals) / T(dsize);
            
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
            // array::Array<T>
            //     fparams = fourier::fft<T>(array::full_like<T, G>(domain.grid, dirichlet_bc.at(0).value))/T(dsize);

            // parameters.append(fparams.get_slice(std::make_tuple(0, int(n_freq/2), 1)));

            // parameters.append(fparams.get_slice(std::make_tuple(dsize - int(n_freq/2), dsize, -1)));

            // parameters.append(array::zeros<T>(param_count - n_freq));

            array::Array<G> grid = domain.grid;
            array::Array<T> interp_vals = array::matchTypes<T, G>(grid);
            interp_vals = interp_vals.apply([b = dirichlet_bc.at(0).value, k = neumann_bc.at(0).value, pos = domain.grid.at(0)]
                                            (T arg)
                                            {return (arg - pos) * k + b;});
            std::cout << "Interp_vals.at(0) "  << interp_vals.at(0) << '\n';
                            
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

    std::cout << "Params: ";
    for (auto const& param : parameters)
    std::cout << param; std::cout <<'\n';
}

template <typename T, typename G>
PARAMARR(T)& ParamInitializer<T, G>::getParams()
{
    return parameters;
}

template <typename T, typename G>
Equation<T, G>::Equation(std::vector<Term<T, G>> terms)
: terms(terms) //, solution_series(solution_series)
{
    // std::vector<Term<T, G>> indep_func_terms;
    indep_func_terms.reserve(terms.size());
    params_occurence.reserve(terms.size()); // Detect parameter occurence in equation

    for (Term<T, G> const& term : terms)
    {
        if (term.no_derivs)
        {
            indep_func_terms.push_back(term);
            continue;
        }

        std::pair<std::vector<char>, std::vector<int>> term_vec = term.getFactorKeys();

        std::sort(term_vec.first.begin(), term_vec.first.end(),
                    [](unsigned char c1, unsigned char c2){ return std::tolower(c1) < std::tolower(c2);});            
        if (std::find(params_occurence.begin(), params_occurence.end(), term_vec.first) == params_occurence.end())
            params_occurence.push_back(term_vec.first);

    }
    params_occurence.shrink_to_fit();
    indep_func_terms.shrink_to_fit();

}

template <typename T, typename G>
void Equation<T, G>::setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *solution_series, 
                               int n_freq, const prod::Domain1D<G>& domain)
{
    this->solution_series = solution_series;
    std::cout << "setting EquationIndepPart" << '\n';
    indep_part = EquationIndepPart<T, G>(indep_func_terms, domain, n_freq);
    
    std::cout << "indep part set" << '\n';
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
std::vector<std::vector<std::pair<char, int>>> Equation<T, G>::getParametersKeys() const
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

    T additive_val = indep_part.getFourier(exp_idx, basis_exp.freq, domain); // TODO: investigate cause of "-"
    std::map<std::vector<std::pair<char, int>>, std::vector<std::tuple<std::vector<std::function<T(G)>>, T, int>>>
        multipl_calc_terms;

    for (Term<T, G> const& term : terms)
    {
        if (term.no_derivs)
            continue;

        std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
        // std::cout << "Info about term: ";
        // for (int factor_idx = 0; factor_idx < term_info.first.size(); factor_idx++)
        //     std::cout << term_info.first.at(factor_idx) << " - " << term_info.second.at(factor_idx) << ' '; std::cout << '\n';

        std::vector<std::vector<std::pair<char, int>>> mentioned_terms;
        mentioned_terms.reserve(term_info.first.size());
        for (char key : term_info.first)
        {
            int params_num = series.at(key).getParamCount();
            std::vector<std::pair<char, int>> term_params_keys_matched;
            term_params_keys_matched.reserve(params_num);
            for (int param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched.push_back(std::make_pair(key, param_idx));
            mentioned_terms.push_back(term_params_keys_matched);
        }

        mentioned_terms = cartesian_product<std::vector<std::pair<char, int>>>(mentioned_terms);

        // std::cout << "term.coeff_const_part: " << term.coeff_const_part << "\n";     

        for (auto const& term_repr_for_parsing : mentioned_terms)
        {
            std::vector<std::function<T(G)>> intrinsic_coeffs;
            intrinsic_coeffs.reserve(term_repr_for_parsing.size() + 1);
            intrinsic_coeffs.push_back(std::function<T(G)>([ccp = term.coeff_const_part,
                                                            cep = term.coeff_eval_part](G arg)
                                                           {return ccp * cep(arg);}));
                                                      
            T exponential = - basis_exp.exponent;
            int power = 0;

            for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<std::function<T(G)>, T, int> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));

                // std::cout << "coeffs: " << std::get<0>(factor_eval_parts)(domain.grid.at(0)) << ' ' << std::get<1>(factor_eval_parts);
                // std::cout << ' ' << std::get<2>(factor_eval_parts) << " var " << term_repr_for_parsing[factor_idx].first;
                // std::cout << " factor " << term_repr_for_parsing[factor_idx].second << " for deriv " << term_info.second.at(factor_idx) << '\n';
                // for (auto const& coeff : intrinsic_coeffs)
                //     std::cout << coeff(domain.grid.at(0)) << ' ' << coeff(domain.grid.at(10)) << '\n';

                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
            }

            if (multipl_calc_terms.count(term_repr_for_parsing))
                multipl_calc_terms.at(term_repr_for_parsing).push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
            else
            {
                std::vector<std::tuple<std::vector<std::function<T(G)>>, T, int>> multipl_contatining_terms;
                multipl_contatining_terms.reserve(terms.size());
                multipl_contatining_terms.push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
                
                multipl_calc_terms.emplace(std::pair(term_repr_for_parsing, multipl_contatining_terms));
            }
        }
    }

    // ADD PRAGMA OMP?
    // #pragma omp parallel for
    // for (auto const& [parsing_repr, eval_terms] : multipl_calc_terms)
    #pragma omp parallel for
    for(int i = 0; i < multipl_calc_terms.size(); i++)
    {
        auto calc_term = multipl_calc_terms.begin();
        std::advance(calc_term, i);         
        int multiplier_idx = std::find(keys.begin(), keys.end(), (*calc_term).first) - keys.begin();

        // T sum(0.), eps(1E-25);
        // for (auto const& term : (*calc_term).second)
        //     sum += std::get<1>(term); 

        // if (prod::closeToInt<T>(sum, eps) && (std::abs(sum) > std::abs(eps))) // TODO: precision-dependent eps
        //     multipliers[multiplier_idx] += T(0.);
        // else
        // {
            std::function<T(G)> eval_fun = fourier::constructEvalFunc<T, G>((*calc_term).second);
            multipliers[multiplier_idx] += prod::integrate_GQ<T, G>(eval_fun, domain);
        // }

    }

    // auto max_multipl = std::abs(multipliers.at(0));
    // for (auto const& multipl : multipliers)
    // {
    //     if (max_multipl < std::abs(multipl))
    //         max_multipl = std::abs(multipl);
    // }

    // std::cout << "Multipliers: max = " << max_multipl << " size: " << multipliers.size() << '\n';
    // for (auto const& mult : multipliers)
    //     std::cout << mult << ' '; std::cout << '\n';
    
    // for (auto const& [key, srs] : series)
    //     std::cout << key << ": "<< srs.getParamCount() << ' '; std::cout << '\n';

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
    T additive_val = indep_part.getCallable()(right) - indep_part.getCallable()(left);
    std::map<std::vector<std::pair<char, int>>, std::vector<std::tuple<std::vector<std::function<T(G)>>, T, int>>>
        multipl_calc_terms;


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

            if (multipl_calc_terms.count(term_repr_for_parsing))
                multipl_calc_terms.at(term_repr_for_parsing).push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
            else
            {
                std::vector<std::tuple<std::vector<std::function<T(G)>>, T, int>> multipl_contatining_terms;
                multipl_contatining_terms.reserve(terms.size());
                multipl_contatining_terms.push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
                
                multipl_calc_terms.emplace(std::pair(term_repr_for_parsing, multipl_contatining_terms));
            }
        }
    }

    #pragma omp parallel for
    for(int i = 0; i < multipl_calc_terms.size(); i++)
    {
        auto calc_term = multipl_calc_terms.begin();
        std::advance(calc_term, i);         

    // for (auto const& [parsing_repr, eval_terms] : multipl_calc_terms)
    // {
        int multiplier_idx = std::find(keys.begin(), keys.end(), (*calc_term).first) - keys.begin();

        std::function<T(G)> eval_fun = fourier::constructEvalFunc<T, G>((*calc_term).second);
        multipliers[multiplier_idx] += eval_fun(right) - eval_fun(left);
    }

    return std::make_pair(additive_val, multipliers);
}

template <typename T, typename G> 
std::function<T(G)> getElementaryCallable(const Term<T, G>& term)
{
    return std::function<T(G)>([const_part = term.coeff_const_part, func_part = term.coeff_eval_part](G arg)
                               {return const_part * T(func_part(arg));});
}

template <typename T, typename G>
EquationIndepPart<T, G>::EquationIndepPart(){}

template <typename T, typename G>
EquationIndepPart<T, G>::EquationIndepPart(std::vector<Term<T, G>> terms, const prod::Domain1D<G>& domain, int n_freq)
{
    if (n_freq == 0 || n_freq > domain.size())
        n_freq = domain.size();

    elementary_callables.reserve(terms.size());
    std::cout << "EquationIndepPart consists of " << terms.size() << "-terms\n";
    for (auto const& term : terms)
        elementary_callables.push_back(getElementaryCallable<T, G>(term));

    int dsize = domain.grid.size();
    array::Array<G> values = domain.grid;

    array::Array<T> tempvals;
    tempvals = array::apply(values, this->getCallable());

    std::cout << "values of non-homogenity: ";
    for (int elem_idx = 0; elem_idx < tempvals.size(); elem_idx++ ) // (auto const& val : tempvals)
        std::cout << domain.grid.at(elem_idx) << ' ' << tempvals.at(elem_idx) << ' ' ; std::cout << '\n';

    array::Array<G> fftfreq_full = domain.freqs;
    tempvals = fourier::fft(tempvals);

    std::cout << "raw FFT of non-homogenity: ";
    for (auto const& val : tempvals)
        std::cout << val << ' '; std::cout << '\n';

    tempvals = fourier::fourierCoeffToIntegration(tempvals, domain);

    std::cout << "IFFT of non-homogenity after correction: ";
    for (auto const& val : tempvals)
        std::cout << val << ' '; std::cout << '\n';

    std::cout << "Nonhonogeneous part initial sizes: " <<  tempvals.size() << ' ' << fftfreq_full.size() << '\n';    

    fourier_repr.append(tempvals.get_slice(std::make_tuple(0, int(n_freq/2), 1)));
    fftfreq.append(fftfreq_full.get_slice(std::make_tuple(0, int(n_freq/2), 1)));    
    fourier_repr.append(tempvals.get_slice(std::make_tuple(dsize - int(n_freq/2), dsize, -1)));
    fftfreq.append(fftfreq_full.get_slice(std::make_tuple(dsize - int(n_freq/2), dsize, -1)));
    std::cout << "Nonhonogeneous part: " <<  fftfreq.size() << ' ' << fourier_repr.size() << '\n';
}

template <typename T, typename G>
std::function<T(G)> EquationIndepPart<T, G>::getCallable() const // FIX! 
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
T EquationIndepPart<T, G>::getFourier(int comp_idx, G freq, const prod::Domain1D<G>& domain) const
{
    // if (this->fftfreq.at(comp_idx) != freq)
    // {
    //     std::cout << this->fftfreq.at(comp_idx) << " vs " << freq << '\n';
    //     throw std::runtime_error(" Frequecies of decomposition does not match Fourier basis freq");
    // }

    
    // std::function<T(G)> eval_func = std::function<T(G)>([freq = freq, func = this->getCallable()](G arg)
    //                                                     {return std::exp(T(0., 1.) * T(2.) * T(freq) * getPI<T>() * arg) *
    //                                                      func(arg);}); 
    // T res = prod::integrate_GQ(eval_func, domain);
    // std::cout << "Comparison between integration and FFT: " << res << ' ' <<  fourier_repr.at(comp_idx) << '\n';
    // std::cout << "On left: " << this->getCallable()(domain.grid.at(0)) << " & freq is " << freq << '\n';


    return fourier_repr.at(comp_idx);
}

template <typename T, typename G>
Term<T, G>::Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow,
                 std::vector<DEFFUNC(T)> funcs_on_factors,
                 std::pair<T, std::function<T(G)>> coeff)
: vars(vars), deriv_keys(deriv_keys), pow(pow), functions_on_factors(funcs_on_factors)
{
    coeff_const_part = coeff.first;
    coeff_eval_part = coeff.second;

    no_derivs = std::all_of(pow.begin(), pow.end(), std::bind(std::equal_to<>(), std::placeholders::_1, 0));
}

template <typename T, typename G>
std::pair<std::vector<char>, std::vector<int>> Term<T, G>::getFactorKeys() const
{
    std::vector<char> resulting_factors(std::reduce(pow.begin(), pow.end()));
    std::vector<int>  resulting_deriv_ords(std::reduce(pow.begin(), pow.end()));
    int outer_idx = 0;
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

// Explicit instantiation

template std::vector<std::vector<std::pair<char, int>>>
    cartprod_by_elem<std::vector<std::pair<char, int>>>(std::vector<std::vector<std::pair<char, int>>> const &r1,
                                                        std::vector<std::pair<char, int>> const &r2);

template std::vector<std::vector<std::pair<char, int>>> 
    cartesian_product<std::vector<std::pair<char, int>>>(std::vector<std::vector<std::pair<char, int>>> const &args);

// TODO: Implement other templates of cartesian product, if needed

// getPI

template float getPI();

template double getPI();

template long double getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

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

template std::function<complexf(float)> getElementaryCallable<complexf, float>(const Term<complexf, float>& term);

template std::function<complexf(complexf)> getElementaryCallable<complexf, complexf>(const Term<complexf, complexf>& term);

template std::function<complexd(double)> getElementaryCallable<complexd, double>(const Term<complexd, double>& term);

template std::function<complexd(complexd)> getElementaryCallable<complexd, complexd>(const Term<complexd, complexd>& term);

template std::function<complexdd(long double)> 
    getElementaryCallable<complexdd, long double>(const Term<complexdd, long double>& term);

template std::function<complexdd(complexdd)> 
    getElementaryCallable<complexdd, complexdd>(const Term<complexdd, complexdd>& term);

} // namespace gallite::equation