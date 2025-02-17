#include <algorithm>
#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <numeric>
#include <utility>
#include <complex>

#include "core/equation.hpp"
#include "core/operator.hpp"

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "array/optimize.hpp"

#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef COMPLEX_TO_COMPLEX_LAMBDA
#define COMPLEX_TO_COMPLEX_LAMBDA std::function<complexd(complexd)>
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


template <typename T>
ParamInitializer<T>::ParamInitializer(int param_count, const prod::Domain1D& domain, 
                                      const std::vector<operators::BoundaryCond<T, T>>& operators)
: param_count(param_count), domain(domain)
{
    for (operators::BoundaryCond<T, T> const& bc : operators)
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
            parameters.append(fourier::fft(array::full_like(domain.grid, dirichlet_bc.at(0).value)));
            parameters.append(array::zeros<complexd>(param_count - domain.size()));
        }

        else if (dirichlet_bc.size() == 2)
        {
            array::Array<complexd> interp_vals = array::linspace<complexd>(0, 1, domain.size());
            for (auto it=interp_vals.begin(); it != interp_vals.end(); ++it)
            {
                *it = (complexd(1.) - *it) * dirichlet_bc.at(0).value + *it * dirichlet_bc.at(1).value;
            }
            parameters.append(fourier::fft(interp_vals));
            parameters.append(array::zeros<complexd>(param_count - domain.size()));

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
            array::Array<complexd> interp_vals = domain.grid;
            interp_vals.apply([b = dirichlet_bc.at(0).value, k = neumann_bc.at(0).value](complexd arg)
                                {return arg * k + b;});
            parameters.append(fourier::fft(interp_vals));
            array::Array<complexd> param_poly = array::zeros<complexd>(param_count - domain.size());
            param_poly.at(0) = neumann_bc.at(0).value;
            parameters.append(array::zeros<complexd>(param_count - domain.size()));
        }
    }
    else
    {
        throw std::runtime_error("Selected BC is not yet implemented.");
    }        
}

template <typename T>
PARAMARR(T)& ParamInitializer<T>::getParams()
{
    return parameters;
}

Equation::Equation(std::vector<Term> terms, prod::Domain1D domain)
: terms(terms)
{
    std::vector<Term> indep_func_terms;
    indep_func_terms.reserve(terms.size());
    params_occurence.reserve(terms.size()); // Detect parameter occurence in equation

    for (Term const& term : terms)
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

    indep_part = EquationIndepPart(indep_func_terms, domain);
}

int Equation::getParamCount()
{
    int accum_vals = 0;
    for (auto const& [key, spec_series] : *solution_series)
    {
        accum_vals += spec_series.getParamCount();
    }
    return accum_vals;
}

std::vector<std::vector<std::pair<char, int>>> Equation::getParametersKeys() const // int param_num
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

std::pair<complexd, std::vector<complexd>> 
    Equation::getODParamMultipliers(const basisfunc::Harmonic<complexd>& basis_exp, int exp_idx,
                                    const std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>>& series,
                                    const std::vector<std::vector<std::pair<char, int>>>& keys, const prod::Domain1D& domain) const
{
    std::vector<complexd> multipliers(keys.size(), static_cast <complexd> (0.));
    complexd additive_val = indep_part.getFourier(exp_idx, basis_exp.freq.real());
    
    for (Term const& term : terms)
    {
        if (term.no_derivs)
            continue;

        std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
        
        std::vector<std::vector<std::pair<char, int>>> mentioned_terms;
        for (char key : term_info.first)
        {
            int params_num = std::get<0>(series.at(key).comp_num);
            std::vector<std::pair<char, int>> term_params_keys_matched(params_num);
            for (int param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched[params_num] = std::make_pair(key, param_idx);
            mentioned_terms.push_back(term_params_keys_matched);
        }
        mentioned_terms = cartesian_product(mentioned_terms);

        for (auto const& term_repr_for_parsing : mentioned_terms)
        {
            std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs = {};
            complexd exponential = basis_exp.exponent;
            int power = 0;

            for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, complexd, int> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));

                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
            }

            COMPLEX_TO_COMPLEX_LAMBDA eval_fun = fourier::constructEvalFunc(intrinsic_coeffs, exponential, power); 
                
            int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();
            multipliers[multiplier_idx] += domain.integrate(eval_fun); 
        }
    }
    return std::make_pair(additive_val, multipliers);
}

std::pair<complexd, std::vector<complexd>> 
    Equation::getCParamMultipliers(const std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>>& series,
                                   const std::vector<std::vector<std::pair<char, int>>>& keys,
                                   complexd left, complexd right) const
{
    // This method differs from the getODParamMultipliers only by the lack on Fourier domain integration
    std::vector<complexd> multipliers(keys.size(), static_cast <complexd> (0.));
    complexd additive_val = indep_part.getCallable()(right);

    for (Term const& term : terms)
    {
        if (term.no_derivs)
            continue;

        std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
        
        std::vector<std::vector<std::pair<char, int>>> mentioned_terms;
        for (char key : term_info.first)
        {
            int params_num = std::get<0>(series.at(key).comp_num);
            std::vector<std::pair<char, int>> term_params_keys_matched(params_num);
            for (int param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched[params_num] = std::make_pair(key, param_idx);
            mentioned_terms.push_back(term_params_keys_matched);
        }
        mentioned_terms = cartesian_product(mentioned_terms);

        for (auto const& term_repr_for_parsing : mentioned_terms)
        {
            std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs = {};
            complexd exponential(0.);
            int power = 0;

            for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, complexd, int> factor_eval_parts = 
                series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                             term_info.second.at(factor_idx));

                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
            }

            COMPLEX_TO_COMPLEX_LAMBDA eval_fun = fourier::constructEvalFunc(intrinsic_coeffs, exponential, power); 
                
            int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();
            multipliers[multiplier_idx] += (eval_fun(right) - eval_fun(left)); 
        }
    }
    return std::make_pair(additive_val, multipliers);
}


EquationIndepPart::EquationIndepPart(){}

EquationIndepPart::EquationIndepPart(std::vector<Term> terms, prod::Domain1D& domain)
{
    std::transform(terms.begin(), terms.end(), elementary_callables.begin(), 
                    [=](Term& term){return [const_part = term.coeff_const_part, func_part = term.coeff_eval_part]
                                            (complexd arg){return const_part * func_part(arg);};});

    array::Array<complexd> values = domain.grid;

    values.apply(this->getCallable());
    fourier_repr = fourier::fft(values);
}

COMPLEX_TO_COMPLEX_LAMBDA EquationIndepPart::getCallable() const
{
    return [this](complexd arg){return std::accumulate(this->elementary_callables.begin(), this->elementary_callables.end(),
                                                        complexd(0.), [arg](complexd prev_vals, 
                                                                            COMPLEX_TO_COMPLEX_LAMBDA cur_callable)
                                                                    {return prev_vals + cur_callable(arg);});};
}

complexd EquationIndepPart::operator()(complexd arg) const
{
    return this->getCallable()(arg);
}

complexd EquationIndepPart::getFourier(int comp_idx, double freq) const
{
    if (this->fftfreq.at(comp_idx) != freq)
        throw std::runtime_error("Frequecies of decomposition does not match Fourier basis freq");
    return fourier_repr.at(comp_idx);
}


Term::Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow,
           std::tuple<COMPLEX_TO_COMPLEX_LAMBDA> funcs_on_factors, // Maybe, create custom object for better differentiation 
           std::tuple<complexd, COMPLEX_TO_COMPLEX_LAMBDA> coeff) //  = {complexd(1.), [](complexd arg){return complexd(1.);}}
: vars(vars), deriv_keys(deriv_keys), pow(pow)
{
    coeff_const_part = std::get<0>(coeff);
    coeff_eval_part = std::get<1>(coeff);

    no_derivs = std::all_of(pow.begin(), pow.end(), std::bind(std::equal_to<>(), std::placeholders::_1, 0));
}

std::pair<std::vector<char>, std::vector<int>> Term::getFactorKeys() const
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


template <typename T>
Discrepancy<T>::Discrepancy(){}

template <typename T>
void Discrepancy<T>::constructParamIdxs(const Equation& input_equation)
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

template <typename T>
void Discrepancy<T>::setGradLambdas() // int param_num
{
    this->grad_lambdas.reserve(param_idxs.size());

    for (int deriv_param_idx = 0; deriv_param_idx < param_idxs.size(); deriv_param_idx++)
    {
        grad_lambdas.push_back(this->partialDeriv(deriv_param_idx));
    }
}

template <typename T>
void Discrepancy<T>::setEvalLambda()
{
    if (precalculated_multipliers.size() != parameters_keys.size())
        throw std::runtime_error{"Mismatch of param multipliers & their keys."};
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

template <typename T>
std::function<T(PARAMARR(T))> Discrepancy<T>::partialDeriv(int deriv_param_idx)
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

template <typename T>
T Discrepancy<T>::eval(PARAMARR(T) parameters)
{
    return this->eval_lambda(parameters);
}

template <typename T>
T Discrepancy<T>::diff(PARAMARR(T) parameters, int param_idx)
{
    return this->grad_lambdas.at(param_idx)(parameters);
}


template <typename T>
OperatorDiscrepancy<T>::OperatorDiscrepancy(const basisfunc::Harmonic<T>& basis_exp, int harmonic_idx,
                                            const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                                            const Equation& input_equation, const prod::Domain1D& domain)
{
    this->constructParamIdxs(input_equation);
    
    std::vector<std::vector<std::pair<char, int>>> parameters_keys = input_equation.getParametersKeys();
    auto precalc = input_equation.getODParamMultipliers(basis_exp, harmonic_idx, series, 
                                                        parameters_keys, domain);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;

    this->setEvalLambda();
    this->setGradLambdas();
}


template <typename T, typename G>
ConsistencyDiscrepancy<T, G>::ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                                                     const Equation& input_equation, std::pair<G, G> loc)
{
    this->constructParamIdxs(input_equation);

    std::vector<std::vector<std::pair<char, int>>> parameters_keys = input_equation.getParametersKeys();
    auto precalc = input_equation.getCParamMultipliers(series, parameters_keys, loc.first, loc.second);
    this->precalculated_additive     = precalc.first;
    this->precalculated_multipliers  = precalc.second;

    this->setEvalLambda();
    this->setGradLambdas();
}


template <typename T>
InitialCondDiscrepancy<T>::InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                                                  const Equation& input_equation, char var, int ord, T loc, T val) // TODO: implement arbitrary operator form
{
    int condition_param_count = series.at(var).getParamCount();

    this->constructParamIdxs(input_equation);

    this->precalculated_additive = -val;
    this->precalculated_multipliers.reserve(condition_param_count);
    this->parameters_keys.reserve(condition_param_count);


    for (int param_idx = 0; param_idx < condition_param_count; param_idx++) // series.at(condition_param_count)
    {
        const std::tuple<std::function<T(T)>, T, int> factor_comp = series.at(var).getFactor(param_idx, ord);

        if (std::get<2>(factor_comp) == 0)
            this->precalculated_multipliers[param_idx] = std::get<0>(factor_comp)(loc) *
                                                            std::exp(std::get<1>(factor_comp)*loc);
        else
            this->precalculated_multipliers[param_idx] = std::get<0>(factor_comp)(loc) *
                                                            std::pow(loc, std::get<2>(factor_comp));

        this->parameters_keys[param_idx] = {std::make_pair(var, param_idx)};
    }
}

Integrate::Integrate(std::vector<Equation> equations, prod::Domain1D domain, std::vector<char> variables, std::vector<int> orders,
                     std::vector<operators::BoundaryCond<complexd, complexd>> bconds, int n_freq)
: variables(variables)
{
    std::vector<complexd> fourier_basis_freqs(n_freq);
    harmonic_basis.reserve(n_freq);
    for (int idx = 0; idx < n_freq; idx++) // Introduce freqs from negative idxs
    {
        fourier_basis_freqs.at(idx) = static_cast <complexd> (1.* idx / domain.right());
        harmonic_basis.push_back(basisfunc::Harmonic<complexd>(complexd(0.)));
    }
    
    // SETTING FOURIER SERIES OF THE REQUIRED LENGTHS AND COMPOSITION
    for (char var : variables)
    {
        series.emplace(var, fourier::CorrectedFourierSeries<complexd, complexd>(var, 
                                                                                orders.at(var),
                                                                                domain,
                                                                                harmonic_basis));
    }

    for (char key : variables)
    {   
        int param_count = domain.grid.size() +    // Fourier components
                            orders.at(key) + 1 +    // Polynomial components of the series
                            domain.grid.size() - 2; // Heaviside terms, used to model discontinuities in right part/coeffs
        ParamInitializer<complexd> param_init(param_count, domain, bconds);
        parameters.append(param_init.getParams());

        PARAMREF(complexd) ref(parameters.begin(), parameters.end());
        series.at(key).setCoeffRef(ref);
    }
    
    // SETTING DISCREPANCIES & THEIR CONTAINMENT ARRAYS
    // SETTING DISCREPANCIES JACOBIAN & THEIR CONTAINMENT ARRAYS
    setDisrepancies(bconds, equations, harmonic_basis);
}

std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>> Integrate::solve(int epochs)
{
    // In the further reworks after tests: merge logic with constructor's one and split into multiple methods.
    newton_raphson_solve(epochs); // Run multiple solutions with different initializer params, 
                                    // if the max number of factors in terms not "1"
    return series;
}

void Integrate::setDisrepancies(std::vector<operators::BoundaryCond<complexd, complexd>> bconds, 
                                std::vector<Equation> equations, std::vector<basisfunc::Harmonic<complexd>> basis)
{
    for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
    { // Parse cond number, coupled with op, consistency & BC discrepancies, usr basis func and other stuff...
        for (int harmonic_idx = 0; harmonic_idx < basis.size(); harmonic_idx++)// (basisfunc::Harmonic<complexd> const& harmonic : basis)
        {
            OperatorDiscrepancy<complexd> discr_constructor(basis.at(harmonic_idx), harmonic_idx, series, 
                                                            equations.at(eq_idx), domain);
            discrepancies.push_back(discr_constructor.eval_lambda);
            discrepancies_jac.push_back(discr_constructor.grad_lambdas);
        }

        ConsistencyDiscrepancy<complexd, complexd> 
        consistency_discr(series, equations.at(eq_idx), std::make_pair(domain.left(), domain.right()));
        discrepancies.push_back(consistency_discr.eval_lambda);
        discrepancies_jac.push_back(consistency_discr.grad_lambdas);

        for (int discont_idx = 1; discont_idx < domain.grid.size() - 1; discont_idx++)
        {
            double proportion = 1E-5;
            complexd EPS = proportion * ((domain.right() - domain.left()) / 
                                            static_cast<complexd> (domain.grid.size() - 1));

            ConsistencyDiscrepancy<complexd, complexd> 
            consistency_discr(series, equations.at(eq_idx), std::make_pair(domain.grid.at(discont_idx) - EPS, 
                                                                            domain.grid.at(discont_idx) + EPS));
            discrepancies.push_back(consistency_discr.eval_lambda);
            discrepancies_jac.push_back(consistency_discr.grad_lambdas);                
        }

        for (operators::BoundaryCond<complexd, complexd> const& cond : bconds)
        {
            InitialCondDiscrepancy<complexd> cond_discr(series, equations.at(eq_idx), cond.var, 
                                                        cond.diff_axes.size(), cond.loc, cond.value);
            discrepancies.push_back(cond_discr.eval_lambda);
            discrepancies_jac.push_back(cond_discr.grad_lambdas);
        }
    }
}

PARAMARR(complexd)& Integrate::getParams()
{
    return this->parameters;
}

std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>>& Integrate::getSeries()
{
    return this->series;
}

// void Integrate::updateValues(PARAMARR(complexd) params)
// {
//     for (int comp_idx = 0; comp_idx < discrepancies.size(); comp_idx++)
//     {
//         disr_vals.at(comp_idx) = discrepancies[comp_idx](params);
//     }
// }

// void Integrate::updateJacobian(PARAMARR(complexd) params)
// {
//     for (int var_idx = 0; var_idx < discrepancies.size(); var_idx++)
//     {
//         for (int discr_idx = 0; discr_idx < discrepancies.size(); discr_idx++)
//         {
//             jacobian_vals.at({discr_idx, var_idx}) = discrepancies_jac.at(discr_idx).at(var_idx)(params);
//         }
//     } 
// }

void Integrate::newton_raphson_solve(double eps, int epochs_max) //  = 1E5 int include_fourier, int include_poly, int include_discont
{        //  = 1  = 1  = 1
    parameters = optimize::newton_opt(discrepancies, discrepancies_jac, parameters, eps, epochs_max);
    // for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    // {
    //     updateValues(parameters);
    //     updateJacobian(parameters);

    //     array::Array<complexd> param_increment = linalg::solve(jacobian_vals, disr_vals);

    //     parameters += param_increment;

    //     if (std::all_of(param_increment.begin(), param_increment.end(), [eps](complexd p){return std::abs(p) < eps;}))
    //     {
    //         break;
    //     }
    // }
}

} // namespace gallite::equation