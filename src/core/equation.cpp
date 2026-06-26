#include <algorithm>
#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <numeric>
#include <utility>
#include <complex>
#include <utility>
#include <cmath>

#include <iostream>

#include "core/equation.hpp"
#include "core/operator.hpp"

#include "array/array.hpp"
#include "array/linalg.hpp"

#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"

typedef unsigned int uint;
// typedef long int lint;
typedef long unsigned int luint;
// typedef std::tuple<lint, lint> index2d;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

namespace gallite::equation{

using std::pair;
using std::map;
using array::Array;

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

#ifndef PARAMARR
#define PARAMARR(T) Array<T>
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
ParamInitializer<T, G>::ParamInitializer(luint param_count, uint var_name, const prod::Domain1D<G>& domain,
                                         const std::vector<operators::BoundaryCond<G, T>>& operators, luint n_freq)
: param_count(param_count), domain(domain)
{
    luint dsize = domain.size(true);
    if (n_freq <= 0 || n_freq > dsize)
        n_freq = domain.size(true);
    
    for (operators::BoundaryCond<G, T> const& bc : operators)
    {
        if ((bc.bctype == operators::CondType::Dirichlet) && (bc.var == var_name))
            dirichlet_bc.push_back(bc);
        else if ((bc.bctype == operators::CondType::Neumann) && (bc.var == var_name))
            neumann_bc.push_back(bc);
    }

    if (neumann_bc.size() == 0)
    {
        if (dirichlet_bc.size() == 1)
        {    
            Array<T> fparams = fourier::fft<T>(array::full_like<T, G>(domain.getGrid(true), dirichlet_bc.at(0).value))/T(dsize);
                         
            parameters.append(fparams.get_slice(std::make_tuple(luint(0), luint(n_freq/2), 1)));
            parameters.append(fparams.get_slice(std::make_tuple(dsize - luint(n_freq/2), dsize, -1)));
            parameters.append(array::zeros<T>(param_count - n_freq));
        }

        else if (dirichlet_bc.size() == 2)
        {
            Array<T> interp_vals = array::linspace<T>(0, 1, dsize);
            for (auto it = interp_vals.begin(); it != interp_vals.end(); ++it)
            {
                *it = (T(1.) - *it) * dirichlet_bc.at(0).value + *it * dirichlet_bc.at(1).value;
            }

            Array<T> fparams = fourier::fft(interp_vals) / T(dsize);
            
            parameters.append(fparams.get_slice(std::make_tuple(0, luint(n_freq/2), 1)));
            
            parameters.append(fparams.get_slice(std::make_tuple(dsize - luint(n_freq/2), dsize, -1)));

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
            Array<G> grid = domain.getGrid(true);
            Array<T> interp_vals = array::matchTypes<T, G>(grid);
            interp_vals = interp_vals.apply([b = dirichlet_bc.at(0).value, k = neumann_bc.at(0).value, pos = domain.left()]
                                            (T arg)
                                            {return (arg - pos) * k + b;});
            
            Array<T> fparams = fourier::fft(interp_vals)/T(dsize);
            
            parameters.append(fparams.get_slice(std::make_tuple(0, luint(n_freq/2), 1)));
            parameters.append(fparams.get_slice(std::make_tuple(dsize - luint(n_freq/2), dsize, -1)));

            Array<T> param_poly = array::zeros<T>(param_count - n_freq);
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


pair<std::set<uint>, map<uint, uint>> 
    aggregateSystemVarInfo(const std::vector<pair<std::set<uint>, map<uint, uint>>> args)
{
    std::set<uint> aggregated_vars;
    map<uint, uint> aggr_associated_ords;

    for (pair<std::set<uint>, map<uint, uint>> arg_pair : args) // Maybe, switch to using objects by reference
    {
        aggregated_vars.merge(arg_pair.first);

        for (auto const& [var, max_ord] : arg_pair.second)
        {
            if (aggr_associated_ords.find(var) == aggr_associated_ords.end())
            {
                aggr_associated_ords.emplace(std::make_pair(var, max_ord));
            }
            else
            {
                if (aggr_associated_ords.at(var) < max_ord)
                    aggr_associated_ords.at(var) = max_ord;
            }            
        }
    }
    return std::make_pair(aggregated_vars, aggr_associated_ords);
}


template <typename T, typename G> 
Factor<T, G>::Factor() {} // : func_on_factor(new onfunc::AbstractFuncOnFunc<T>())

template <typename T, typename G> 
Factor<T, G>::Factor(std::vector<uint> vars, std::vector<uint> deriv_orders, uint pow,// std::vector<int> pow, 
                     onfunc::AbstractFuncOnFunc<T> *func_on_factor)
: vars(vars), deriv_orders(deriv_orders), pow(pow), func_on_factor(func_on_factor)
{
    checkSize();

    nonhomogeneous = (pow) ? false : true; // std::all_of(pow.begin(), pow.end(), std::bind(std::equal_to<>(), std::placeholders::_1, 0));
}

template <typename T, typename G> 
pair<std::set<uint>, map<uint, uint>> Factor<T, G>::aggregate_var_info() const
{
    std::set<uint> unique_variables;
    map<uint, uint> associated_orders;

    for (uint idx = 0; idx < vars.size(); idx++)
    {
        unique_variables.insert(vars.at(idx));

        if (associated_orders.find(vars.at(idx)) == associated_orders.end())
        {
            associated_orders.emplace(std::make_pair(vars.at(idx), deriv_orders.at(idx)));
        }
        else
        {
            if (associated_orders.at(vars.at(idx)) < deriv_orders.at(idx))
                associated_orders.at(vars.at(idx)) = deriv_orders.at(idx);
        }
    }

    return std::make_pair(unique_variables, associated_orders);
}

template <typename T, typename G>
void Factor<T, G>::checkSize() const
{
    if (vars.size() != deriv_orders.size())
        throw std::invalid_argument("Elements of terms, describing its factors, do not have the same lengths.");
}

template <typename T, typename G>
uint Factor<T, G>::size() const
{
    return static_cast<uint>(vars.size());
}

template <typename T, typename G>
uint Factor<T, G>::combPower() const
{
    return this->pow;
}

template <typename T, typename G>
bool Factor<T, G>::allIdentity() const
{
    return func_on_factor->is_identity;
}

template <typename T, typename G>
bool Factor<T, G>::checkVarPresence(uint d_var) const
{
    return std::any_of(vars.begin(), vars.end(), std::bind(std::equal_to<>(), std::placeholders::_1, d_var));    
}

template <typename T, typename G>
std::vector<T> Factor<T, G>::createFuncArgs(G arg, map<uint, fourier::CorrectedFourierSeries<T, G>> *series) const
{
    std::vector<T> args;
    args.reserve(this->size());

    for (uint arg_idx = 0; arg_idx < this->size(); arg_idx++)
        args.push_back(series->at(vars.at(arg_idx))(arg, deriv_orders.at(arg_idx)));
    return args;
} 

template <typename T, typename G>
T Factor<T, G>::operator()(G arg, map<uint, fourier::CorrectedFourierSeries<T, G>> *series,
                           uint d_ord, luint param_idx, uint d_var) const
{
    if (d_ord == 1)
    {
        if (std::find(vars.begin(), vars.end(), d_var) != vars.end())
        {
            T val(0.);
            for (uint arg_idx = 0; arg_idx < this->size(); arg_idx++)
            {
                if (vars.at(arg_idx) != d_var)
                    continue;

                T fval = func_on_factor->getDeriv(createFuncArgs(arg, series),
                                                  vars[arg_idx], deriv_orders[arg_idx]);

                std::tuple<std::function<T(G)>, T, uint> temp = series->at(vars.at(arg_idx)).getFactor(param_idx, 0); // FIX ME!!! d_ord -> 0

                T pow_factor;
                if (this->pow > 1)
                {
                    pow_factor = T(this->pow - 1) * std::pow((*func_on_factor)(createFuncArgs(arg, series)), T(this->pow - 1));
                }
                else if (this->pow == 1)
                {
                    pow_factor = T(1.);                    
                }
                else 
                {
                    val += T(0.);
                    continue;
                }

                val += pow_factor * fval * std::get<0>(temp)(arg) * std::exp(std::get<1>(temp) * arg) *
                       T(std::pow(arg, G(std::get<2>(temp))));
            }
            return val;
        }
        else
        {
            return T(0.);
        }
    }
    else if (d_ord == 0)
    {
        return std::pow((*func_on_factor)(createFuncArgs(arg, series)), T(this->pow));
    }
    else
    {
        std::cout << "Got d_ord = " << d_ord << '\n';
        throw std::runtime_error("Factor<T, G>::operator() must be called only with d_ord == 0 or 1, ");
    }
        // throw std::runtime_error("Derivatives of orders, other than  are not supported, and method call can be made only by error");
}


template <typename T, typename G> 
std::function<T(G)> getElementaryCallable(const Term<T, G>& term)
{
    return std::function<T(G)>([const_part = term.coeff_const_part, 
                                func_part  = term.coeff_eval_part->getEvalFunc()](G arg)
                               {return const_part * T(func_part(arg));});
}


template <typename T, typename G>
Term<T, G>::Term(): coeff_eval_part(){}

template <typename T, typename G>
Term<T, G>::Term(std::vector<Factor<T, G>> &factors, T coeff_const_part, 
                 onfunc::AbstractCoeff<G> *&coeff_eval_part)
: coeff_const_part(coeff_const_part), coeff_eval_part(coeff_eval_part), factors(factors)
{
    nonhomogeneity = std::all_of(factors.begin(), factors.end(), [](const Factor<T, G>& arg){return arg.nonhomogeneous;});
}

template <typename T, typename G>
pair<std::set<uint>, map<uint, uint>> Term<T, G>::aggregate_var_info() const
{
    std::vector<pair<std::set<uint>, map<uint, uint>>> factors_info;
    factors_info.reserve(factors.size());
    
    for (uint factor_idx = 0; factor_idx < factors.size(); factor_idx++)
        factors_info.push_back(factors.at(factor_idx).aggregate_var_info());

    return aggregateSystemVarInfo(factors_info);
}

template <typename T, typename G>
void Term<T, G>::setIndepFuncRecalcParams(G a, G b)
{
    this->coeff_eval_part->setIndepFuncRecalcParams(a, b);
}

template <typename T, typename G>
pair<std::vector<uint>, std::vector<uint>> Term<T, G>::getFactorKeys() const
{

    uint key_count = std::accumulate(factors.begin(), factors.end(), 0,
                                     [](uint prev, const Factor<T, G> &next){return prev + next.combPower();});
    std::vector<uint> resulting_factors(key_count);
    std::vector<uint> resulting_deriv_ords(key_count);

    uint outer_idx = 0;
    for (auto const& factor : factors)
    {
        for (uint term_var_idx = 0; term_var_idx < factor.vars.size(); term_var_idx++)
        {
            for (uint internal_pow = 0; internal_pow < factor.pow; internal_pow++)
            {
                resulting_factors.at(outer_idx) = factor.vars[term_var_idx];
                resulting_deriv_ords.at(outer_idx) = factor.deriv_orders[term_var_idx];
                outer_idx++;
            }
        }
    }
    return std::make_pair(resulting_factors, resulting_deriv_ords);
}

template <typename T, typename G>
T Term<T, G>::operator()(G arg, map<uint, fourier::CorrectedFourierSeries<T, G>> *series,
                         uint d_ord, luint param_idx, uint d_var) const
{
    if (d_ord > 0)
    {
        // std::cout << "Processing Term<T, G>::operator(): " << d_ord << " param_idx " << param_idx << " at " << arg << " - ";

        if (std::any_of(factors.begin(), factors.end(), [d_var](const Factor<T, G>& arg){return arg.checkVarPresence(d_var);}))
        {
            T non_dep_part(1.);
            T val(0.);
            for (uint factor_idx = 0; factor_idx < this->size(); factor_idx++)
            {
                if (!factors.at(factor_idx).checkVarPresence(d_var))
                {
                    non_dep_part *= (factors.at(factor_idx))(arg, series);
                    continue;
                }
                
                T fval(1.);
                for (uint df_idx = 0; df_idx < this->size(); df_idx++)
                {  
                    if (!factors.at(df_idx).checkVarPresence(d_var))
                        continue;

                    if (df_idx == factor_idx)
                        fval *= (factors.at(factor_idx))(arg, series, 1, param_idx, d_var);
                    else 
                        fval *= (factors.at(factor_idx))(arg, series);
                }
                val += fval;
            }

            val *= non_dep_part;

            return val * coeff_const_part * T((*coeff_eval_part)(arg));
        }
        else
            return T(0.);
    }
    else if (d_ord == 0)
    {
        T val = coeff_const_part * T((*coeff_eval_part)(arg));

        for (uint idx = 0; idx < this->size(); idx++)
            val *= (factors.at(idx))(arg, series);

        return val;
    }
    throw std::runtime_error("Negative derivatives orders are not supported, and method call can be made only by error");
    return T(0.);
}

template <typename T, typename G>
uint Term<T, G>::size() const
{
    return static_cast<uint>(factors.size());
}

template <typename T, typename G>
bool Term<T, G>::allIdentityOnFunc() const
{
    bool all_identity = true;
    for (auto const& factor : factors)
        all_identity = (all_identity && factor.allIdentity());

    return all_identity;
}


template <typename T, typename G>
EquationIndepPart<T, G>::EquationIndepPart(){}

template <typename T, typename G>
EquationIndepPart<T, G>::EquationIndepPart(std::vector<Term<T, G>*> terms, const prod::Domain1D<G>& domain, luint n_freq)
{
    if (n_freq == 0 || n_freq > domain.size())
        n_freq = domain.size(true);

    elementary_callables.reserve(terms.size());

    for (Term<T, G>* const& term : terms)
    {
        std::function<T(G)> temp_func = getElementaryCallable<T, G>(*term); 
        elementary_callables.push_back(std::move(temp_func));
    }

    luint dsize = domain.size(true);
    array::Array<T> partsum = array::zeros<T>(dsize), tempvals;
    array::Array<G> gridvals;
    for (Term<T, G>* const& term : terms)
    {
        gridvals = term->coeff_eval_part->getGridVals(true);
        tempvals = array::matchTypes<T, G>(gridvals.squeeze());

        partsum = term->coeff_const_part * tempvals + partsum; 
    }

    Array<G> fftfreq_full = domain.freqs;
    partsum = fourier::fft(partsum);

    partsum = fourier::fourierCoeffToIntegration(partsum, domain);

    fourier_repr.append(partsum.get_slice(std::make_tuple(0, luint(n_freq/2), 1)));
    fftfreq.append(fftfreq_full.get_slice(std::make_tuple(0, luint(n_freq/2), 1)));
    fourier_repr.append(partsum.get_slice(std::make_tuple(dsize - luint(n_freq/2), dsize, -1)));
    fftfreq.append(fftfreq_full.get_slice(std::make_tuple(dsize - luint(n_freq/2), dsize, -1)));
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
        return std::function<T(G)>([this](G arg){UNUSED(arg); return T(0.);});
}

template <typename T, typename G>
T EquationIndepPart<T, G>::operator()(G arg) const
{
    return this->getCallable()(arg);
}

template <typename T, typename G>
T EquationIndepPart<T, G>::getFourier(luint comp_idx) const
{
    return fourier_repr.at(comp_idx);
}

template <typename T, typename G>
UnreducedPartEval<T, G>::UnreducedPartEval()
: d_ord(0), p_idx(0), key(0) {}

template <typename T, typename G>
UnreducedPartEval<T, G>::UnreducedPartEval(std::vector<Term<T, G>*> terms, 
                                           map<uint, fourier::CorrectedFourierSeries<T, G>>* series,
                                           uint d_ord, luint p_idx, uint key)
: d_ord(d_ord), p_idx(p_idx), key(key), terms(terms), series(series) 
{}

template <typename T, typename G>
T UnreducedPartEval<T, G>::operator()(G arg) const // volatile
{
    T val(0.);
    
    for (Term<T, G>* const& term : this->terms) // (int idx = 0; idx < terms.size(); idx++) //
    {
        val += term->operator()(arg, this->series, this->d_ord, this->p_idx, this->key);
    }

    return val;
}

template <typename T, typename G>
array::Array<T> UnreducedPartEval<T, G>::apply(const array::Array<G> arg) const // volatile
{
    array::Array<T> res = array::ones<T>(arg.shape);

    for (luint idx = 0; idx < arg.size(); idx++)
        res.at(idx) = this->operator()(arg.at(idx));
    
    return res;
}


template <typename T, typename G>
UnreducedPart<T, G>::UnreducedPart(){
    empty = true;
}

template <typename T, typename G>
UnreducedPart<T, G>::UnreducedPart(std::vector<Term<T, G>> terms, 
                                   map<uint, fourier::CorrectedFourierSeries<T, G>> *series,
                                   const prod::Domain1D<G> &domain,
                                   luint n_freq)
: domain(domain), terms(terms)
{
    if (terms.size() == 0)
        empty = true;
    else
    {
        empty = false;

        if (n_freq == 0 || n_freq > domain.size(true))
            n_freq = domain.freqs.size();

        // this->n_
        fft_comp = Array<T>(n_freq);
        std::cout << "In UnreducedPart<T, G>::UnreducedPart constr: " << n_freq << " and " << domain.size() << '\n';
        std::cout << "fft_comp.size() " << fft_comp.size() << '\n';

        this->series = series;
    }
}

template <typename T, typename G>
void UnreducedPart<T, G>::setEvalFunc()
{
    std::vector<Term<T, G>*> terms_pointers;
    terms_pointers.reserve(this->terms.size());
    for (uint idx = 0; idx < this->terms.size(); idx++)
        terms_pointers.push_back(&(this->terms.at(idx)));

    if (terms.size() != 0)
    {
        this->eval_func = UnreducedPartEval<T, G>(terms_pointers, this->series);

        luint total_params = std::accumulate(std::begin(*(this->series)), std::end(*(this->series)), luint(0),
                                             [] (luint value, const pair<uint, fourier::CorrectedFourierSeries<T, G>>& p)
                                             { return value + p.second.getParamCount();});

        this->grad_funcs.reserve(total_params);

        for (auto const& [key, var_series] : *(this->series))
        {
            for (luint p_idx = 0; p_idx < var_series.getParamCount(); p_idx++)
            {
                this->grad_funcs.push_back(UnreducedPartEval<T, G>(terms_pointers, this->series, 1, p_idx, key));
            }
        }
    }
}

template <typename T, typename G>
luint UnreducedPart<T, G>::nFreq() const
{
    return fft_comp.size();
}

template <typename T, typename G>
void UnreducedPart<T, G>::update() // Recalculate FFT, based on the new parameters of the CFS, stored in *series
{
    if (!empty)
    {
        luint n_freq = this->nFreq();
        Array<T> fft_comp_full = this->eval_func.apply(domain.getGrid(true));

        // std::cout << "------------------------ UnreducedPart equation part vals ------------------------\n";
        // fft_comp_full.numpyOutput();


        fft_comp_full = fourier::fft(fft_comp_full);

        fft_comp = Array<T>(0);
        fft_comp.append(fft_comp_full.get_slice(std::make_tuple(0, luint(n_freq/2), 1)));
        fft_comp.append(fft_comp_full.get_slice(std::make_tuple(fft_comp_full.size() - luint(n_freq/2),
                                                                fft_comp_full.size(), -1)));

        // std::cout << "------------------------ fft_comp ------------------------\n";
        // fft_comp.numpyOutput();
                                                                
        // Calculate discrepancy of the operator's partial derivatives & its fft
        grad_fft_comp = std::vector<Array<T>>();

        grad_fft_comp.reserve(grad_funcs.size());

        for (luint p_idx = 0; p_idx < grad_funcs.size(); p_idx++)
        {
            fft_comp_full = this->grad_funcs.at(p_idx).apply(domain.grid);

            // std::cout << "------------------------ grad_fft_comp before fft at " << p_idx << " ------------------------\n";
            // fft_comp_full.numpyOutput();       

            fft_comp_full = fourier::fft(fft_comp_full);

            Array<T> temp(0);
            temp.append(fft_comp_full.get_slice(std::make_tuple(0, luint(n_freq/2), 1)));
            temp.append(fft_comp_full.get_slice(std::make_tuple(fft_comp_full.size() - luint(n_freq/2),
                                                                fft_comp_full.size(), -1)));
                                                         
            grad_fft_comp.push_back(temp);
        }
    }
}

template <typename T, typename G>
T UnreducedPart<T, G>::compute(G arg) const
{
    if (empty)
        return T(0.);
    else
        return eval_func(arg);
}

template <typename T, typename G>
T UnreducedPart<T, G>::computeDeriv(G arg, luint param_idx) const
{
    if (empty)
        return T(0.);
    else
        return grad_funcs.at(param_idx)(arg);
}


template <typename T, typename G>
T UnreducedPart<T, G>::getFourier(luint comp_idx) const
{
    if (empty)
        return T(0.);
    else
        return fft_comp.at(comp_idx);
}

template <typename T, typename G>
T UnreducedPart<T, G>::getDerivFourier(luint comp_idx, luint param_idx) const
{
    if (empty)
        return T(0.);
    else
        return grad_fft_comp.at(param_idx).at(comp_idx);
}

template <typename T, typename G>
Equation<T, G>::Equation(){}

template <typename T, typename G>
Equation<T, G>::Equation(std::vector<Term<T, G>> &terms)
: terms(terms)
{
    indep_func_terms.reserve(terms.size());
    unreduced_part_terms.reserve(terms.size());
    params_occurence.reserve(terms.size());

    for (Term<T, G>& term : terms)
    {
        if (term.nonhomogeneity)
        {
            indep_func_terms.push_back(&term);
            continue;
        }

        if (!term.allIdentityOnFunc())
        {
            unreduced_part_terms.push_back(term);
            continue;
        }

        pair<std::vector<uint>, std::vector<uint>> term_vec = term.getFactorKeys();

        std::sort(term_vec.first.begin(), term_vec.first.end(), [](uint c1, uint c2){return c1 < c2;});
        
        if (std::find(params_occurence.begin(), params_occurence.end(), term_vec.first) == params_occurence.end())
            params_occurence.push_back(term_vec.first);
    }
    
    params_occurence.shrink_to_fit();
    indep_func_terms.shrink_to_fit();
    unreduced_part_terms.shrink_to_fit();
}

template <typename T, typename G>
pair<std::set<uint>, map<uint, uint>> Equation<T, G>::aggregate_var_info() const
{
    std::vector<pair<std::set<uint>, map<uint, uint>>> terms_info;
    terms_info.reserve(terms.size());
    for (uint term_idx = 0; term_idx < terms.size(); term_idx++)
        terms_info.push_back(terms.at(term_idx).aggregate_var_info());

    return aggregateSystemVarInfo(terms_info);
}

template <typename T, typename G>
void Equation<T, G>::setSeries(map<uint, fourier::CorrectedFourierSeries<T, G>> *solution_series, 
                               luint n_freq, const prod::Domain1D<G>& domain, bool include_heaviside, G heaviside_eps)
{
    this->solution_series = solution_series;
    for (Term<T, G>& term : terms)
        term.coeff_eval_part->setValuesOnDomain(domain, include_heaviside, heaviside_eps);

    indep_part = EquationIndepPart<T, G>(indep_func_terms, domain, n_freq);
    indep_func_terms.clear();

    unreduced_part = UnreducedPart<T, G>(unreduced_part_terms, solution_series, domain, n_freq);
    unreduced_part.setEvalFunc();
    unreduced_part_terms.clear();
}

template <typename T, typename G>
luint Equation<T, G>::getParamCount()
{
    luint accum_vals(0);
    for (auto const& [key, spec_series] : *solution_series)
    {
        accum_vals += spec_series.getParamCount();
    }
    return accum_vals;
}

template <typename T, typename G>
std::vector<std::vector<pair<uint, luint>>> Equation<T, G>::getParametersKeys() const
{
    // std::cout << "terms.size() " << terms.size() << '\n';
    if (params_occurence.size() == 0)
        throw std::runtime_error("Vector of parameter occurence in equation has not been constructed yet.");
    std::vector<std::vector<pair<uint, luint>>> keys;
    for (std::vector<uint> const& vec : params_occurence)
    {
        std::vector<std::vector<pair<uint, luint>>> param_keys;
        for (uint var : vec)
        {
            std::vector<pair<uint, luint>> var_param_keys;
            for (luint idx_coef = 0; idx_coef < (*solution_series).at(var).getParamCount(); idx_coef++)
            {
                pair<uint, luint> pair = std::make_pair(var, idx_coef);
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
pair<T, std::vector<T>> 
    Equation<T, G>::getODParamMultipliers(const basisfunc::Harmonic<T, G>& basis_exp, luint exp_idx,
                                          const map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                                          const std::vector<std::vector<pair<uint, luint>>>& keys, 
                                          const prod::Domain1D<G>& domain) const
{
    std::vector<T> multipliers(keys.size(), static_cast <T> (0.));

    T additive_val = indep_part.getFourier(exp_idx);

    map<std::vector<pair<uint, luint>>, std::vector<std::tuple<std::vector<std::function<T(G)>>, T, uint>>> multipl_calc_terms;
    map<std::vector<pair<uint, luint>>, 
        std::vector<pair<T, std::function<G(std::tuple<luint, luint>)>>>> multipl_calc_grid_coeffs;
    
    for (Term<T, G> const& term : terms)
    {
        if (term.nonhomogeneity || !term.allIdentityOnFunc())
            continue;

        pair<std::vector<uint>, std::vector<uint>> term_info = term.getFactorKeys();

        std::vector<std::vector<pair<uint, luint>>> mentioned_factors;
        mentioned_factors.reserve(term_info.first.size());
        for (uint key : term_info.first)
        {
            luint params_num = series.at(key).getParamCount();
            std::vector<pair<uint, luint>> term_params_keys_matched;
            term_params_keys_matched.reserve(params_num);
            for (luint param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched.push_back(std::make_pair(key, param_idx));
                
            mentioned_factors.push_back(term_params_keys_matched);
        }

        mentioned_factors = cartesian_product<std::vector<pair<uint, luint>>>(mentioned_factors);

        for (auto const& term_repr_for_parsing : mentioned_factors)
        {
            std::vector<std::function<T(G)>> intrinsic_coeffs;

            intrinsic_coeffs.reserve(term_repr_for_parsing.size());

            T exponential = - basis_exp.exponent;
            uint power = 0;

            for (uint factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<std::function<T(G)>, T, uint> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));

                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
            }

            if (multipl_calc_terms.count(term_repr_for_parsing))
            {
                multipl_calc_terms.at(term_repr_for_parsing).push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
                multipl_calc_grid_coeffs.at(term_repr_for_parsing).push_back(std::make_pair(term.coeff_const_part,
                                                                                            term.coeff_eval_part->callOnDomain(0)));
            }
            else
            {
                std::vector<std::tuple<std::vector<std::function<T(G)>>, T, uint>> multipl_contatining_terms;
                std::vector<pair<T, std::function<G(std::tuple<luint, luint>)>>> coeff_containing_terms;

                multipl_contatining_terms.reserve(terms.size());
                multipl_contatining_terms.push_back(std::make_tuple(intrinsic_coeffs, exponential, power));

                coeff_containing_terms.reserve(terms.size());
                coeff_containing_terms.push_back(std::make_pair(term.coeff_const_part,
                                                                term.coeff_eval_part->callOnDomain(0)));

                multipl_calc_terms.emplace(std::make_pair(term_repr_for_parsing,
                                                          multipl_contatining_terms));
                multipl_calc_grid_coeffs.emplace(std::make_pair(term_repr_for_parsing,
                                                                coeff_containing_terms));
            }
        }
    }

    PyThreadState *_save = NULL; bool python_exec = Py_IsInitialized();//  PyGILState_STATE state;
    luint i; luint mct_size = multipl_calc_terms.size(); luint multiplier_idx; 
    std::vector<basisfunc::TermExpEvalPart<T, G>> eval_func_exp_part;
    std::vector<std::pair<T, std::function<G(std::tuple<luint, luint>)>>> eval_func_coeff_part;
    auto calc_term = multipl_calc_terms.begin();
    auto calc_coeff = multipl_calc_grid_coeffs.begin();

    if (python_exec)
    {    
        _save = PyEval_SaveThread();
        python_exec = true;
    }

    #pragma omp parallel for \
    shared(keys, mct_size, multipl_calc_terms, multipl_calc_grid_coeffs, multipliers, domain) \
    private(i, multiplier_idx, eval_func_exp_part, eval_func_coeff_part, calc_term, calc_coeff) // state , python_exec
    for(i = 0; i < mct_size; i++)
    {
        calc_term = multipl_calc_terms.begin();
        std::advance(calc_term, i);

        calc_coeff = multipl_calc_grid_coeffs.begin();
        std::advance(calc_coeff, i);

        multiplier_idx = std::find(keys.begin(), keys.end(), calc_term->first) - keys.begin();

        eval_func_exp_part = fourier::constructExpPart<T, G>(calc_term->second);

        eval_func_coeff_part = calc_coeff->second;

        if (calc_term->second.size() != calc_coeff->second.size())
            throw std::runtime_error("Mismatching number of coefficients and terms.");

        multipliers[multiplier_idx] += prod::integrate_GQ<T, G>(eval_func_exp_part,
                                                                eval_func_coeff_part,
                                                                domain);

    }

    if (_save)
    {
        PyEval_RestoreThread(_save);
    }

    return std::make_pair(additive_val, multipliers);
}


template <typename T, typename G>
pair<T, std::vector<T>> 
    Equation<T, G>::getCParamMultipliers(const map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                                         const std::vector<std::vector<pair<uint, luint>>>& keys,
                                         G left, G right) const // int loc_idx, bool total_consistency
{
    // This method differs from the getODParamMultipliers only by absence of Fourier domain integration

    T additive_val = indep_part.getCallable()(right) - indep_part.getCallable()(left);
    map<std::vector<pair<uint, luint>>,
        std::vector<std::tuple<std::vector<std::function<T(G)>>, T, uint>>> multipl_calc_terms;
    map<std::vector<pair<uint, luint>>, 
        std::vector<pair<T, std::function<G(std::tuple<luint, luint>)>>>> multipl_calc_grid_coeffs;

    for (Term<T, G> const& term : terms)
    {
        if (term.nonhomogeneity || !term.allIdentityOnFunc())
            continue;

        pair<std::vector<uint>, std::vector<uint>> term_info = term.getFactorKeys();
        

        std::vector<std::vector<pair<uint, luint>>> mentioned_factors;
        mentioned_factors.reserve(term_info.first.size());
        for (uint key : term_info.first)
        {
            luint params_num = series.at(key).getParamCount();
            std::vector<pair<uint, luint>> term_params_keys_matched;
            term_params_keys_matched.reserve(params_num);
            for (luint param_idx = 0; param_idx < params_num; param_idx++)
                term_params_keys_matched.push_back(std::make_pair(key, param_idx));
            mentioned_factors.push_back(term_params_keys_matched);
        }

        mentioned_factors = cartesian_product<std::vector<pair<uint, luint>>>(mentioned_factors);
        
        for (auto const& term_repr_for_parsing : mentioned_factors)
        {
            std::vector<std::function<T(G)>> intrinsic_coeffs;
            intrinsic_coeffs.reserve(term_repr_for_parsing.size());
            T exponential(0.);
            uint power = 0;

            for (uint factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
            {
                std::tuple<std::function<T(G)>, T, uint> factor_eval_parts = 
                series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                             term_info.second.at(factor_idx));
                
                intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                exponential += std::get<1>(factor_eval_parts);
                power += std::get<2>(factor_eval_parts);
            }

            if (multipl_calc_terms.count(term_repr_for_parsing))
            {
                multipl_calc_terms.at(term_repr_for_parsing).push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
                multipl_calc_grid_coeffs.at(term_repr_for_parsing).push_back(std::make_pair(term.coeff_const_part, 
                                                                                            term.coeff_eval_part->callOnDomain(1)));
            }
            else
            {
                std::vector<std::tuple<std::vector<std::function<T(G)>>, T, uint>> multipl_contatining_terms;
                std::vector<pair<T, std::function<G(std::tuple<luint, luint>)>>> coeff_containing_terms;

                multipl_contatining_terms.reserve(terms.size());
                multipl_contatining_terms.push_back(std::make_tuple(intrinsic_coeffs, exponential, power));
                
                coeff_containing_terms.reserve(terms.size());
                coeff_containing_terms.push_back(std::make_pair(term.coeff_const_part,
                                                                term.coeff_eval_part->callOnDomain(1)));

                multipl_calc_terms.emplace(std::make_pair(term_repr_for_parsing,
                                                          multipl_contatining_terms));
                multipl_calc_grid_coeffs.emplace(std::make_pair(term_repr_for_parsing,
                                                                coeff_containing_terms));
            }
        }
    }

    luint i(0); luint mct_size = multipl_calc_terms.size(); luint multiplier_idx(0);

    auto calc_term = multipl_calc_terms.begin();
    auto calc_coeff = multipl_calc_grid_coeffs.begin();    

    PyThreadState *_save = NULL; bool python_exec = Py_IsInitialized();
    std::vector<basisfunc::TermExpEvalPart<T, G>> eval_func_exp_part;
    std::vector<std::pair<T, std::function<G(std::tuple<luint, luint>)>>> eval_func_coeff_part;    
    std::vector<T> multipliers(keys.size(), static_cast <T> (0.));

    T right_sum, left_sum;
    uint term_idx;

    if (python_exec)
    {    
        _save = PyEval_SaveThread();
        python_exec = true;
    }

    #pragma omp parallel for \
    shared(keys, mct_size, multipl_calc_terms, multipl_calc_grid_coeffs, multipliers, right, left) \
    private(i, multiplier_idx, term_idx, eval_func_exp_part, eval_func_coeff_part, right_sum, left_sum, calc_term, calc_coeff)
    for(i = 0; i < mct_size; i++)
    {
        calc_term = multipl_calc_terms.begin();
        std::advance(calc_term, i);

        calc_coeff = multipl_calc_grid_coeffs.begin();
        std::advance(calc_coeff, i);

        multiplier_idx = static_cast <luint> (std::find(keys.begin(), keys.end(), calc_term->first) - keys.begin());

        eval_func_exp_part = fourier::constructExpPart<T, G>(calc_term->second);
        eval_func_coeff_part = calc_coeff->second;
        right_sum = T(0); left_sum = T(0);

        for (term_idx = 0; term_idx < eval_func_exp_part.size(); term_idx++)
        {
            right_sum += eval_func_coeff_part.at(term_idx).first * eval_func_exp_part.at(term_idx)(right)*
                         eval_func_coeff_part.at(term_idx).second(std::make_pair(1, 0));

            left_sum += eval_func_coeff_part.at(term_idx).first * eval_func_exp_part.at(term_idx)(left)*
                        eval_func_coeff_part.at(term_idx).second(std::make_pair(0, 0));
        }
        
        multipliers.at(multiplier_idx) += right_sum - left_sum;
    }

    if (_save)
    {
        PyEval_RestoreThread(_save);
    }

    return std::make_pair(additive_val, multipliers);
}

template <typename T, typename G>
pair<std::vector<uint>, std::vector<uint>> aggregateSystemVarInfo(const std::vector<Equation<T, G>>& equations)
{
    std::vector<pair<std::set<uint>, map<uint, uint>>> equations_info;
    equations_info.reserve(equations.size());
    for (uint equation_idx = 0; equation_idx < equations.size(); equation_idx++)// (Equation<T, G> const& eq : equations)
        equations_info.push_back(equations.at(equation_idx).aggregate_var_info());
    pair<std::set<uint>, map<uint, uint>> info = aggregateSystemVarInfo(equations_info);

    std::vector<uint> variables(info.first.size());
    std::vector<uint> deriv_ords(info.first.size(), 0);

    std::copy(info.first.begin(), info.first.end(), variables.begin());

    for (auto const& [var, ord] : info.second)
        deriv_ords.at(var) = ord;

    return std::make_pair(variables, deriv_ords);
}

// Explicit instantiation

template std::vector<std::vector<pair<uint, luint>>>
    cartprod_by_elem<std::vector<pair<uint, luint>>>(std::vector<std::vector<pair<uint, luint>>> const &r1,
                                                        std::vector<pair<uint, luint>> const &r2);

template std::vector<std::vector<pair<uint, luint>>> 
    cartesian_product<std::vector<pair<uint, luint>>>(std::vector<std::vector<pair<uint, luint>>> const &args);

// TODO: Implement other templates of cartesian product, if needed

// getPI

template float getPI();

template double getPI();

template long double getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

// Factors

template struct Factor<complexf, float>;

template struct Factor<complexf, complexf>;

template struct Factor<complexd, double>;

template struct Factor<complexd, complexd>;

template struct Factor<complexdd, long double>;

template struct Factor<complexdd, complexdd>;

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

// UnreducedPartEval

template class UnreducedPartEval<complexf, float>;

template class UnreducedPartEval<complexf, complexf>;

template class UnreducedPartEval<complexd, double>;

template class UnreducedPartEval<complexd, complexd>;

template class UnreducedPartEval<complexdd, long double>;

template class UnreducedPartEval<complexdd, complexdd>;

// UnreducedPart

template class UnreducedPart<complexf, float>;

template class UnreducedPart<complexf, complexf>;

template class UnreducedPart<complexd, double>;

template class UnreducedPart<complexd, complexd>;

template class UnreducedPart<complexdd, long double>;

template class UnreducedPart<complexdd, complexdd>;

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

// aggregateSystemVarInfo

template pair<std::vector<uint>, std::vector<uint>>
    aggregateSystemVarInfo<complexf, float>(const std::vector<Equation<complexf, float>>& equations);

template pair<std::vector<uint>, std::vector<uint>>
    aggregateSystemVarInfo<complexf, complexf>(const std::vector<Equation<complexf, complexf>>& equations);

template pair<std::vector<uint>, std::vector<uint>>
    aggregateSystemVarInfo<complexd, double>(const std::vector<Equation<complexd, double>>& equations);

template pair<std::vector<uint>, std::vector<uint>>
    aggregateSystemVarInfo<complexd, complexd>(const std::vector<Equation<complexd, complexd>>& equations);

template pair<std::vector<uint>, std::vector<uint>>
    aggregateSystemVarInfo<complexdd, long double>(const std::vector<Equation<complexdd, long double>>& equations);

template pair<std::vector<uint>, std::vector<uint>>
    aggregateSystemVarInfo<complexdd, complexdd>(const std::vector<Equation<complexdd, complexdd>>& equations); 


} // namespace gallite::equation