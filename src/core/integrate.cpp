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

#include "array/array.hpp"
#include "array/optimize.hpp"

#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"
#include "basisfunc/prod.hpp"

#include "core/discrepancies.hpp"
#include "core/equation.hpp"

#include "core/integrate.hpp"

typedef unsigned int uint;
// typedef long int lint;
typedef long unsigned int luint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

namespace gallite::integrate{

template <typename T, typename G>
Integrate<T, G>::Integrate(std::vector<equation::Equation<T, G>> &equations, prod::Domain1D<G> domain, 
                           std::vector<operators::BoundaryCond<G, T>> bconds, 
                           luint n_freq, bool include_heaviside)
: domain(domain) 
{
    std::cout << "In Integrate obj constructor;\n";
    auto [variables, orders] = equation::aggregate_system_var_info<T, G>(equations);
    this->variables = variables;

    array::Array<G> freq = domain.getFreqs();
    luint freq_size = freq.size();
    if (n_freq == 0)
        n_freq = freq.size();

    if (n_freq % 2)
        n_freq += 1;

    std::cout << "Setting harmonic basis with freqs: ";
    harmonic_basis.reserve(n_freq);
    for (luint idx = 0; idx < luint(n_freq/2); idx++)
    {
        std::cout << (domain.right() - domain.left()) * freq.at(idx) << ' ';
        harmonic_basis.push_back(basisfunc::Harmonic<T, G>( (domain.right() - domain.left()) * freq.at(idx)));
    }

    for (luint idx = 0; idx < luint(n_freq/2); idx++)
    {
        std::cout << (domain.right() - domain.left()) * freq.at(freq_size - 1 - idx) << ' ';
        harmonic_basis.push_back(basisfunc::Harmonic<T, G>((domain.right() - domain.left()) * freq.at(freq_size - 1 - idx)));
    }
    std::cout << '\n';

    // SETTING FOURIER SERIES OF THE REQUIRED LENGTHS AND COMPOSITION
    for (luint var_idx = 0; var_idx < variables.size(); var_idx++)
    {
        series.emplace(variables.at(var_idx), fourier::CorrectedFourierSeries<T, G>(variables.at(var_idx), orders.at(var_idx),
                                                                                    domain, harmonic_basis, include_heaviside));
    }

    luint cur_init_pos(0);
    luint heaviside_params_count(0);
    if (include_heaviside)
        heaviside_params_count = domain.grid.size() - 2;
    luint total_params((n_freq + heaviside_params_count) * variables.size() +
                        std::reduce(orders.begin(), orders.end()) + orders.size());

    std::vector<luint> param_count_comb(variables.size(), 0);

    for (uint var_idx = 0; var_idx < variables.size(); var_idx++)
    {   
        luint param_count = n_freq +                    // Fourier components
                            orders.at(var_idx) + 1 +    // Polynomial components of the series
                            heaviside_params_count;     // Heaviside terms, used to model discontinuities in right part/coeffs

        equation::ParamInitializer<T, G> param_init(param_count, variables.at(var_idx), domain, bconds, n_freq);
        parameters.append(param_init.getParams());

        param_count_comb.at(var_idx) = param_init.getParams().size();
    }

    for (uint var_idx = 0; var_idx < variables.size(); var_idx++)
    {   
        PARAMREF(T) ref(parameters.begin() + cur_init_pos, parameters.begin() + cur_init_pos + param_count_comb.at(var_idx));
        
        series.at(variables.at(var_idx)).setCoeffRef(ref);
        cur_init_pos += param_count_comb.at(var_idx);
    }

    G proportion = 1E-5;
    G heaviside_eps = proportion * ((domain.right() - domain.left()) /
                      static_cast<G> (domain.grid.size() - 1));
            
    for (uint eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        equations.at(eq_idx).setSeries(&series, n_freq, domain, include_heaviside, heaviside_eps);

    setDisrepancies(total_params, bconds, equations, harmonic_basis, include_heaviside, heaviside_eps);
}

template <typename T, typename G>
std::map<uint, fourier::CorrectedFourierSeries<T, G>> Integrate<T, G>::solve(luint epochs, bool levenberg_marquardt_on,
                                                                             bool armijo_on)
{
    // In the further reworks after tests: merge logic with constructor's one and split into multiple methods.
    newton_raphson_solve(T(1E-11), epochs,  levenberg_marquardt_on, armijo_on);
    return series;
}

template <typename T, typename G>
void Integrate<T, G>::setDisrepancies(luint total_params,
                                      std::vector<operators::BoundaryCond<G, T>> bconds,
                                      std::vector<equation::Equation<T, G>> &equations,
                                      std::vector<basisfunc::Harmonic<T, G>> basis,
                                      bool include_heaviside, G heaviside_eps)
{
    UNUSED(total_params); UNUSED(heaviside_eps);

    std::vector<equation::UnreducedPart<T, G>*> unred_parts;
    unred_parts.reserve(equations.size());
    
    for (uint eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        unred_parts.push_back(&(equations.at(eq_idx).unreduced_part));

    // TODO: fix for multivariate equation
    luint eq_conds_count = static_cast<luint>(equations.size()) * basis.size();
    luint cons_conds_count = static_cast<luint>(equations.size()) * (luint(1)+luint(include_heaviside)*(domain.grid.size()-2));
    luint boundary_conds_count = bconds.size();

    discrepancies::OperatorDiscrepancy<T, G> od;
    operator_cond = std::vector<discrepancies::OperatorDiscrepancy<T, G>>(eq_conds_count, od);

    discrepancies::ConsistencyDiscrepancy<T, G> cd;
    consistency_cond = std::vector<discrepancies::ConsistencyDiscrepancy<T, G>>(cons_conds_count, cd); 
    
    discrepancies::InitialCondDiscrepancy<T, G> icd;
    initial_cond = std::vector<discrepancies::InitialCondDiscrepancy<T, G>>(boundary_conds_count, icd);

    std::vector<discrepancies::EvalFunc<T, G>> discrepancies_func(eq_conds_count + cons_conds_count + boundary_conds_count,
                                                                  discrepancies::EvalFunc<T, G>());
                                                            
    std::vector<discrepancies::EvalJacob<T, G>> basic_jac(eq_conds_count + cons_conds_count + boundary_conds_count,
                                                          discrepancies::EvalJacob<T, G>());

    std::vector<std::vector<discrepancies::EvalJacob<T, G>>> discrepancies_jac(eq_conds_count + cons_conds_count +
                                                                               boundary_conds_count, basic_jac);

    luint discr_idx(0), eq_size(equations.size()); 
    for (luint eq_idx = 0; eq_idx < eq_size; eq_idx++)
    {
        luint discr_base = discr_idx;

        luint harmonic_idx;
        // #pragma omp parallel for shared(discr_base, eq_idx, basis, series, equations, domain, operator_cond, discrepancies_func, discrepancies_jac) private(harmonic_idx)
        for (harmonic_idx = 0; harmonic_idx < basis.size(); harmonic_idx++)
        {
            operator_cond.at(basis.size() * eq_idx + harmonic_idx) =
                discrepancies::OperatorDiscrepancy<T, G>(basis.at(harmonic_idx),
                                                         harmonic_idx, series,
                                                         equations.at(eq_idx), domain);

            operator_cond.at(basis.size() * eq_idx + harmonic_idx).createLambdas();
            discrepancies_func.at(discr_base + harmonic_idx) =
                operator_cond.at(basis.size() * eq_idx + harmonic_idx).getEvalLambda();
            discrepancies_jac.at(discr_base + harmonic_idx) =
                operator_cond.at(basis.size() * eq_idx + harmonic_idx).getGradLambda();
        }

        discr_idx += basis.size();

        consistency_cond.at((1 + luint(include_heaviside) * (domain.grid.size()-2)) * eq_idx) = 
            discrepancies::ConsistencyDiscrepancy<T, G>(series, equations.at(eq_idx), 
                                                        std::make_pair(domain.left(),
                                                                       domain.right()));
        consistency_cond.at((1 + luint(include_heaviside) * (domain.grid.size()-2)) * eq_idx).createLambdas();
        discrepancies_func.at(discr_idx) = consistency_cond.at((1 + luint(include_heaviside) *
                                                                (domain.grid.size()-2)) * eq_idx).getEvalLambda();
        discrepancies_jac.at(discr_idx) = consistency_cond.at((1 + luint(include_heaviside) * 
                                                               (domain.grid.size()-2)) * eq_idx).getGradLambda();

        discr_idx++;

        if (include_heaviside)
        {
            for (luint discont_idx = 1; discont_idx < domain.grid.size() - 1; discont_idx++)
            {
                G proportion = 1E-5;
                G EPS = proportion * ((domain.right() - domain.left()) /
                        static_cast<G> (domain.grid.size() - 1));

                consistency_cond.at((1+luint(include_heaviside) * (domain.grid.size()-2)) * eq_idx + discont_idx) = 
                    discrepancies::ConsistencyDiscrepancy<T, G>(series, equations.at(eq_idx), 
                                                                std::make_pair(domain.grid.at(discont_idx) - EPS,
                                                                               domain.grid.at(discont_idx) + EPS));
                consistency_cond.at((1+luint(include_heaviside) * (domain.grid.size()-2)) * 
                    eq_idx + discont_idx).createLambdas();
                discrepancies_func.at(discr_idx) = 
                    consistency_cond.at((1+luint(include_heaviside) * (domain.grid.size()-2)) * 
                        eq_idx + discont_idx).getEvalLambda();
                discrepancies_jac.at(discr_idx) = 
                    consistency_cond.at((1+luint(include_heaviside) * (domain.grid.size()-2)) * 
                        eq_idx + discont_idx).getGradLambda();
                discr_idx++;
            }
        }
    }

    for (luint cond_idx = 0; cond_idx < bconds.size(); cond_idx++)
    {
        initial_cond.at(cond_idx) = discrepancies::InitialCondDiscrepancy<T, G>(series,
                                                                                bconds.at(cond_idx).var, 
                                                                                bconds.at(cond_idx).diff_axes.size(), 
                                                                                bconds.at(cond_idx).loc, 
                                                                                bconds.at(cond_idx).value);
        initial_cond.at(cond_idx).createLambdas();
        discrepancies_func.at(discr_idx) = initial_cond.at(cond_idx).getEvalLambda();
        discrepancies_jac.at(discr_idx) = initial_cond.at(cond_idx).getGradLambda();
        discr_idx++;
    }
    
    solvable = discrepancies::NonlinearSolvable<T, G, 
                                                discrepancies::EvalFunc<T, G>, 
                                                discrepancies::EvalJacob<T, G>>(discrepancies_func,
                                                                                discrepancies_jac,
                                                                                unred_parts);

    // discrepancies.shrink_to_fit();
    // discrepancies_jac.shrink_to_fit();
}


template <typename T, typename G>
PARAMARR(T)& Integrate<T, G>::getParams()
{
    return this->parameters;
}

template <typename T, typename G>
std::map<uint, fourier::CorrectedFourierSeries<T, G>>& Integrate<T, G>::getSeries()
{
    return this->series;
}

template <typename T, typename G>
void Integrate<T, G>::newton_raphson_solve(T eps, luint epochs_max, bool levenberg_marquardt_on, bool armijo_on)
{
    std::cout << "Initiating discrepancy & consistency equation solution with Newton-Raphson method on ";
    std::cout << epochs_max << " epochs and LM flag " << levenberg_marquardt_on << " .\n";
    parameters = optimize::newton_opt(solvable, parameters, eps, epochs_max, levenberg_marquardt_on, armijo_on);
}

template <typename T, typename G>
std::map<uint, array::Array<T>> Integrate<T, G>::get_solutions(const array::Array<G>& grid)
{
    std::map<uint, array::Array<T>> res;
    for (auto const var : this->variables)
    {
        array::Array<T> pred = this->series.at(var)(grid, 0);
        res.emplace(std::make_pair(var, pred));
    }
    return res;
}


template class Integrate<complexf, float>;

// template class Integrate<complexf, complexf>;

template class Integrate<complexd, double>;

// template class Integrate<complexd, complexd>;

template class Integrate<complexdd, long double>;

// template class Integrate<complexdd, complexdd>;

}   // namespace gallite