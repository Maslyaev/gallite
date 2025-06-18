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

namespace gallite::integrate{

template <typename T, typename G>
Integrate<T, G>::Integrate(std::vector<equation::Equation<T, G>> &equations, prod::Domain1D<G> domain, 
                        //    std::vector<int> variables, std::vector<int> orders,
                           std::vector<operators::BoundaryCond<G, T>> bconds, 
                           int n_freq, bool include_heaviside)
: domain(domain) // variables(variables), 
{
    // std::vector<int> orders; std::vector<int> variables;
    std::cout << "In Integrate obj constructor;\n";
    auto [variables, orders] = equation::aggregate_system_var_info<T, G>(equations);
    this->variables = variables;

    // std::cout << "Initialized Integrate object with " << variables.size() << "vars & " << orders.size() << " ords;\n";    
    array::Array<G> freq = domain.getFreqs();
    // std::cout << "N freqs" << freq.size() << '\n';
    int freq_size = freq.size();
    if (n_freq <= 0)
        n_freq = freq.size();

    if (n_freq % 2)
        n_freq += 1;

    harmonic_basis.reserve(n_freq);
    // std::cout << "Included heaviside terms in the sol. series: " << include_heaviside << " in setting freqs ";
    for (int idx = 0; idx < int(n_freq/2); idx++) // TODO: maybe rework order logic
    {
        // std::cout << " at " << idx << ' ' << (domain.right() - domain.left()) * freq.at(idx) << ' ';
        harmonic_basis.push_back(basisfunc::Harmonic<T, G>( (domain.right() - domain.left()) * freq.at(idx)));
    }

    for (int idx = 0; idx < int(n_freq/2); idx++) // TODO: maybe rework order logic
    {
        // std::cout << " at " << freq_size - 1 - idx << ' ' << (domain.right() - domain.left()) * freq.at(freq_size - 1 - idx) << ' ';
        harmonic_basis.push_back(basisfunc::Harmonic<T, G>((domain.right() - domain.left()) * freq.at(freq_size - 1 - idx)));
    }  
    // std::cout << '\n';   

    std::cout << "harmonic_basis of size: " << harmonic_basis.size() << " vs n_freq " << n_freq << '\n';
    // SETTING FOURIER SERIES OF THE REQUIRED LENGTHS AND COMPOSITION
    for (int var_idx = 0; var_idx < variables.size(); var_idx++)
    {
        series.emplace(variables.at(var_idx), fourier::CorrectedFourierSeries<T, G>(variables.at(var_idx), orders.at(var_idx),
                                                                                    domain, harmonic_basis, include_heaviside));
    }

    int cur_init_pos(0);
    int heaviside_params_count(0);
    if (include_heaviside)
        heaviside_params_count = domain.grid.size() - 2;
    int total_params((n_freq + heaviside_params_count) * variables.size() +
                      std::reduce(orders.begin(), orders.end()) + orders.size());

    std::vector<int> param_count_comb(variables.size(), 0);

    for (int var_idx = 0; var_idx < variables.size(); var_idx++)
    {   
        int param_count = n_freq +    // Fourier components
                          orders.at(var_idx) + 1 +    // Polynomial components of the series
                          heaviside_params_count; // Heaviside terms, used to model discontinuities in right part/coeffs

        equation::ParamInitializer<T, G> param_init(param_count, variables.at(var_idx), domain, bconds, n_freq);
        parameters.append(param_init.getParams());

        param_count_comb.at(var_idx) = param_init.getParams().size();
    }

    for (int var_idx = 0; var_idx < variables.size(); var_idx++)
    {   
        PARAMREF(T) ref(parameters.begin() + cur_init_pos, parameters.begin() + cur_init_pos + param_count_comb.at(var_idx));
        
        series.at(variables.at(var_idx)).setCoeffRef(ref);
        cur_init_pos += param_count_comb.at(var_idx);
    }

    G proportion = 1E-5;
    G heaviside_eps = proportion * ((domain.right() - domain.left()) /
                      static_cast<G> (domain.grid.size() - 1));
            
    for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        equations.at(eq_idx).setSeries(&series, n_freq, domain, include_heaviside, heaviside_eps);

    setDisrepancies(total_params, bconds, equations, harmonic_basis, include_heaviside, heaviside_eps);
}

template <typename T, typename G>
std::map<int, fourier::CorrectedFourierSeries<T, G>> Integrate<T, G>::solve(int epochs, bool levenberg_marquardt_on)
{
    // In the further reworks after tests: merge logic with constructor's one and split into multiple methods.
    newton_raphson_solve(T(1E-11), epochs,  levenberg_marquardt_on); // Run multiple solutions with different initializer params, 
                                    // if the max number of factors in terms not "1"
    return series;
}

template <typename T, typename G>
void Integrate<T, G>::setDisrepancies(int total_params, 
                                      std::vector<operators::BoundaryCond<G, T>> bconds, 
                                      std::vector<equation::Equation<T, G>> &equations, 
                                      std::vector<basisfunc::Harmonic<T, G>> basis,
                                      bool include_heaviside, G heaviside_eps)
{
    std::vector<equation::UnreducedPart<T, G>*> unred_parts;
    unred_parts.reserve(equations.size());
    
    for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        unred_parts.push_back(&(equations.at(eq_idx).unreduced_part));

    // TODO: fix for multivariate equation
    int eq_conds_count = equations.size() * basis.size();
    int cons_conds_count = equations.size() * (1+int(include_heaviside) * (domain.grid.size()-2));
    int boundary_conds_count = bconds.size();

    // std::cout << "eq_conds_count: " << eq_conds_count << " cons_conds_count: " << cons_conds_count;
    // std::cout << " boundary_conds_count: " << eq_conds_count << '\n';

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

    unsigned int discr_idx(0);
    for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
    {
        for (int harmonic_idx = 0; harmonic_idx < basis.size(); harmonic_idx++)
        {
            operator_cond.at(basis.size() * eq_idx + harmonic_idx) =
                discrepancies::OperatorDiscrepancy<T, G>(basis.at(harmonic_idx),
                                                         harmonic_idx, series,
                                                         equations.at(eq_idx), domain);

            operator_cond.at(basis.size() * eq_idx + harmonic_idx).createLambdas();
            discrepancies_func.at(discr_idx) = operator_cond.at(basis.size() * eq_idx + harmonic_idx).getEvalLambda();
            discrepancies_jac.at(discr_idx) = operator_cond.at(basis.size() * eq_idx + harmonic_idx).getGradLambda();
            discr_idx++;
        }

        consistency_cond.at((1 + int(include_heaviside) * (domain.grid.size()-2)) * eq_idx) = 
            discrepancies::ConsistencyDiscrepancy<T, G>(series, equations.at(eq_idx), 
                                                        std::make_pair(domain.left(),
                                                                       domain.right()));
        consistency_cond.at((1+int(include_heaviside) * (domain.grid.size()-2)) * eq_idx).createLambdas();

        discrepancies_func.at(discr_idx) = consistency_cond.at((1+int(include_heaviside) *
                                                                (domain.grid.size()-2)) * eq_idx).getEvalLambda();
        discrepancies_jac.at(discr_idx) = consistency_cond.at((1+int(include_heaviside) * 
                                                               (domain.grid.size()-2)) * eq_idx).getGradLambda();

        discr_idx++;

        if (include_heaviside)
        {
            for (int discont_idx = 1; discont_idx < domain.grid.size() - 1; discont_idx++)
            {
                G proportion = 1E-5;
                G EPS = proportion * ((domain.right() - domain.left()) /
                        static_cast<G> (domain.grid.size() - 1));

                consistency_cond.at((1+int(include_heaviside) * (domain.grid.size()-2)) * eq_idx + discont_idx) = 
                    discrepancies::ConsistencyDiscrepancy<T, G>(series, equations.at(eq_idx), 
                                                                std::make_pair(domain.grid.at(discont_idx) - EPS,
                                                                               domain.grid.at(discont_idx) + EPS));
                consistency_cond.at((1+int(include_heaviside) * (domain.grid.size()-2)) * eq_idx + discont_idx).createLambdas();
                discrepancies_func.at(discr_idx) = 
                    consistency_cond.at((1+int(include_heaviside) * (domain.grid.size()-2)) * eq_idx + discont_idx).getEvalLambda();
                discrepancies_jac.at(discr_idx) = 
                    consistency_cond.at((1+int(include_heaviside) * (domain.grid.size()-2)) * eq_idx + discont_idx).getGradLambda();
                discr_idx++;
            }
        }
    }

    for (int cond_idx = 0; cond_idx < bconds.size(); cond_idx++)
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
std::map<int, fourier::CorrectedFourierSeries<T, G>>& Integrate<T, G>::getSeries()
{
    return this->series;
}

template <typename T, typename G>
void Integrate<T, G>::newton_raphson_solve(T eps, int epochs_max, bool levenberg_marquardt_on) //  = 1E5 int include_fourier, int include_poly, int include_discont
{
    std::cout << "Initiating discrepancy & consistency equation solution with Newton-Raphson method on ";
    std::cout << epochs_max << " epochs and LM flag " << levenberg_marquardt_on << " .\n";
    parameters = optimize::newton_opt(solvable, parameters, eps, epochs_max, levenberg_marquardt_on);
}

template <typename T, typename G>
std::map<int, array::Array<T>> Integrate<T, G>::get_solutions(const array::Array<G>& grid)
{
    std::map<int, array::Array<T>> res;
    for (auto const var : this->variables)
    {
        std::cout << "In final get_solutions reference is " << &this->series << '\n';
        std::cout << "values of series parameters inside eval function():\n";
        for (auto& [var, var_series] : this->series)
        {
            std::cout << "for variable " << var;
            for (int elem_idx = 0; elem_idx < var_series.A_n.size(); elem_idx++)
                std::cout << var_series.A_n.at(elem_idx).get() << ' '; std::cout << '\n';
            // std::cout << fft_comp_full.at(idx) << ' '; std::cout << '\n';
        }             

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