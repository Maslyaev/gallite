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
#include <fstream>
#include <string>
#include <filesystem>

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
IntegratorLogger<T, G>::IntegratorLogger(std::string filename)
: filename(filename)
{
    if (std::filesystem::exists(filename))
    {
        std::string error_info = "Already exists log file, named " + filename;
        throw std::runtime_error(error_info);
    }

    logfile = std::ofstream(filename);
}

template <typename T, typename G>
IntegratorLogger<T, G>::~IntegratorLogger()
{
    logfile.close();
}

template <typename T, typename G>
bool IntegratorLogger<T, G>::writeLogStr(std::string to_write)
{
    if (!logfile.is_open())
    {
        return false;
    }
}

template <typename T, typename G>
void IntegratorLogger<T, G>::logEpoch(const int epoch_idx, const T error, const array::Array<T>& cur_discr)
{

}

template <typename T, typename G>
void IntegratorLogger<T, G>::logEpochWithApriori(const int epoch_idx, const T error, 
                                                 const array::Array<T>& cur_discr,
                                                 const array::Array<T>& diff_to_apriori)
{
    std::cout << "Logger has not been introduced yet.";
}


template <typename T, typename G>
Integrate<T, G>::Integrate(std::vector<equation::Equation<T, G>>& equations, prod::Domain1D<G>& domain, 
                           std::vector<operators::BoundaryCond<G, T>>& bconds, 
                           luint n_freq, bool include_heaviside,
                           bool use_apriori, array::Array<T> apriori)
: include_heaviside(include_heaviside), domain(domain)
{
    std::cout << "In Integrate obj constructor;\n";
    auto [variables, orders] = equation::aggregateSystemVarInfo<T, G>(equations);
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

    total_params_split = std::vector<luint>(orders.size(), 0);

    luint heaviside_params_count(0);
    if (include_heaviside)
        heaviside_params_count = domain.grid.size() - 2;

    for (luint i = 0; i < orders.size(); i++)
        total_params_split.at(i) = n_freq + heaviside_params_count + orders.at(i) + 1;
    
    G proportion = 1E-5;
    heaviside_eps = proportion * ((domain.right() - domain.left()) / static_cast<G> (domain.grid.size() - 1));
            
    luint total_params = std::accumulate(total_params_split.begin(), total_params_split.end(), luint(0));

    setParams(equations, bconds, use_apriori, apriori);               // include_heaviside, heaviside_eps, 
    setDisrepancies(total_params, bconds, equations, harmonic_basis); // include_heaviside, heaviside_eps
}



template <typename T, typename G>
std::map<uint, fourier::CorrectedFourierSeries<T, G>> Integrate<T, G>::solve(luint epochs, bool levenberg_marquardt_on,
                                                                             bool armijo_on)
{
    // In the further reworks after tests: merge logic with constructor's one and split into multiple methods.
    newtonRaphsonSolve(T(1E-11), epochs, levenberg_marquardt_on, armijo_on);
    return series;
}

template <typename T, typename G>
void Integrate<T, G>::setDisrepancies(luint total_params,
                                      std::vector<operators::BoundaryCond<G, T>>& bconds,
                                      std::vector<equation::Equation<T, G>>& equations,
                                      std::vector<basisfunc::Harmonic<T, G>>& basis) // bool include_heaviside, G heaviside_eps
{
    UNUSED(total_params); // UNUSED(heaviside_eps);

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
    
    // Can be separated into a dedicated function
    luint total_param_num = 0;
    for (auto const& [key, fseries] : series)
        total_param_num += fseries.getParamCount();

    array::Array<T> initial_mult_profile = array::ones<T>(total_param_num);
    
    luint pidx = 0; T wmin = T(1E-3);
    for (auto const& [key, fseries] : series)
    {
        std::tuple<luint, luint, luint> param_nums = fseries.getSplitParamCount();
        
        T k = (wmin - T(1)) / (T(std::get<0>(param_nums))/T(2.) - T(1));
        std::cout << "in weights calc: " << k << " | ";
        for (luint i = 0; i < std::get<0>(param_nums); i++)
        {
            initial_mult_profile.at(pidx) = T(1) + k * T(std::fmod(float(i), float(std::get<0>(param_nums))/float(2.)));
            std::cout << i << ' ' << float(std::get<0>(param_nums))/float(2.) << ' ' << T(std::fmod(float(i), float(std::get<0>(param_nums))/float(2.))) << " | ";
            pidx += 1;
        }
        pidx = pidx + std::get<1>(param_nums) + std::get<2>(param_nums);
        std::cout << '\n';
    }

    array::Array<T> final_mult_profile = array::ones_like<T>(initial_mult_profile);

    std::cout << "-------------- MULTIPLIERS FOR PARAMETERS -------------- \n";
    initial_mult_profile.numpyOutput();
    std::cout << "final:\n";
    final_mult_profile.numpyOutput();

    std::function<array::Array<T>(int, int)> 
        param_multiplier = std::function<array::Array<T>(int, int)>([initial_mult_profile, final_mult_profile]
                                                                    (int epoch, int epochs_max)
                                                                    {array::Array<T> cur_init_mult_profile = initial_mult_profile;
                                                                     array::Array<T> cur_final_mult_profile = final_mult_profile;
                                                                     cur_init_mult_profile = (T(1) - T(epoch) / T(epochs_max - 1)) * cur_init_mult_profile;
                                                                     cur_final_mult_profile = (T(epoch) / T(epochs_max - 1)) * cur_final_mult_profile;
                                                                     return cur_init_mult_profile +
                                                                            cur_final_mult_profile;});

    solvable = discrepancies::NonlinearSolvable<T, G,
                                                discrepancies::EvalFunc<T, G>, 
                                                discrepancies::EvalJacob<T, G>>(discrepancies_func,
                                                                                discrepancies_jac,
                                                                                param_multiplier, // parse series
                                                                                unred_parts);
}

template <typename T, typename G>
void Integrate<T, G>::setParams(std::vector<equation::Equation<T, G>>& equations,
                                std::vector<operators::BoundaryCond<G, T>>& bconds,
                                bool use_apriori, array::Array<T> apriori)
{
    luint param_count, cur_init_pos(0);

    if (use_apriori)
    {
        parameters.append(apriori);
    }
    else
    {
        for (uint var_idx = 0; var_idx < variables.size(); var_idx++)
        {   
            param_count = total_params_split.at(var_idx);

            equation::ParamInitializer<T, G> param_init(param_count, variables.at(var_idx), domain, 
                                                        bconds, series.at(var_idx).nfreq());

            parameters.append(param_init.getParams());
        }
    }

    for (uint var_idx = 0; var_idx < variables.size(); var_idx++)
    {   
        PARAMREF(T) ref(parameters.begin() + cur_init_pos, parameters.begin() + cur_init_pos + total_params_split.at(var_idx));
        
        series.at(variables.at(var_idx)).setCoeffRef(ref);
        cur_init_pos += total_params_split.at(var_idx); // param_count_comb
    }

    for (uint eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        equations.at(eq_idx).setSeries(&series, series.at(eq_idx).nfreq(), domain, include_heaviside, heaviside_eps);
}

template <typename T, typename G>
void Integrate<T, G>::resetParams(std::vector<equation::Equation<T, G>>& equations, 
                                  const array::Array<T>& new_params)
{
    luint cur_init_pos(0);

    if (new_params.size() != parameters.size())
    {
        std::cout << new_params.size() << " vs " << parameters.size();
        throw std::runtime_error("Parameters, passed in resetParams, do not match size of the problem.");
    }

    parameters = new_params;
    for (uint var_idx = 0; var_idx < variables.size(); var_idx++)
    {   
        PARAMREF(T) ref(parameters.begin() + cur_init_pos, parameters.begin() + cur_init_pos + total_params_split.at(var_idx));
        
        series.at(variables.at(var_idx)).setCoeffRef(ref);
        cur_init_pos += total_params_split.at(var_idx);
    }

    for (uint eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        equations.at(eq_idx).setSeries(&series, series.at(eq_idx).nfreq(), domain, include_heaviside, heaviside_eps);
}

template <typename T, typename G>
void Integrate<T, G>::setAproriSolution(std::vector<equation::Equation<T, G>>& equations,
                                        const std::vector<T> passed_apriori, bool set_apriori_as_initials)
{
    // Even though the entire method is primarily for testing, the set_apriori_as_initials argument
    // may be set as true only for specific debugging purposes, e.g. testing of differentiation or
    // apriori parameters calculation.

    if (apriori_set)
    {
        apriori = array::Array<T>();
    }

    apriori_set = true;
    apriori_used_as_initials = set_apriori_as_initials;

    apriori.from_vector_c(passed_apriori);
    std::cout << "--------------------- Aprior solution trunk. FFT + polynomials: ---------------------\n";
    apriori.numpyOutput();

    if (apriori_used_as_initials)
    {
        resetParams(equations, apriori);
    }    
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
void Integrate<T, G>::newtonRaphsonSolve(T eps, luint epochs_max, bool levenberg_marquardt_on, bool armijo_on)
{
    std::cout << "Initiating discrepancy & consistency equation solution with Newton-Raphson method on ";
    std::cout << epochs_max << " epochs and LM flag " << levenberg_marquardt_on << " .\n";

    if (apriori_used_as_initials)
    {
        std::cout << "Warning: using parameters, calculated from the reference, as the N-R initial guess.\n";
    }
    
    parameters = optimize::newton_opt(solvable, parameters, eps, epochs_max, 
                                      levenberg_marquardt_on, armijo_on,
                                      apriori_set, apriori);
}

template <typename T, typename G>
std::map<uint, array::Array<T>> Integrate<T, G>::getSolutions(const array::Array<G>& grid) const
{
    std::map<uint, array::Array<T>> res;
    for (auto const var : this->variables)
    {
        array::Array<T> pred = this->series.at(var)(grid, 0);
        res.emplace(std::make_pair(var, pred));
    }
    return res;
}

template <typename T, typename G>
std::map<uint, std::pair<array::Array<T>, array::Array<T>>> Integrate<T, G>::getSplitSolutions(const array::Array<G>& grid) const
{
    std::map<uint, std::pair<array::Array<T>, array::Array<T>>> res;
    for (auto const var : this->variables)
    {
        array::Array<T> pred_f = this->series.at(var).callFourierPart(grid, 0);
        array::Array<T> pred_p = this->series.at(var).callPolyPart(grid, 0);
        res.emplace(std::make_pair(var, std::make_pair(pred_f, pred_p)));
    }
    return res;
}

template class Integrate<complexf, float>;

template class Integrate<complexd, double>;

template class Integrate<complexdd, long double>;

}   // namespace gallite