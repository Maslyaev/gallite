#pragma once

#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <complex>

#include <iostream>
#include <fstream>
#include <string>

#include "array/array.hpp"
#include "array/optimize.hpp"

#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"
#include "basisfunc/prod.hpp"

#include "core/discrepancies.hpp"
#include "core/equation.hpp"

typedef unsigned int uint;
typedef long int lint;
typedef long unsigned int luint;

namespace gallite::integrate{

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

template <typename T, typename G>
class IntegratorLogger
{
    private:

    const std::string filename;
    std::ofstream logfile;

    bool writeLogStr(std::string to_write);

    public:
    
    IntegratorLogger(std::string filename);

    ~IntegratorLogger();

    void logEpoch(const int epoch_idx, const T error, const array::Array<T>& cur_discr);

    void logEpochWithApriori(const int epoch_idx, const T error, 
                             const array::Array<T>& cur_discr,
                             const array::Array<T>& diff_to_apriori);
};

template <typename T, typename G>
class Integrate
{
    private:
    std::vector<uint> variables;
    std::map<uint, fourier::CorrectedFourierSeries<T, G>> series; // For a truely abstract basis, maybe other approach will be necessary

    bool include_heaviside;
    G heaviside_eps = 1E-8;

    bool apriori_set = false;
    bool apriori_used_as_initials = false;
    array::Array<T> apriori;

    std::vector<luint> total_params_split;
    PARAMARR(T) parameters = PARAMARR(T)(0);
    
    prod::Domain1D<G> domain; // make domain use a reference?

    std::vector<basisfunc::Harmonic<T, G>> harmonic_basis;

    std::vector<discrepancies::OperatorDiscrepancy<T, G>> operator_cond;
    std::vector<discrepancies::ConsistencyDiscrepancy<T, G>> consistency_cond;
    std::vector<discrepancies::InitialCondDiscrepancy<T, G>> initial_cond;

    discrepancies::NonlinearSolvable<T, G, discrepancies::EvalFunc<T, G>, discrepancies::EvalJacob<T, G>> solvable;

    public:

    Integrate(std::vector<equation::Equation<T, G>>& equations, prod::Domain1D<G>& domain,
              std::vector<operators::BoundaryCond<G, T>>& bconds, luint n_freq = 0, bool include_heaviside = true,
              bool use_apriori = false, array::Array<T> apriori = array::Array<T>());

    std::map<uint, fourier::CorrectedFourierSeries<T, G>> solve(luint epochs, bool levenberg_marquardt_on = true, 
                                                               bool armijo_on = false);

    void setDisrepancies(luint total_params, std::vector<operators::BoundaryCond<G, T>>& bconds,
                         std::vector<equation::Equation<T, G>>& equations,
                         std::vector<basisfunc::Harmonic<T, G>>& basis);
    
    void setParams(std::vector<equation::Equation<T, G>>& equations,
                   std::vector<operators::BoundaryCond<G, T>>& bconds,
                   bool use_apriori = false, array::Array<T> apriori = array::Array<T>());

    void resetParams(std::vector<equation::Equation<T, G>>& equations, const array::Array<T>& params);

    void setAproriSolution(std::vector<equation::Equation<T, G>>& equations,
                           std::vector<T> passed_apriori, bool set_apriori_as_initials = false);

    void setLogger();

    void newtonRaphsonSolve(T eps, luint epochs_max = 1E5, bool levenberg_marquardt_on = true, bool armijo_on = false);

    PARAMARR(T)& getParams();

    std::map<uint, fourier::CorrectedFourierSeries<T, G>>& getSeries();

    std::map<uint, array::Array<T>> getSolutions(const array::Array<G>& grid) const;

    std::map<uint, std::pair<array::Array<T>, array::Array<T>>> getSplitSolutions(const array::Array<G>& grid) const;
};

} // namespace gallite
