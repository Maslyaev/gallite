#pragma once

#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <complex>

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
class Integrate
{
    private:
    std::vector<uint> variables;
    std::map<uint, fourier::CorrectedFourierSeries<T, G>> series;

    PARAMARR(T) parameters = PARAMARR(T)(0);
    
    prod::Domain1D<G> domain;

    std::vector<basisfunc::Harmonic<T, G>> harmonic_basis;

    std::vector<discrepancies::OperatorDiscrepancy<T, G>> operator_cond;
    std::vector<discrepancies::ConsistencyDiscrepancy<T, G>> consistency_cond;
    std::vector<discrepancies::InitialCondDiscrepancy<T, G>> initial_cond;

    discrepancies::NonlinearSolvable<T, G, discrepancies::EvalFunc<T, G>, discrepancies::EvalJacob<T, G>> solvable;

    public:

    Integrate(std::vector<equation::Equation<T, G>> &equations, prod::Domain1D<G> domain,
              std::vector<operators::BoundaryCond<G, T>> bconds, luint n_freq = 0, bool include_heaviside = true);

    std::map<uint, fourier::CorrectedFourierSeries<T, G>> solve(luint epochs, bool levenberg_marquardt_on = true, 
                                                               bool armijo_on = false);

    void setDisrepancies(luint total_params, std::vector<operators::BoundaryCond<G, T>> bconds,
                         std::vector<equation::Equation<T, G>> &equations,
                         std::vector<basisfunc::Harmonic<T, G>> basis,
                         bool include_heaviside = true, G heaviside_eps = 1E-8);

    void newton_raphson_solve(T eps, luint epochs_max = 1E5, bool levenberg_marquardt_on = true, bool armijo_on = false);

    PARAMARR(T)& getParams();

    std::map<uint, fourier::CorrectedFourierSeries<T, G>>& getSeries();

    std::map<uint, array::Array<T>> get_solutions(const array::Array<G>& grid);
};

} // namespace gallite
