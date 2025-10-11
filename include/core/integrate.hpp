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
#define DEFFUNC(T) std::function<T(T)>
#endif

#ifndef index2d
#define index2d std::tuple<int, int>
#endif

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
    std::vector<int> variables;
    std::map<int, fourier::CorrectedFourierSeries<T, G>> series;

    PARAMARR(T) parameters = PARAMARR(T)(0);
    
    prod::Domain1D<G> domain;
    // std::vector<equation::Equation<T, G>> equations;
    // std::map<int, int> orders;

    std::vector<basisfunc::Harmonic<T, G>> harmonic_basis;

    std::vector<discrepancies::OperatorDiscrepancy<T, G>> operator_cond;
    std::vector<discrepancies::ConsistencyDiscrepancy<T, G>> consistency_cond;
    std::vector<discrepancies::InitialCondDiscrepancy<T, G>> initial_cond;

    discrepancies::NonlinearSolvable<T, G, discrepancies::EvalFunc<T, G>, discrepancies::EvalJacob<T, G>> solvable;

    public:

    Integrate(std::vector<equation::Equation<T, G>> &equations, prod::Domain1D<G> domain,
            //   std::vector<int> variables, std::vector<int> orders,
              std::vector<operators::BoundaryCond<G, T>> bconds, int n_freq = 0, bool include_heaviside = true);

    std::map<int, fourier::CorrectedFourierSeries<T, G>> solve(int epochs, bool levenberg_marquardt_on = true, 
                                                               bool armijo_on = false);

    void setDisrepancies(int total_params, std::vector<operators::BoundaryCond<G, T>> bconds,
                         std::vector<equation::Equation<T, G>> &equations,
                         std::vector<basisfunc::Harmonic<T, G>> basis,
                         bool include_heaviside = true, G heaviside_eps = 1E-8);

    void newton_raphson_solve(T eps, int epochs_max = 1E5, bool levenberg_marquardt_on = true, bool armijo_on = false);

    PARAMARR(T)& getParams();

    std::map<int, fourier::CorrectedFourierSeries<T, G>>& getSeries();

    std::map<int, array::Array<T>> get_solutions(const array::Array<G>& grid);
};

} // namespace gallite
