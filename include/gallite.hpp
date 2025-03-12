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

namespace gallite{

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
    std::vector<char> variables;
    std::map<char, fourier::CorrectedFourierSeries<T, G>> series;

    PARAMARR(T) parameters = PARAMARR(T)(0);
    
    prod::Domain1D<G> domain;
    std::vector<equation::Equation<T, G>> equations;
    std::map<char, int> orders;

    std::vector<basisfunc::Harmonic<T, G>> harmonic_basis;

    std::vector<discrepancies::OperatorDiscrepancy<T, G>> operator_cond;
    std::vector<discrepancies::ConsistencyDiscrepancy<T, G>> consistency_cond;
    std::vector<discrepancies::InitialCondDiscrepancy<T, G>> initial_cond;

    array::Array<T> disr_vals;
    std::vector<discrepancies::EvalFunc<T>> discrepancies;

    array::Array<T> jacobian_vals;
    std::vector<std::vector<discrepancies::EvalJacob<T>>> discrepancies_jac;

    public:

    Integrate(std::vector<equation::Equation<T, G>> equations, prod::Domain1D<G> domain,
              std::vector<char> variables, std::vector<int> orders,
              std::vector<operators::BoundaryCond<G, T>> bconds, int n_freq = 0, bool include_heaviside = true);

    std::map<char, fourier::CorrectedFourierSeries<T, G>> solve(int epochs);

    void setDisrepancies(std::vector<operators::BoundaryCond<G, T>> bconds,
                         std::vector<equation::Equation<T, G>> equations,
                         std::vector<basisfunc::Harmonic<T, G>> basis,
                         bool include_heaviside = true);

    void newton_raphson_solve(double eps, int epochs_max = 1E5);

    PARAMARR(T)& getParams();

    std::map<char, fourier::CorrectedFourierSeries<T, G>>& getSeries();
};

} // namespace gallite
