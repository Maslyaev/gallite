#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>
#include <map>

#include "array/array.hpp"
#include "basisfunc/basis.hpp"
#include "core/equation.hpp"

#include "../tester.hpp"

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

using namespace gallite::array;
using namespace gallite::fourier;
using namespace gallite::equation;

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

#ifndef PARAMARR
#define PARAMARR(T) Array<T>
#endif

template <typename T>
gallite::prod::Domain1D<T> getDummyDomain()
{
    Array<T> internal_nodes = linspace<T>(-gallite::basisfunc::getPI<T>(), 
                                          gallite::basisfunc::getPI<T>(), 128);
    internal_nodes = internal_nodes.get_slice({1, -1, 1});

    return gallite::prod::Domain1D<T>(-gallite::basisfunc::getPI<T>(), gallite::basisfunc::getPI<T>(),
                                      internal_nodes, 4);
}

template <typename T, typename G>
std::tuple<Array<G>, Array<T>> getDummySeries(gallite::prod::Domain1D<T> domain, 
                                              int series_nonzero_elem_idx = 0,
                                              T series_nonzero_elem_val = T(1.))
{
    Array<G> freqs = gallite::fourier::fftfreq(domain.size(true), domain.grid.at(1) - domain.grid.at(0));
    Array<T> fft_comps = zeros_like(freqs);
    fft_comps.at(series_nonzero_elem_idx) = series_nonzero_elem_val;

    return std::make_tuple(freqs, fft_comps);
}

template <typename T, typename G>
void runCalculationsTest()
{
    // Construct dummy factor
    
    using gallite::onfunc::AbstractFuncOnFunc;    
    std::vector<unsigned int> vars = {0};
    std::vector<unsigned int> deriv_orders = {1};

    std::function<T(std::vector<T>)> sine_func = std::function<T(std::vector<T>)>([](std::vector<T> arg)
                                                                                  {return std::sin(arg[0]);});

    std::vector<std::function<T(std::vector<T>)>> sine_deriv_func = {std::function<T(std::vector<T>)>([](std::vector<T> arg)
                                                                                                      {return std::cos(arg[0]);})};

    AbstractFuncOnFunc<T> *func_on_factor = new gallite::onfunc::BasicFuncOnFunc<T>(vars, deriv_orders, 
                                                                                    sine_func, sine_deriv_func);

    Factor<T, G> test_factor(vars, deriv_orders, 1, func_on_factor);

    // Construct dummy series to be used as the ``solution'' inside factor evaluation
    
    unsigned int series_nonzero_elem_idx = 1;
    T series_nonzero_elem_val(1.);

    gallite::prod::Domain1D<T> domain;
    Array<G> freqs;
    Array<T> fft_comps;
    domain = getDummyDomain<G>();
    std::tie(freqs, fft_comps) = getDummySeries<T, G>(domain, series_nonzero_elem_idx, series_nonzero_elem_val);

    // Construct series and pass it to the factor in order to evaluate the factor's values

    CorrectedFourierSeries<T, G> series('u', 1, domain, freqs.vals, false);
    PARAMARR(T) params = fft_comps/T(domain.size(true));
    std::cout << "Series parameters: ";
    for (long unsigned int idx = 0; idx < params.size(); idx++)
        std::cout << freqs.at(idx) << ' ' << fft_comps.at(idx) << " | ";
    std::cout << '\n';
    params.append(zeros<T>(2));

    PARAMREF(T) ref(params.begin(), params.end());
    series.setCoeffRef(ref); 

    std::map<unsigned int, CorrectedFourierSeries<T, G>> var_associated_series{{0, series}};

    Array<T> solution_vals = zeros_like<T>(domain.grid);
    std::cout << "Solution values are: \n";
    for (long unsigned int idx = 0; idx < domain.size(); idx++)
    {
        solution_vals.at(idx) = test_factor(domain.grid.at(idx), &var_associated_series);
        T expected_val = params.at(series_nonzero_elem_idx) * T(0., 1.) * freqs.at(series_nonzero_elem_idx) *
                         std::exp(T(0., 1.) * freqs.at(series_nonzero_elem_idx) * domain.grid.at(idx));
        std::cout << idx << ' ' << domain.grid.at(idx) << " : " << solution_vals.at(idx) << " vs " << expected_val << "\n";
    }

    // TODO: OPTIONALLY CHECK POLY COMPONENTS

    // delete func_on_factor;
}

template <typename T, typename G>
void runEquationTest()
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;

    using gallite::equation::UnreducedPart;
    using gallite::equation::Term;

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{1}}, {{0}}};
    std::vector<std::vector<unsigned int>> pows {{1}, {0}};

    std::vector<T> coeffs_const{T(1.),
                                T(0.5)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    std::vector<Term<T, G>> terms;
    terms.reserve(term_vars.size());

    for (long unsigned int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
        std::cout << "term_vars[term_idx].size() is " << term_vars[term_idx].size() << '\n';
        cur_term_factors.reserve(term_vars[term_idx].size());

        for (long unsigned int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars[term_idx][factor_idx],
                                                          term_deriv_axes[term_idx][factor_idx]);
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pows[term_idx][factor_idx], 
                                                              idmap));
        }
        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    std::cout << "terms constructed \n"; // << term_vars[term_idx].size() << '\n';

    gallite::prod::Domain1D<T> domain;
    domain = getDummyDomain<G>();

    Array<G> freqs;
    Array<T> fft_comps;
    std::tie(freqs, fft_comps) = getDummySeries<T, G>(domain, 2, T(3.));

    domain.setFreqs(freqs);
    std::cout << "domain constructed with freqs of size:" << domain.freqs.size()<< " \n";

    CorrectedFourierSeries<T, G> series('u', 1, domain, freqs.vals, false);

    PARAMARR(T) params = fft_comps/T(domain.size(true)); params.append(zeros<T>(2));
    PARAMREF(T) ref(params.begin(), params.end());

    series.setCoeffRef(ref); 
    std::map<unsigned int, CorrectedFourierSeries<T, G>> var_associated_series{{0, series}};
    std::cout << "series constructed \n";

    std::cout << "1-st term value is " << terms.at(0)(0., &var_associated_series) << ' ';
    std::cout << terms.at(0)(0., &var_associated_series, 1, 2, 0) << '\n';

    std::cout << "2-nd term value is " << terms.at(1)(0., &var_associated_series) << ' ';
    std::cout << terms.at(1)(0., &var_associated_series, 1, 2, 0) << '\n';

    UnreducedPart<T, G> eq_unred_part(terms, &var_associated_series, domain);
    eq_unred_part.setEvalFunc();
    eq_unred_part.update();
    std::cout << "UnreducedPart constructed \n";

    std::cout << "Series parameters values: ";
    for (auto const param_val : (*(eq_unred_part.series))[0].A_n)
        std::cout << param_val.get() << ' ';
    std::cout << '\n';

    G deriv_loc = G(1.);
    for (long unsigned int idx = 0; idx < 40; idx++)
    {
        T deriv_val = eq_unred_part.computeDeriv(deriv_loc, idx);
        // T val_ref = std::exp()
        std::cout << "UnreducedPart: " << deriv_loc  << " with value: " << deriv_val << '\n';
    }
}

int main()
{
    runCalculationsTest<complexdd, complexdd>();
    // runBasisTest<complexdd, complexdd>();
    runEquationTest<complexdd, complexdd>();

    return 0;
}