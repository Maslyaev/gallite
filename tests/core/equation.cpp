#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>

#include "array/array.hpp"
#include "basisfunc/prod.hpp"
#include "basisfunc/fourier.hpp"
#include "core/equation.hpp"
#include "core/operator.hpp"

#include "../tester.hpp"

using namespace gallite::equation;

template <typename T, typename G>
Equation<T, G> getMockEq(gallite::prod::Domain1D<G> domain) // std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    std::function<T(T)> identity_func([](T arg){return arg;});
    
    std::vector<std::vector<char>> term_vars {{'x', 'x'}, {'x'}};
    std::vector<std::vector<int>> term_deriv_axes {{0, 1}, {2}};
    std::vector<std::vector<int>> pow {{1, 1}, {1}};
    std::vector<std::vector<std::function<T(T)>>> funcs_on_factors{{identity_func, identity_func}, {identity_func}};

    std::vector<Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
        terms.push_back(Term<T, G>(term_vars.at(term_idx), term_deriv_axes.at(term_idx), 
                                   pow.at(term_idx), funcs_on_factors.at(term_idx)));

    return Equation<T, G>(terms, domain);
}

template<typename T, typename G>
void runTermTest()
{
    std::function<T(T)> identity_func([](T arg){return arg;});

    std::vector<char> term_vars {'x', 'x'};
    std::vector<int> term_deriv_keys {0, 1};
    std::vector<int> term_pows {2, 1};
    std::vector<std::function<T(T)>> term_func_on_factors {identity_func, identity_func};

    Term<T, G> term(term_vars, term_deriv_keys, term_pows, term_func_on_factors);

    std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
    TEST_ASSERT(std::get<0>(term_info).size() == std::get<1>(term_info).size());
}

template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC()
{
    gallite::operators::BoundaryCond<G, T> bcond1('x', static_cast<G> (0.), static_cast<T> (1.), 
                                                  gallite::operators::CondType::Dirichlet);
    TEST_ASSERT(bcond1.type() == gallite::operators::CondType::Dirichlet);

    gallite::operators::BoundaryCond<G, T> bcond2('x', static_cast<G> (0.), static_cast<T> (1.), 
                                                  gallite::operators::CondType::Neumann);
    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1, bcond2};
    return bconds;
}

template<typename T, typename G>
void runParamInitTest()
{
    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC<T, G>();
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 10, 256);
    gallite::prod::Domain1D<G> domain(grid, 3);

    ParamInitializer<T, G> parameters(domain.size() + 3 + domain.size() - 2, domain, bconds);
    gallite::array::Array<T> param_val = parameters.getParams();
}

template<typename T, typename G>
void runEquationTest()
{
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 10, 32);
    gallite::prod::Domain1D<G> domain(grid, 3);

    gallite::array::Array<G> freqs = gallite::fourier::fftfreq<G>(grid.size(), grid.at(1) - grid.at(0));
    std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> series;
    gallite::fourier::CorrectedFourierSeries<T, G> series_x('x', 2, domain, freqs.vals);

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC<T, G>();
    ParamInitializer<T, G> parameters(domain.size() + 3 + domain.size() - 2, domain, bconds);
    gallite::array::Array<T> param_val = parameters.getParams();

    PARAMREF(T) ref(param_val.begin(), param_val.end());
    series_x.setCoeffRef(ref);

    domain.setFreqs(freqs);
    series.emplace('x', series_x);
    Equation<T, G> eq = getMockEq<T, G>(domain);

    std::cout << ((*eq.solution_series).at('x')).getParamCount() << '\n';

    std::vector<std::vector<std::pair<char, int>>> parameters_keys = eq.getParametersKeys();
    for (auto const& pair : parameters_keys.at(0))
        std::cout << pair.first << ' ' << pair.second << " | " << '\n';
    
    // std::cout << "exp" << series_x.harmonic_terms.at(0).exponent << '\n';
    std::pair<T, std::vector<T>> precalc_vals_operator = eq.getODParamMultipliers(series_x.harmonic_terms.at(0), 0, 
                                                                                  series, parameters_keys, domain);
    std::cout << "Precalc_vals operator: const " << std::get<0>(precalc_vals_operator);
    std::cout << " and vector of "<< std::get<1>(precalc_vals_operator).size() << '\n';

    std::pair<T, std::vector<T>> precalc_vals_consistency = eq.getCParamMultipliers(series, parameters_keys, 
                                                                                    domain.grid.at(1) - static_cast<G>(1E-5),
                                                                                    domain.grid.at(1) + static_cast<G>(1E-5));
    std::cout << "Precalc_vals consistency: const " << std::get<0>(precalc_vals_consistency);
    std::cout << " and vector of "<< std::get<1>(precalc_vals_consistency).size() << '\n';

    TEST_ASSERT(true);
}

template <typename T, typename G>
void runIntegrateTest() // Testing Integrate class & its functionality, not the integration tests
{
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 10, 32);
    gallite::prod::Domain1D<G> domain(grid, 3);

    int n_freq = 30;
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(grid.size(), grid.at(1) - grid.at(0));
    // gallite::array::Array<G> freqs(0);
    // freqs.append(freqs_init.get_slice(std::tuple(0, n_freq/2, 1)));
    // freqs.append(freqs_init.get_slice(std::tuple(freqs_init.size() - n_freq/2, freqs_init.size(), -1)));

    std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> series;
    // gallite::fourier::CorrectedFourierSeries<T, G> series_x('x', 2, domain, freqs.vals);

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC<T, G>();
    // ParamInitializer<T, G> parameters(n_freq + 3 + domain.size() - 2, domain, bconds, n_freq);
    // gallite::array::Array<T> param_val = parameters.getParams();

    // PARAMREF(T) ref(param_val.begin(), param_val.end());
    // std::cout << "Freqs: " << freqs.size() << " domain: " << grid.size() << " params " << param_val.size() << '\n';
    // std::cout << "param ref: " << ref.size() << '\n';
    // series_x.setCoeffRef(ref);

    domain.setFreqs(freqs_init);
    // series.emplace('x', series_x);
    Equation<T, G> eq = getMockEq<T, G>(domain);
    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<char> vars{'x'}; std::vector<int> orders{2};
    Integrate<T, G> integrator(system, domain, vars, orders, bconds, n_freq);
    gallite::array::Array<T> params = integrator.getParams();
    std::cout << "integrator params before: " << params.at(0) << ' ' << params.at(1) << '\n';

    std::vector<std::function<T(gallite::array::Array<T>)>> eval_funcs = integrator.discrepancies;
    std::cout << "trying to call discr function:\n";
    std::cout << eval_funcs.at(0)(params) << '\n';

    std::vector<std::vector<std::function<T(gallite::array::Array<T>)>>> jac_eval_funcs = integrator.discrepancies_jac;
    std::cout << "trying to call discr  function:\n";
    std::cout << jac_eval_funcs.at(0).at(0)(params) << '\n';


    integrator.solve(50); // 1E-4,  
    series = integrator.getSeries();

    // params = integrator.getParams();
    // std::cout << "integrator params after: " << params.at(0) << ' ' << params.at(1) << '\n';


    std::cout << "value at left: " << domain.left() << ' ' << series.at('x')(domain.left()) << '\n';
    std::cout << (series.at('x')(domain.grid.at(1)) - series.at('x')(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at('x')(domain.right()) << '\n';
    std::cout << "Inside the domain: \n";
    
    for (auto const& point : domain.grid)
        std::cout << point << ' ' << series.at('x')(point) << " | ";
    std::cout << '\n';
    // std::cout << "value at right: " << domain.grid.at(5) << ' ' << series.at('x')(domain.right()) << '\n';            
    // Validate discr & grad discr calculation functions.
}

int main()
{
    // runTermTest<complexf, float>();
    // runParamInitTest<complexf, float>();
    // runEquationTest<complexf, float>();
    runIntegrateTest<complexd, double>();

    return 0;
}