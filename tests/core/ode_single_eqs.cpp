#include <iostream>
#include <iomanip>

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

#include "gallite.hpp"

#include "../tester.hpp"

using namespace gallite;


template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC1Ord(G pos = static_cast<G> (0.), T val = static_cast<T> (1.))
{
    gallite::operators::BoundaryCond<G, T> bcond1('x', pos, val, gallite::operators::CondType::Dirichlet);

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1};
    return bconds;
}


template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC2Ord(G pos = static_cast<G> (0.))
{
    gallite::operators::BoundaryCond<G, T> bcond1('x', pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Dirichlet);
    TEST_ASSERT(bcond1.type() == gallite::operators::CondType::Dirichlet);

    gallite::operators::BoundaryCond<G, T> bcond2('x', pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Neumann);
    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1, bcond2};
    return bconds;
}

template <typename T, typename G>
equation::Equation<T, G> getMockNonHomo() // std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;

    std::vector<std::vector<std::vector<char>>> term_vars {{{'x'}, {'x'}}, {{'x'}}, {{'x'}}};
    std::vector<std::vector<std::vector<int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<std::vector<int>>> pow {{1, 1}, {1}, {0}};

    std::vector<std::pair<T, std::function<T(G)>>>
        coeffs{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
               std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})),
               std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);}))};

    std::vector<equation::Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<equation::Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(equation::Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              identityMap<T, G>(term_vars[term_idx][factor_idx],
                                                                                term_deriv_axes[term_idx][factor_idx])));
        }

        terms.push_back(equation::Term<T, G>(cur_term_factors,
                                             coeffs.at(term_idx)));
    }

    return equation::Equation<T, G>(terms);
}

template <typename T, typename G>
equation::Equation<T, G> getMockEq1Ord()
{
    using gallite::onfunc::identityMap;
    
    std::vector<std::vector<std::vector<char>>> term_vars {{{'x'}}, {{'x'}}};
    std::vector<std::vector<std::vector<int>>> term_deriv_axes {{{1}}, {{0}}};
    std::vector<std::vector<std::vector<int>>> pow {{{1}}, {{0}}};

    std::vector<std::pair<T, std::function<T(G)>>>
        coeffs{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
               std::make_pair(T(-1.), std::function<T(G)>([](G arg){return T(arg * std::sin(arg));}))};

    std::vector<equation::Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<equation::Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(equation::Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              identityMap<T, G>(term_vars[term_idx][factor_idx],
                                                                                term_deriv_axes[term_idx][factor_idx])));
        }

        terms.push_back(equation::Term<T, G>(cur_term_factors,
                                             coeffs.at(term_idx)));
    }

    return equation::Equation<T, G>(terms);
}

template <typename T, typename G>
equation::Equation<T, G> getMockEq1()
{
    using gallite::onfunc::identityMap;
    
    std::vector<std::vector<std::vector<char>>> term_vars {{{'x'}, {'x'}}, {{'x'}}};
    std::vector<std::vector<std::vector<int>>> term_deriv_axes {{{0}, {1}}, {{2}}};
    std::vector<std::vector<std::vector<int>>> pow {{{1}, {1}}, {{1}}};

    std::vector<std::pair<T, std::function<T(G)>>>
        coeffs{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
               std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);}))};

    std::vector<equation::Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<equation::Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(equation::Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              identityMap<T, G>(term_vars[term_idx][factor_idx],
                                                                                term_deriv_axes[term_idx][factor_idx])));
        }

        terms.push_back(equation::Term<T, G>(cur_term_factors,
                                             coeffs.at(term_idx)));
    }

    return equation::Equation<T, G>(terms);
}

template <typename T, typename G>
equation::Equation<T, G> getMockEq2() // std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;

    std::vector<std::vector<std::vector<char>>> term_vars {{{'x'}, {'x'}}, {{'x'}}, {{'x'}}};
    std::vector<std::vector<std::vector<int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<std::vector<int>>> pow {{{1}, {1}}, {{1}}, {{1}}};

    std::vector<std::pair<T, std::function<T(G)>>>
        coeffs{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
               std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})),
               std::make_pair(T(2.), std::function<T(G)>([](G arg){return T(1.);}))}; // sin

    std::vector<equation::Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<equation::Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(equation::Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              identityMap<T, G>(term_vars[term_idx][factor_idx],
                                                                                term_deriv_axes[term_idx][factor_idx])));
        }

        terms.push_back(equation::Term<T, G>(cur_term_factors,
                                             coeffs.at(term_idx)));
    }

    return equation::Equation<T, G>(terms);
}

template <typename T, typename G>
equation::Equation<T, G> getMockEq3()
{
    using gallite::onfunc::identityMap;

    std::vector<std::vector<std::vector<char>>> term_vars {{{'x'}, {'x'}}, {{'x'}}, {{'x'}}};
    std::vector<std::vector<std::vector<int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<std::vector<int>>> pow {{{1}, {1}}, {{1}}, {{0}}};

    std::vector<std::pair<T, std::function<T(G)>>>
        coeffs{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
               std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})),
               std::make_pair(T(-1.), std::function<T(G)>([](G arg){return T(1.);}))};

    std::vector<equation::Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<equation::Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(equation::Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              identityMap<T, G>(term_vars[term_idx][factor_idx],
                                                                                term_deriv_axes[term_idx][factor_idx])));
        }

        terms.push_back(equation::Term<T, G>(cur_term_factors,
                                             coeffs.at(term_idx)));
    }

    return equation::Equation<T, G>(terms);
}

template <typename T, typename G>
equation::Equation<T, G> getMockEq4()
{
    using gallite::onfunc::identityMap;

    std::vector<std::vector<std::vector<char>>> term_vars {{{'x'}, {'x'}}, {{'x'}}, {{'x'}}};
    std::vector<std::vector<std::vector<int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<std::vector<int>>> pow {{{1}, {1}}, {{1}}, {{0}}};

    std::vector<std::pair<T, std::function<T(G)>>>
        coeffs{std::make_pair(T(- 0.01), std::function<T(G)>([](G arg){return T(1.);})), 
               std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})),
               std::make_pair(T(8.), std::function<T(G)>([](G arg){return T(std::sin(4*arg));}))}; // sin

    std::vector<equation::Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<equation::Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(equation::Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              identityMap<T, G>(term_vars[term_idx][factor_idx],
                                                                                term_deriv_axes[term_idx][factor_idx])));
        }

        terms.push_back(equation::Term<T, G>(cur_term_factors,
                                             coeffs.at(term_idx)));
    }

    return equation::Equation<T, G>(terms);
}

template <typename T, typename G>
void runIntegrateNonHomoODETestSimple() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 128;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0,
                                                                2*gallite::basisfunc::getPI<G>(),
                                                                freq_count);
    gallite::prod::Domain1D<G> domain(grid, 2);

    int n_freq = 32;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());

    std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC2Ord<T, G>(static_cast<G>(0.));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | "; std::cout << '\n';
    equation::Equation<T, G> eq = getMockEq3<T, G>();
    std::vector<equation::Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<char> vars{'x'}; std::vector<int> orders{2};
    Integrate<T, G> integrator(system, domain, vars, orders, bconds, n_freq, false);

    integrator.solve(15);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(3.877);
    T eps(0.01);

    std::cout << "value at left: " << domain.left() << ' ' << series.at('x')(domain.left()) << '\n';
    std::cout << (series.at('x')(domain.grid.at(1)) - series.at('x')(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at('x')(domain.right()) << '\n';
    std::cout << "Inside the domain: \n";
    
    for (auto const& point : domain.grid)
        std::cout << series.at('x')(point).real() << " | ";
    std::cout << '\n';
    // TEST_ASSERT(std::abs(series.at('u')(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at('u')(domain.right()) - rightval) < std::abs(eps));
    // std::cout << "value at right: " << domain.grid.at(5) << ' ' << series.at('u')(domain.right()) << '\n';            
    // Validate discr & grad discr calculation functions.
}

template <typename T, typename G>
void runIntegrateSimpleODETest() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 128;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 2*gallite::basisfunc::getPI<G>(), freq_count);
    gallite::prod::Domain1D<G> domain(grid, 3);

    int n_freq = 32;
    // G step = grid.at(1) - grid.at(0);
    // std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());

    std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC1Ord<T, G>(static_cast<G>(0.));

    std::cout << std::fixed;
    std::cout << std::setprecision(8);

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | "; std::cout << '\n';
    equation::Equation<T, G> eq = getMockEq1Ord<T, G>();
    std::vector<equation::Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<char> vars{'x'}; std::vector<int> orders{1};
    Integrate<T, G> integrator(system, domain, vars, orders, bconds, n_freq, false);

    integrator.solve(30);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(-0.010);
    T eps(0.005);

    std::cout << "value at left: " << domain.left() << ' ' << series.at('x')(domain.left()) << '\n';
    std::cout << (series.at('x')(domain.grid.at(1)) - series.at('x')(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at('x')(domain.right()) << '\n';
    std::cout << "Inside the domain: np.array([";
    
    for (auto const& point : domain.grid)
        std::cout << series.at('x')(point).real() << ", ";
    std::cout << '\n';
    std::cout << "])\n"; 

    // std::cout << "A_n: np.array([";
    // for (auto const& coeff_fourier : series.at('x').A_n)
    //     std::cout << "complex" << coeff_fourier.get() << ", ";
    // std::cout << "])\n";    
    // TEST_ASSERT(std::abs(series.at('x')(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at('x')(domain.right()) - rightval) < std::abs(eps));     
    // Validate discr & grad discr calculation functions.
}


template <typename T, typename G>
void runIntegrateNonHomODETest() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 128;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 2*gallite::basisfunc::getPI<G>(), freq_count);
    gallite::prod::Domain1D<G> domain(grid, 3);

    int n_freq = 16;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << domain.left() << " and " << domain.right() << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());


    std::cout << "Grid with step " << step << " between " << domain.left() << " and " << domain.right() << '\n';  
    std::map<char, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC2Ord<T, G>(static_cast<G>(0.));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | "; std::cout << '\n';
    equation::Equation<T, G> eq = getMockEq4<T, G>();
    std::vector<equation::Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<char> vars{'x'}; std::vector<int> orders{2};
    Integrate<T, G> integrator(system, domain, vars, orders, bconds, n_freq, false);

    integrator.solve(50);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(3.877);
    T eps(0.01);

    std::cout << "value at left: " << domain.left() << ' ' << series.at('x')(domain.left()) << '\n';
    std::cout << (series.at('x')(domain.grid.at(1)) - series.at('x')(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at('x')(domain.right()) << '\n';
    std::cout << "Inside the domain: np.array([";
    
    for (auto const& point : domain.grid)
        std::cout << point << ": " << series.at('x')(point).real() << ", ";
    std::cout << "])\n";
    
    // TEST_ASSERT(std::abs(series.at('x')(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at('x')(domain.right()) - rightval) < std::abs(eps));
    // std::cout << "value at right: " << domain.grid.at(5) << ' ' << series.at('x')(domain.right()) << '\n';            
    // Validate discr & grad discr calculation functions.
}

int main()
{
    runIntegrateSimpleODETest<complexd, double>();

    // runIntegrateNonHomoODETestSimple<complexd, double>();
    // runIntegrateNonHomODETest<complexd, double>();

    return 0;
}