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

#include "core/integrate.hpp"

#include "../tester.hpp"

typedef std::complex<double> complexd;

using namespace gallite::integrate;
using namespace gallite::equation;

template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC1Ord(G pos = static_cast<G> (0.), T val = static_cast<T> (1.))
{
    gallite::operators::BoundaryCond<G, T> bcond1(0, pos, val, gallite::operators::CondType::Dirichlet);

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1};
    return bconds;
}


template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC2Ord(G pos = static_cast<G> (0.))
{
    gallite::operators::BoundaryCond<G, T> bcond1(0, pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Dirichlet);
    TEST_ASSERT(bcond1.type() == gallite::operators::CondType::Dirichlet);

    gallite::operators::BoundaryCond<G, T> bcond2(0, pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Neumann);
    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1, bcond2};
    return bconds;
}

template <typename T, typename G>
Equation<T, G> getMockNonHomo() // std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}, {0}}, {{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}, {0}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.),
                                T(1.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>()),
    //            std::make_pair(T(1.), noEvalCoeff<G>())};

    std::vector<Term<T, G>> terms;
    for (long unsigned int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
        cur_term_factors.reserve(term_vars[term_idx].size());

        for (long unsigned int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars[term_idx][factor_idx],
                                                          term_deriv_axes[term_idx][factor_idx]);
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              idmap));
            // delete idmap;
        }

        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEq1Ord()
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;    
    
    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{1}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1}, {0}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               new LambdaCoeff<G>(std::function<G(const G)>([](const G arg)
                                                                                            {return std::sin(arg);}))};
    std::vector<AbstractFuncOnFunc<T>*> idmap{identityMap<T>(term_vars[0][0],
                                                             term_deriv_axes[0][0]),
                                              identityMap<T>(term_vars[1][0],
                                                             term_deriv_axes[1][0])} ;

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()),
    //            std::make_pair(T(1.), LambdaCoeff<G>(std::function<G(G)>([](G arg){return std::sin(arg);})))}; // arg * 

    // std::cout << "Ready to create terms: \n";
    std::vector<Term<T, G>> terms;
    for (long unsigned int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (long unsigned int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            // idmap = identityMap<T>(term_vars[term_idx][factor_idx],
            //                        term_deriv_axes[term_idx][factor_idx]);
            // std::cout << "idmap loc " << &idmap << " coeffs_eval loc " << &(coeffs_eval.at(0)) << ' ' << &(coeffs_eval.at(1)) << '\n';
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                    term_deriv_axes[term_idx][factor_idx],
                                                    pow[term_idx][factor_idx], 
                                                    idmap[term_idx]));
            // delete idmap;
            // idmap = nullptr;
        }

        // std::cout << "Almost there!\n";
        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
        // std::cout << "Done!\n";
    }

    // std::cout << "terms.size() in launching script is" << terms.size() << '\n';
    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEqZeroingCoeff()
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;    
    
    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}}, {{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{1}}, {{0}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1}, {1}, {0}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.),
                                T(-1.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{new LambdaCoeff<G>(std::function<G(const G)>([](const G arg)
                                                                                            {return std::cos(arg);})),
                                               new LambdaCoeff<G>(std::function<G(const G)>([](const G arg)
                                                                                            {return std::sin(arg);})),
                                               noEvalCoeff<G>(),};

    std::vector<AbstractFuncOnFunc<T>*> idmap{identityMap<T>(term_vars[0][0],
                                                             term_deriv_axes[0][0]),
                                              identityMap<T>(term_vars[1][0],
                                                             term_deriv_axes[1][0]),                                                             
                                              identityMap<T>(term_vars[2][0],
                                                             term_deriv_axes[2][0])} ;

    std::vector<Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                    term_deriv_axes[term_idx][factor_idx],
                                                    pow[term_idx][factor_idx], 
                                                    idmap[term_idx]));
        }

        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEq1()
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}, {0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>())};

    std::vector<Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars[term_idx][factor_idx],
                                                          term_deriv_axes[term_idx][factor_idx]);            
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              idmap));
            // delete idmap;
        }

        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEq2() // std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;    

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}, {0}}, {{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}, {1}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.),
                                T(2.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>()),
    //            std::make_pair(T(2.), noEvalCoeff<G>())}; // sin

    std::vector<Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars[term_idx][factor_idx],
                                                          term_deriv_axes[term_idx][factor_idx]);            
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              idmap));
            // delete idmap;
        }

        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEq3()
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}, {0}}, {{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}, {0}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.),
                                T(-1.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>()),
    //            std::make_pair(T(-1.), noEvalCoeff<G>())};

    std::vector<Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars[term_idx][factor_idx],
                                                          term_deriv_axes[term_idx][factor_idx]);            
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              idmap));
            // delete idmap;
        }

        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEq4()
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;    

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{0}, {0}}, {{0}}, {{0}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}, {0}};

    std::vector<T> coeffs_const{T(- 0.01),
                                T(1.),
                                T(8.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>(),
                                               new LambdaCoeff<G>(std::function<G(const G)>([](const G arg)
                                                                                            {return std::sin(G(4.)*arg);}))};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(- 0.01), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>()),
    //            std::make_pair(T(8.), LambdaCoeff<G>(std::function<G(G)>([](G arg){return std::sin(G(4.)*arg);})))}; // sin

    std::vector<Term<T, G>> terms;
    for (int term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (int factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars[term_idx][factor_idx],
                                                          term_deriv_axes[term_idx][factor_idx]);            
            cur_term_factors.push_back(Factor<T, G>(term_vars[term_idx][factor_idx],
                                                              term_deriv_axes[term_idx][factor_idx],
                                                              pow[term_idx][factor_idx], 
                                                              idmap));
            // delete idmap;
        }

        terms.push_back(Term<T, G>(cur_term_factors,
                                   coeffs_const.at(term_idx), coeffs_eval.at(term_idx)));
    }

    return Equation<T, G>(terms);
}

template <typename T, typename G>
void runIntegrateNonHomoODETestSimple() // Testing Integrate class & its functionality, not the integration tests
{
    unsigned int freq_count = 512;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0,
                                                                2*gallite::basisfunc::getPI<G>(),
                                                                freq_count);
    gallite::prod::Domain1D<G> domain(grid, 2);

    unsigned int n_freq = 32;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(true), 
                                                                       (domain.right(true) - domain.left()) / domain.size(true));

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC2Ord<T, G>(static_cast<G>(0.));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (long unsigned int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | "; 
    std::cout << '\n';

    Equation<T, G> eq = getMockEq3<T, G>();
    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.size(true) << '\n';

    std::vector<unsigned int> vars{0}; std::vector<unsigned int> orders{2};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders, 

    integrator.solve(15);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(3.877);
    T eps(0.01);

    std::cout << "value at left: " << domain.left() << ' ' << series.at(0)(domain.left()) << '\n';
    std::cout << (series.at(0)(domain.grid.at(1)) - series.at(0)(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right(true) << ' ' << series.at(0)(domain.right(true)) << '\n';
    std::cout << "Inside the domain: \n";
    
    for (auto const& point : domain.grid)
        std::cout << series.at(0)(point).real() << " | ";
    std::cout << '\n';
    // TEST_ASSERT(std::abs(series.at('u')(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at('u')(domain.right()) - rightval) < std::abs(eps));
    // std::cout << "value at right: " << domain.grid.at(5) << ' ' << series.at('u')(domain.right()) << '\n';            
    // Validate discr & grad discr calculation functions.
}

template <typename T, typename G>
void runIntegrateSimpleODETest() // Testing Integrate class & its functionality, not the integration tests
{
    unsigned int freq_count = 512;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 2*gallite::basisfunc::getPI<G>(), freq_count);
    gallite::prod::Domain1D<G> domain(grid, 3);

    unsigned int n_freq = 64;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(true), 
                                                                       (domain.right(true) - domain.left()) / domain.size(true));

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC1Ord<T, G>(static_cast<G>(0.));

    std::cout << std::fixed;
    std::cout << std::setprecision(8);

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (long unsigned int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';

    std::cout << "Going to get mock equation: \n";        
    Equation<T, G> eq = getMockEq1Ord<T, G>();
    std::cout << "Got mock equation: \n";

    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<unsigned int> vars{0}; std::vector<unsigned int> orders{1};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders, 

    integrator.solve(30);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(-0.010);
    T eps(0.005);

    std::cout << "value at left: " << domain.left() << ' ' << series.at(0)(domain.left()) << '\n';
    std::cout << (series.at(0)(domain.grid.at(1)) - series.at(0)(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at(0)(domain.right()) << '\n';
    std::cout << "Inside the domain: np.array([";
    
    for (auto const& point : domain.grid)
        std::cout << series.at(0)(point) << ", ";
    std::cout << '\n';
    std::cout << "])\n"; 

    // std::cout << "A_n: np.array([";
    // for (auto const& coeff_fourier : series.at(0).A_n)
    //     std::cout << "complex" << coeff_fourier.get() << ", ";
    // std::cout << "])\n";    
    // TEST_ASSERT(std::abs(series.at(0)(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at(0)(domain.right()) - rightval) < std::abs(eps));     
    // Validate discr & grad discr calculation functions.
}

template <typename T, typename G>
void runZeroingCoeffODETest() // Testing Integrate class & its functionality, not the integration tests
{
    unsigned int freq_count = 512;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 2*gallite::basisfunc::getPI<G>(), freq_count);
    gallite::prod::Domain1D<G> domain(grid, 3);

    unsigned int n_freq = 32;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(true), 
                                                                       (domain.right(true) - domain.left()) / domain.size(true));

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC1Ord<T, G>(static_cast<G>(0.),
                                                                                     static_cast<G>(1.3));

    std::cout << std::fixed;
    std::cout << std::setprecision(8);

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (unsigned long freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';
    std::cout << "Going to get mock equation: \n";
    Equation<T, G> eq = getMockEqZeroingCoeff<T, G>();
    std::cout << "Got mock equation: \n";

    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<int> vars{0}; std::vector<int> orders{1};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders, 

    integrator.solve(30);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(-0.010);
    T eps(0.005);

    std::cout << "value at left: " << domain.left() << ' ' << series.at(0)(domain.left()) << '\n';
    std::cout << (series.at(0)(domain.grid.at(1)) - series.at(0)(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at(0)(domain.right()) << '\n';
    std::cout << "Inside the domain: np.array([";
    
    for (auto const& point : domain.grid)
        std::cout << "complex" << series.at(0)(point) << ", ";
    std::cout << '\n';
    std::cout << "])\n"; 

    // std::cout << "A_n: np.array([";
    // for (auto const& coeff_fourier : series.at(0).A_n)
    //     std::cout << "complex" << coeff_fourier.get() << ", ";
    // std::cout << "])\n";    
    // TEST_ASSERT(std::abs(series.at(0)(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at(0)(domain.right()) - rightval) < std::abs(eps));     
    // Validate discr & grad discr calculation functions.
}

template <typename T, typename G>
void runIntegrateNonHomODETest() // Testing Integrate class & its functionality, not the integration tests
{
    unsigned int freq_count = 512;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 2*gallite::basisfunc::getPI<G>(), freq_count);
    gallite::prod::Domain1D<G> domain(grid, 3);

    unsigned int n_freq = 64;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << domain.left() << " and " << domain.right() << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(true), 
                                                                       (domain.right(true) - domain.left()) / domain.size(true));


    std::cout << "Grid with step " << step << " between " << domain.left() << " and " << domain.right() << '\n';  
    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC2Ord<T, G>(static_cast<G>(0.));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (long unsigned int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';
    Equation<T, G> eq = getMockEq4<T, G>();
    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<unsigned int> vars{0}; std::vector<unsigned int> orders{2};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders, 

    integrator.solve(50);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(3.877);
    T eps(0.01);

    std::cout << "value at left: " << domain.left() << ' ' << series.at(0)(domain.left()) << '\n';
    std::cout << (series.at(0)(domain.grid.at(1)) - series.at(0)(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at(0)(domain.right()) << '\n';
    std::cout << "Inside the domain: np.array([";
    
    for (auto const& point : domain.grid)
        std::cout << point << ": " << series.at(0)(point) << ", ";
    std::cout << "])\n";
    
    // TEST_ASSERT(std::abs(series.at(0)(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at(0)(domain.right()) - rightval) < std::abs(eps));
    // std::cout << "value at right: " << domain.grid.at(5) << ' ' << series.at(0)(domain.right()) << '\n';            
    // Validate discr & grad discr calculation functions.
}

int main()
{
    std::cout << "Beep!\n";
    runIntegrateSimpleODETest<complexd, double>();
    // runZeroingCoeffODETest<complexdd, long double>();

    // runIntegrateNonHomoODETestSimple<complexd, double>();
    // runIntegrateNonHomODETest<complexd, double>();

    return 0;
}