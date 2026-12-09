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

#include "core/integrate.hpp"

#include "../tester.hpp"

typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;


using namespace gallite::equation;
using namespace gallite::integrate;

template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC(G pos = static_cast<G> (0.))
{
    gallite::operators::BoundaryCond<G, T> bcond1('u', pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Dirichlet);
    TEST_ASSERT(bcond1.type() == gallite::operators::CondType::Dirichlet);

    gallite::operators::BoundaryCond<G, T> bcond2('u', pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Neumann);
    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1, bcond2};
    return bconds;
}

template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC1Ord(G pos = static_cast<G> (0.))
{
    gallite::operators::BoundaryCond<G, T> bcond1('u', pos, static_cast<T> (1.), 
                                                  gallite::operators::CondType::Dirichlet);
    TEST_ASSERT(bcond1.type() == gallite::operators::CondType::Dirichlet);

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1};
    return bconds;
}


template <typename T, typename G>
std::vector<gallite::operators::BoundaryCond<G, T>> getMockBC_LV(G pos = static_cast<G> (0.))
{
    gallite::operators::BoundaryCond<G, T> bcond1(0, pos, static_cast<T> (4.), 
                                                  gallite::operators::CondType::Dirichlet);
    TEST_ASSERT(bcond1.type() == gallite::operators::CondType::Dirichlet);

    gallite::operators::BoundaryCond<G, T> bcond2(1, pos, static_cast<T> (2.), 
                                                  gallite::operators::CondType::Dirichlet);
    std::vector<gallite::operators::BoundaryCond<G, T>> bconds{bcond1, bcond2};
    return bconds;
}

template <typename T, typename G>
Equation<T, G> getMockEqSimplest() // std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;
    
    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{'u'}}, {{'u'}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{1}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1}, {1}};

    std::vector<T> coeffs_const{T(1.),
                                T(0.5)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(-0.5), noEvalCoeff<G>())}; // sin

    std::vector<Term<T, G>> terms;
    for (unsigned long term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (unsigned long factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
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
Equation<T, G> getMockEq1() // std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;    
    
    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{'u'}, {'u'}}, {{'u'}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>())}; // sin

    std::vector<Term<T, G>> terms;
    for (unsigned long term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (unsigned long factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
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

    std::cout << "Test equations constructed \n";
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

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{'u'}, {'u'}}, {{'u'}}, {{'u'}}};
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
    //            std::make_pair(T(1.), noEvalCoeff<G>())}; // sin

    std::vector<Term<T, G>> terms;
    for (unsigned long term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (unsigned long factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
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

    std::cout << "Test equations constructed \n";
    return Equation<T, G>(terms);
}

template <typename T, typename G>
Equation<T, G> getMockEq3() // std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;

    std::vector<std::vector<std::vector<unsigned int>>> term_vars {{{'u'}, {'u'}}, {{'u'}}, {{'u'}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes {{{0}, {1}}, {{2}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow {{1, 1}, {1}, {0}};

    std::vector<T> coeffs_const{T(1.),
                                T(1.),
                                T(-1)};

    std::vector<AbstractCoeff<G>*> coeffs_eval{noEvalCoeff<G>(),
                                               noEvalCoeff<G>(),
                                               noEvalCoeff<G>()};

    // std::vector<std::pair<T, AbstractCoeff<G>>>
    //     coeffs{std::make_pair(T(1.), noEvalCoeff<G>()), 
    //            std::make_pair(T(1.), noEvalCoeff<G>()),
    //            std::make_pair(T(-1), noEvalCoeff<G>())}; // sin

    std::vector<Term<T, G>> terms;
    for (unsigned long term_idx = 0; term_idx < term_vars.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
                cur_term_factors.reserve(term_vars[term_idx].size());

        for (unsigned long factor_idx = 0; factor_idx < term_vars.at(term_idx).size(); factor_idx++)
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

    std::cout << "Test equations constructed \n";
    return Equation<T, G>(terms);
}

template <typename T, typename G>
std::vector<Equation<T, G>> getMockEqLV() // std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> *solution_series
{
    using gallite::onfunc::identityMap;
    using gallite::onfunc::AbstractFuncOnFunc;
    using gallite::onfunc::noEvalCoeff;
    using gallite::onfunc::LambdaCoeff;
    using gallite::onfunc::AbstractCoeff;    

    T alpha = T(1.), beta = T(-1.), gamma = T(1.), delta = T(-1.); 

    std::vector<std::vector<std::vector<unsigned int>>> term_vars_u {{{0}}, {{0}}, {{0}, {1}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes_u {{{1}}, {{0}}, {{0}, {0}}};
    std::vector<std::vector<unsigned int>> pow_u {{1}, {1}, {1, 1}};

    std::vector<T> coeffs_const_u{T(1.),
                                  T(- alpha),
                                  T (-beta)};

    std::vector<AbstractCoeff<G>*> coeffs_eval_u{noEvalCoeff<G>(),
                                                 noEvalCoeff<G>(),
                                                 noEvalCoeff<G>()};

    std::vector<Term<T, G>> terms_u;
    for (unsigned long term_idx = 0; term_idx < term_vars_u.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
        cur_term_factors.reserve(term_vars_u[term_idx].size());

        for (unsigned long factor_idx = 0; factor_idx < term_vars_u.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars_u[term_idx][factor_idx],
                                                          term_deriv_axes_u[term_idx][factor_idx]);            
            cur_term_factors.push_back(Factor<T, G>(term_vars_u[term_idx][factor_idx],
                                                    term_deriv_axes_u[term_idx][factor_idx],
                                                    pow_u[term_idx][factor_idx], 
                                                    idmap));
            // delete idmap;
            std::cout << "Factor created and pushed back \n";
        }

        terms_u.push_back(Term<T, G>(cur_term_factors,
                                     coeffs_const_u.at(term_idx), coeffs_eval_u.at(term_idx)));
        std::cout << "Term created and pushed back \n";                                               
    }

    std::vector<std::vector<std::vector<unsigned int>>> term_vars_v {{{1}}, {{0}, {1}}, {{1}}};
    std::vector<std::vector<std::vector<unsigned int>>> term_deriv_axes_v {{{1}}, {{0}, {0}}, {{0}}};
    std::vector<std::vector<unsigned int>> pow_v {{1}, {1, 1}, {1}};

    std::vector<T> coeffs_const_v{T(1.),
                                  T(- gamma),
                                  T (-delta)};

    std::vector<AbstractCoeff<G>*> coeffs_eval_v{noEvalCoeff<G>(),
                                                 noEvalCoeff<G>(),
                                                 noEvalCoeff<G>()};

    std::vector<Term<T, G>> terms_v;
    for (unsigned long term_idx = 0; term_idx < term_vars_v.size(); term_idx++)
    {
        std::vector<Factor<T, G>> cur_term_factors;
        cur_term_factors.reserve(term_vars_v[term_idx].size());

        for (unsigned long factor_idx = 0; factor_idx < term_vars_v.at(term_idx).size(); factor_idx++)
        {
            AbstractFuncOnFunc<T>* idmap = identityMap<T>(term_vars_v[term_idx][factor_idx],
                                                          term_deriv_axes_v[term_idx][factor_idx]);            
            cur_term_factors.push_back(Factor<T, G>(term_vars_v[term_idx][factor_idx],
                                                    term_deriv_axes_v[term_idx][factor_idx],
                                                    pow_v[term_idx][factor_idx], 
                                                    idmap));
            // delete idmap;
            std::cout << "Factor created and pushed back \n";
        }


        terms_v.push_back(Term<T, G>(cur_term_factors,
                                     coeffs_const_v.at(term_idx), coeffs_eval_v.at(term_idx)));
        std::cout << "Term created and pushed back \n";
    }

    std::vector<Equation<T, G>> res{Equation<T, G>(terms_u), Equation<T, G>(terms_v)}; 
    std::cout << "Test equations constructed \n";
    return res;
}

// template <typename T, typename G>
// std::vector<Equation<T, G>> getMockStableSystem()
// {
//     std::function<T(T)> identity_func([](T arg){return arg;});

//     std::vector<std::vector<int>> term_vars_u {{'u'}, {'u', 'v'}};
//     std::vector<std::vector<int>> term_deriv_axes_u {{1}, {0, 0}};
//     std::vector<std::vector<int>> pow_u {{1}, {1, 1}};
//     std::vector<std::vector<std::function<T(T)>>> funcs_on_factors_u{{identity_func}, 
//                                                                      {identity_func, identity_func}};

//     std::vector<std::pair<T, std::function<T(G)>>>
//         coeffs_u{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
//                  std::make_pair(T(-0.5), std::function<T(G)>([](G arg){return T(1.);}))};

//     std::vector<Term<T, G>> terms_u;
//     for (int term_idx = 0; term_idx < term_vars_u.size(); term_idx++)
//     {
//         terms_u.push_back(Term<T, G>(term_vars_u.at(term_idx), term_deriv_axes_u.at(term_idx),
//                                                pow_u.at(term_idx), funcs_on_factors_u.at(term_idx), coeffs_u.at(term_idx)));
//     }


//     std::vector<std::vector<int>> term_vars_v {{'v'}, {'u', 'v'}};
//     std::vector<std::vector<int>> term_deriv_axes_v {{1}, {0, 0}};
//     std::vector<std::vector<int>> pow_v {{1}, {1, 1}};
//     std::vector<std::vector<std::function<T(T)>>> funcs_on_factors_v{{identity_func}, 
//                                                                      {identity_func, identity_func}};

//     std::vector<std::pair<T, std::function<T(G)>>>
//         coeffs_v{std::make_pair(T(1.), std::function<T(G)>([](G arg){return T(1.);})), 
//                  std::make_pair(T(-1.), std::function<T(G)>([](G arg){return T(1.);}))};

//     std::vector<Term<T, G>> terms_v;
//     for (int term_idx = 0; term_idx < term_vars_v.size(); term_idx++)
//     {
//         terms_v.push_back(Term<T, G>(term_vars_v.at(term_idx), term_deriv_axes_v.at(term_idx),
//                                                pow_v.at(term_idx), funcs_on_factors_v.at(term_idx), coeffs_v.at(term_idx)));
//     }

//     std::vector<Equation<T, G>> res{Equation<T, G>(terms_u), Equation<T, G>(terms_v)}; 
//     return res;
// }

template<typename T, typename G>
void runTermTest()
{
    std::function<T(T)> identity_func([](T arg){return arg;});

    std::vector<int> term_vars {'u', 'u'};
    std::vector<int> term_deriv_keys {0, 1};
    std::vector<int> term_pows {2, 1};
    std::vector<std::function<T(T)>> term_func_on_factors {identity_func, identity_func};

    Term<T, G> term(term_vars, term_deriv_keys, term_pows, term_func_on_factors);

    std::pair<std::vector<int>, std::vector<int>> term_info = term.getFactorKeys();
    TEST_ASSERT(std::get<0>(term_info).size() == std::get<1>(term_info).size());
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

// template<typename T, typename G>
// void runEquationTest()
// {
//     gallite::array::Array<G> grid = gallite::array::linspace<G>(0, 15, 32);
//     gallite::prod::Domain1D<G> domain(grid, 3);

//     gallite::array::Array<G> freqs = gallite::fourier::fftfreq<G>(grid.size(), grid.at(1) - grid.at(0));
//     std::map<int, gallite::fourier::CorrectedFourierSeries<T, G>> series;
//     gallite::fourier::CorrectedFourierSeries<T, G> series_x('u', 2, domain, freqs.vals);

//     std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC<T, G>();
//     ParamInitializer<T, G> parameters(domain.size() + 3 + domain.size() - 2, domain, bconds);
//     gallite::array::Array<T> param_val = parameters.getParams();

//     PARAMREF(T) ref(param_val.begin(), param_val.end());
//     series_x.setCoeffRef(ref);

//     domain.setFreqs(freqs);
//     series.emplace('u', series_x);
//     Equation<T, G> eq = getMockEq1<T, G>();

//     std::cout << ((*eq.solution_series).at('u')).getParamCount() << '\n';

//     std::vector<std::vector<std::pair<int, int>>> parameters_keys = eq.getParametersKeys();
//     for (auto const& pair : parameters_keys.at(0))
//         std::cout << pair.first << ' ' << pair.second << " | " << '\n';
    
//     // std::cout << "exp" << series_x.harmonic_terms.at(0).exponent << '\n';
//     std::pair<T, std::vector<T>> precalc_vals_operator = eq.getODParamMultipliers(series_x.harmonic_terms.at(0), 0, 
//                                                                                   series, parameters_keys, domain);
//     std::cout << "Precalc_vals operator: const " << std::get<0>(precalc_vals_operator);
//     std::cout << " and vector of "<< std::get<1>(precalc_vals_operator).size() << '\n';

//     std::pair<T, std::vector<T>> precalc_vals_consistency = eq.getCParamMultipliers(series, parameters_keys, 
//                                                                                     domain.grid.at(1) - static_cast<G>(1E-5),
//                                                                                     domain.grid.at(1) + static_cast<G>(1E-5));
//     std::cout << "Precalc_vals consistency: const " << std::get<0>(precalc_vals_consistency);
//     std::cout << " and vector of "<< std::get<1>(precalc_vals_consistency).size() << '\n';

//     TEST_ASSERT(true);
// }

template <typename T, typename G>
void runIntegrateSimplestODETest() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 128;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(-gallite::basisfunc::getPI<G>(),
                                                                gallite::basisfunc::getPI<G>(),
                                                                freq_count);
    gallite::prod::Domain1D<G> domain(grid, 2);

    int n_freq = freq_count-4;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC1Ord<T, G>(static_cast<G>(-gallite::basisfunc::getPI<G>()));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (int freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';
    
    Equation<T, G> eq = getMockEqSimplest<T, G>();
    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<int> vars{'u'}; std::vector<int> orders{1};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, true); // vars, orders, 

    integrator.solve(15);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(-0.010);
    T eps(0.005);

    std::cout << "value at left: " << domain.left() << ' ' << series.at('u')(domain.left()) << '\n';
    std::cout << (series.at('u')(domain.grid.at(1)) - series.at('u')(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at('u')(domain.right()) << '\n'; 
    std::cout << "Inside the domain: \n";
    
    for (auto const& point : domain.grid)
        std::cout << series.at('u')(point).real() << " | ";
    std::cout << '\n';
    // TEST_ASSERT(std::abs(series.at('u')(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at('u')(domain.right()) - rightval) < std::abs(eps));
    
    // Validate discr & grad discr calculation functions.
}

template <typename T, typename G>
void runIntegrateLVTest() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 128;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0,
                                                                0.1*gallite::basisfunc::getPI<G>(),
                                                                freq_count);
    grid.numpyOutput(); // std::ostream& stream = 
    gallite::prod::Domain1D<G> domain(grid, 4);

    int n_freq = 32;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC_LV<T, G>(static_cast<G>(0.));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (unsigned long freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';

    std::vector<Equation<T, G>> system = getMockEqLV<T, G>();

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<int> vars{'u'}; std::vector<int> orders{2};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders, 

    integrator.solve(150, true, false);
    series = integrator.getSeries();

    // T leftval(1.);
    // T rightval(-0.010);
    T eps(0.005);

    gallite::array::Array<G> solution(grid.size());
    for (long unsigned int i = 0; i < grid.size(); i++)
        solution.at(i) = series.at(0)(grid.at(i)).real();

    solution.numpyOutput(); // stream = 
    // UNUSED(stream);

    // std::cout << "value at left: " << domain.left() << ' ' << series.at(0)(domain.left()) << '\n';
    // std::cout << (series.at(0)(domain.grid.at(1)) - series.at(0)(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    // std::cout << "value at right: " << domain.right() << ' ' << series.at(0)(domain.right()) << '\n'; 
    // std::cout << "Inside the domain: \n";
    
    // for (auto const& point : domain.grid)
    //     std::cout << series.at(0)(point) << " | ";
    // std::cout << '\n';
    // TEST_ASSERT(std::abs(series.at(0)(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at(0)(domain.right()) - rightval) < std::abs(eps));
    
    // Validate discr & grad discr calculation functions.
}


template <typename T, typename G>
void runIntegrateNonHomODETest() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 64;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(-gallite::basisfunc::getPI<G>(),
                                                                gallite::basisfunc::getPI<G>(),
                                                                freq_count);
    gallite::prod::Domain1D<G> domain(grid, 2);

    int n_freq = 32;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC<T, G>(static_cast<G>(-gallite::basisfunc::getPI<G>()));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (unsigned long freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';
    Equation<T, G> eq = getMockEq3<T, G>();
    std::vector<Equation<T, G>> system{eq};

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<int> vars{'u'}; std::vector<int> orders{2};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders, 

    integrator.solve(15);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(3.877);
    T eps(0.01);

    std::cout << "value at left: " << domain.left() << ' ' << series.at('u')(domain.left()) << '\n';
    std::cout << (series.at('u')(domain.grid.at(1)) - series.at('u')(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at('u')(domain.right()) << '\n';
    std::cout << "Inside the domain: \n";
    
    for (auto const& point : domain.grid)
        std::cout << series.at('u')(point).real() << " | ";
    std::cout << '\n';
    // TEST_ASSERT(std::abs(series.at('u')(domain.left()) - leftval) < std::abs(eps));
    // TEST_ASSERT(std::abs(series.at('u')(domain.right()) - rightval) < std::abs(eps));
    // std::cout << "value at right: " << domain.grid.at(5) << ' ' << series.at('u')(domain.right()) << '\n';            
    // Validate discr & grad discr calculation functions.
}

template <typename T, typename G>
void runIntegrateODESystemTest() // Testing Integrate class & its functionality, not the integration tests
{
    int freq_count = 128;
    gallite::array::Array<G> grid = gallite::array::linspace<G>(0,
                                                                0.5*gallite::basisfunc::getPI<G>(),
                                                                freq_count);
    gallite::prod::Domain1D<G> domain(grid, 4);

    int n_freq = 32;
    G step = grid.at(1) - grid.at(0);
    std::cout << "Grid with step " << step << " between " << grid.at(1) << " and " << grid.at(0) << '\n';  
    gallite::array::Array<G> freqs_init = gallite::fourier::fftfreq<G>(domain.size(), 
                                                                       (domain.right() - domain.left()) / domain.size());

    std::map<unsigned int, gallite::fourier::CorrectedFourierSeries<T, G>> series;

    std::vector<gallite::operators::BoundaryCond<G, T>> bconds = getMockBC_LV<T, G>(static_cast<G>(0));

    domain.setFreqs(freqs_init);
    std::cout << "Frequencies: \n";
    for (unsigned long freq_idx = 0; freq_idx < domain.freqs.size(); freq_idx++)
        std::cout << freq_idx << ' ' << domain.freqs.at(freq_idx) << " | ";
    std::cout << '\n';
    std::vector<Equation<T, G>> system = getMockEqLV<T, G>();

    std::cout << "Before running test: domain size is " << domain.grid.size() << '\n';

    std::vector<int> vars{0, 1}; std::vector<int> orders{1, 1};
    Integrate<T, G> integrator(system, domain, bconds, n_freq, false); // vars, orders,

    integrator.solve(20, true, true);
    series = integrator.getSeries();

    T leftval(1.);
    T rightval(3.877);
    T eps(0.01);

    std::cout << "value at left: " << domain.left() << ' ' << series.at(1)(domain.left()) << '\n';
    std::cout << (series.at(1)(domain.grid.at(1)) - series.at(1)(domain.grid.at(0)))/(domain.grid.at(1) - domain.grid.at(0)) << '\n';
    std::cout << "value at right: " << domain.right() << ' ' << series.at(1)(domain.right()) << '\n';
    std::cout << "Inside the domain: \n";

    gallite::array::Array<G> solution(grid.size());
    for (long unsigned int i = 0; i < grid.size(); i++)
        solution.at(i) = series.at(0)(grid.at(i)).real();

    solution.numpyOutput(); // std::ostream& stream = 
    // UNUSED(stream);

    // for (auto const& point : domain.grid)
    //     std::cout << series.at(0)(point).real() << " | ";
    // std::cout << '\n';    
    
    // std::cout << "A_n: np.array([";
    // for (auto const& coeff_fourier : series.at(0).A_n)
    //     std::cout << "complex" << coeff_fourier.get() << ", ";
    // std::cout << "])\n";

    // std::cout << "a_n: ";
    // for (auto const& coeff_fourier : series.at(0).a_n)
    //     std::cout << coeff_fourier.get() << " | "; 
    // std::cout << "\n\n";

    // std::cout << "x: np.array([";
    // for (auto const& point : domain.grid)
    //     std::cout << series.at(0)(point).real() << ", ";
    // std::cout << "])\n\n";

    // std::cout << "y: np.array([";
    // for (auto const& point : domain.grid)
    //     std::cout << series.at(1)(point).real() << ", ";
    // std::cout << "])\n";
}




int main()
{
    // runTermTest<complexf, float>();
    // runParamInitTest<complexf, float>();
    // runEquationTest<complexf, float>();
    // runIntegrateSimpleODETest<complexf, float>();
    // runIntegrateSimpleODETest<complexd, double>();
    // runIntegrateSimpleODETest<complexdd, long double>();
    // runIntegrateSimplestODETest<complexdd, long double>();

    // runIntegrateODESystemTest<complexd, double>();
    runIntegrateLVTest<complexdd, long double>();

    return 0;
}