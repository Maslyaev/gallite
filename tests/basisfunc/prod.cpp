#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include <iomanip>

#include "array/array.hpp"
#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"

#include "../tester.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

using namespace gallite::array;
using namespace gallite::basisfunc;
using namespace gallite::prod;

// template <typename T>
// void runProdTest()
// {
//     auto eps = std::abs(static_cast <T> (1E-4)); // TODO: implement alternative precision for different data types.

//     int order = 5;
//     LegendrePoly<T> poly(order);
//     std::vector<T> roots_ref = {
//                                     static_cast<T> (0.),
//                                     static_cast<T> (-0.538469),
//                                     static_cast<T> (0.538469),
//                                     static_cast<T> (-0.90618),
//                                     static_cast<T> (0.90618)
//                                };

//     std::vector<T> quad_coeff_ref = {
//                                         static_cast<T> (0.568889),
//                                         static_cast<T> (0.478629),
//                                         static_cast<T> (0.236927),
//                                     };

//     Array<T> root_vals(0);
//     root_vals.from_vector(roots_ref);
//     root_vals = poly(root_vals);
//     Array<T> quad_coeff = poly.getQuadratureCoeff();

//     Array<T> poly_roots = poly.getRoots();
//     for (unsigned long root_idx = 0; root_idx < poly_roots.size(); root_idx++)
//     {
//         TEST_ASSERT(std::abs(poly_roots.at(root_idx) - roots_ref.at(0)) < eps || 
//                     std::abs(poly_roots.at(root_idx) - roots_ref.at(1)) < eps || 
//                     std::abs(poly_roots.at(root_idx) - roots_ref.at(2)) < eps || 
//                     std::abs(poly_roots.at(root_idx) - roots_ref.at(3)) < eps ||
//                     std::abs(poly_roots.at(root_idx) - roots_ref.at(4)) < eps   );

//         // TODO: implement quadrature test, even though the cur. implementation values are correct
//     }

//     std::function<T(T)> val_poly_3 = std::function<T(T)>([](T arg){return std::pow(arg, T(3.));});
//     TEST_ASSERT(std::abs(quad_integrate<T, T>(val_poly_3, poly, -1, 1)) < eps);

//     std::function<T(T)> val_poly_2 = std::function<T(T)>([](T arg){return std::pow(arg, T(2.));});
//     TEST_ASSERT(std::abs(quad_integrate<T, T>(val_poly_2, poly, 0, 3) - T(27./3.)) < eps);

//     Array<T> disconts_1 = linspace<T>(static_cast<T> (-1.), static_cast<T> (1.), 512);
//     disconts_1 = disconts_1.get_slice({1, -1, 1});
//     Domain1D<T> domain_1(static_cast<T>(-1.), static_cast<T>(1.), disconts_1, 5);
//     TEST_ASSERT(std::abs(integrate_GQ(val_poly_3, domain_1)) < eps);

//     Array<T> disconts_2 = linspace<T>(static_cast<T> (0), static_cast<T> (3), 512);
//     disconts_2 = disconts_2.get_slice({1, -1, 1});

//     Domain1D<T> domain_2(static_cast<T>(0.), static_cast<T>(3.), disconts_2, 3);
//     TEST_ASSERT(std::abs(integrate_GQ(val_poly_2, domain_2) - T(27./3.)) < eps);
// }

template <typename T>
void runProdTest()
{
    auto eps = std::abs(static_cast <T> (1E-4)); // TODO: implement alternative precision for different data types.

    int order = 5;
    LegendrePoly<T> poly(order);
    std::vector<T> roots_ref = {
                                    static_cast<T> (0.),
                                    static_cast<T> (-0.538469),
                                    static_cast<T> (0.538469),
                                    static_cast<T> (-0.90618),
                                    static_cast<T> (0.90618)
                               };

    std::vector<T> quad_coeff_ref = {
                                        static_cast<T> (0.568889),
                                        static_cast<T> (0.478629),
                                        static_cast<T> (0.236927),
                                    };

    Array<T> root_vals(0);
    root_vals.from_vector(roots_ref);
    root_vals = poly(root_vals);
    Array<T> quad_coeff = poly.getQuadratureCoeff();

    Array<T> poly_roots = poly.getRoots();
    for (unsigned long root_idx = 0; root_idx < poly_roots.size(); root_idx++)
    {
        TEST_ASSERT(std::abs(poly_roots.at(root_idx) - roots_ref.at(0)) < eps || 
                    std::abs(poly_roots.at(root_idx) - roots_ref.at(1)) < eps || 
                    std::abs(poly_roots.at(root_idx) - roots_ref.at(2)) < eps || 
                    std::abs(poly_roots.at(root_idx) - roots_ref.at(3)) < eps ||
                    std::abs(poly_roots.at(root_idx) - roots_ref.at(4)) < eps   );

        // TODO: implement quadrature test, even though the cur. implementation values are correct
    }

    std::function<T(T)> val_poly_1 = std::function<T(T)>([](T arg){return std::pow(arg, T(3.));});
    auto intval_1 = std::abs(quad_integrate<T, T>(val_poly_1, poly, -1, 1));

    std::function<T(T)> val_poly_2 = std::function<T(T)>([](T arg){return std::pow(arg, T(2.));});
    auto intval_2 = std::abs(quad_integrate<T, T>(val_poly_2, poly, 0, 3) - T(27./3.)); // - T(27./3.)


    Array<T> disconts_1 = linspace<T>(static_cast<T> (-1.), static_cast<T> (1.), 512);
    disconts_1 = disconts_1.get_slice({1, -1, 1});
    Domain1D<T> domain_1(static_cast<T>(-1.), static_cast<T>(1.), disconts_1, 5);
    auto intval_3 = std::abs(integrate_GQ(val_poly_1, domain_1));

    Array<T> disconts_2 = linspace<T>(static_cast<T> (0), static_cast<T> (3), 512);
    disconts_2 = disconts_2.get_slice({1, -1, 1});

    Domain1D<T> domain_2(static_cast<T>(0.), static_cast<T>(3.), disconts_2, 3);
    auto intval_4 = std::abs(integrate_GQ(val_poly_2, domain_2) - T(27./3.)); // - T(27./3.)

    std::cout << "Must be 0-s: " << intval_1 << ' ' << intval_2 << ' ' << intval_3 << ' ' << intval_4 << '\n';

    TEST_ASSERT(intval_1 < eps);
    TEST_ASSERT(intval_2 < eps); // std::abs(quad_integrate<T, T>(val_poly_2, poly, 0, 3) - T(27./3.))
    TEST_ASSERT(intval_3 < eps);
    TEST_ASSERT(intval_4 < eps); // std::abs(integrate_GQ(val_poly_2, domain_2) - T(27./3.))

}


template <typename T, typename G>
void testBasisIntegration()
{
    std::function<T(G)> func = std::function<T(G)>([](G arg){UNUSED(arg); return T(-1.);});
    T freq_1(0.), freq_2(1/(2.*getPI<double>())), freq_3(1./(2.*getPI<double>())); // (0.156668);

    std::function<T(G)> eval_func_1 = std::function<T(G)>([freq = freq_1, func](G arg)
                                                          {return std::exp(T(0., 1.) * T(2.) * freq * T(arg) * getPI<T>()) *
                                                           std::conj(func(arg));});

    std::function<T(G)> eval_func_2 = std::function<T(G)>([freq = freq_2, func](G arg)
                                                          {return std::exp(T(0., 1.) * T(2.) * freq * T(arg) * getPI<T>()) *
                                                           std::conj(func(arg));});

    std::function<T(G)> eval_func_3 = std::function<T(G)>([freq = freq_3, func](G arg)
                                                          {return std::exp(T(0., 1.) * T(2.) * freq * T(arg) * getPI<T>()) *
                                                           std::conj(func(arg));});

    Array<G> disconts_1 = linspace<G>(static_cast<G> (-getPI<G>()), static_cast<G> (getPI<G>()), 128);
    disconts_1 = disconts_1.get_slice({1, -1, 1});
    Domain1D<G> domain(static_cast<G>(-getPI<G>()), static_cast<G>(getPI<G>()), disconts_1, 3);

    std::cout << std::fixed << std::setprecision(10);

    std::cout << "Integr with const basis function " << freq_1 << ' ' << integrate_GQ(eval_func_1, domain) << '\n';
    std::cout << '\n';
    for (auto grid : domain.grid)
        std::cout << grid << " : " << eval_func_2(grid) << " | ";
    std::cout << '\n';

    std::cout << "Integr with arbitrary basis function " << freq_2 << integrate_GQ(eval_func_2, domain) << '\n';
    std::cout << '\n';
    for (auto grid : domain.grid)
        std::cout << grid << " : " << eval_func_3(grid) << " | ";
    std::cout << '\n';
        
    std::cout << "Integr with realistic function " << freq_3 << integrate_GQ(eval_func_3, domain) << '\n';
    std::cout << "testval " << std::exp(-getPI<T>()) << '\n';

}

int main()
{
    runProdTest<float>();
    runProdTest<double>();
    runProdTest<long double>();

    runProdTest<complexf>();
    runProdTest<complexd>();
    runProdTest<complexdd>();

    testBasisIntegration<complexdd, long double>();

    return 0;
}