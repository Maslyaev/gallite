#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include "array/array.hpp"
#include "basisfunc/prod.hpp"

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

using namespace gallite::array;
using namespace gallite::prod;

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

    int f0 = factorial_straight(0);

    int cbn = combnum(3, 2);

    for (int root_idx = 0; root_idx < poly.roots.size(); root_idx++)
    {
        TEST_ASSERT(std::abs(poly.roots.at(root_idx) - roots_ref.at(0)) < eps || 
                    std::abs(poly.roots.at(root_idx) - roots_ref.at(1)) < eps || 
                    std::abs(poly.roots.at(root_idx) - roots_ref.at(2)) < eps || 
                    std::abs(poly.roots.at(root_idx) - roots_ref.at(3)) < eps ||
                    std::abs(poly.roots.at(root_idx) - roots_ref.at(4)) < eps   );

        // TODO: implement quadrature test, even though the cur. implementation values are correct
    }

    std::function<T(T)> val_poly_3 = std::function<T(T)>([](T arg){return std::pow(arg, 3);});
    TEST_ASSERT(std::abs(quad_integrate<T, T>(val_poly_3, poly, -1, 1)) < eps);

    std::function<T(T)> val_poly_2 = std::function<T(T)>([](T arg){return std::pow(arg, 2);});
    TEST_ASSERT(std::abs(quad_integrate<T, T>(val_poly_2, poly, 0, 3) - T(27./3.)) < eps);

    Array<T> disconts_1 = linspace<T>(static_cast<T> (-1.), static_cast<T> (1.), 512);
    disconts_1 = disconts_1.get_slice({1, -1, 1});
    Domain1D<T> domain_1(static_cast<T>(-1.), static_cast<T>(1.), disconts_1, 5);
    TEST_ASSERT(std::abs(integrate(val_poly_3, domain_1)) < eps);

    Array<T> disconts_2 = linspace<T>(static_cast<T> (0), static_cast<T> (3), 512);
    disconts_2 = disconts_2.get_slice({1, -1, 1});

    Domain1D<T> domain_2(static_cast<T>(0.), static_cast<T>(3.), disconts_2, 3);
    TEST_ASSERT(std::abs(integrate(val_poly_2, domain_2) - T(27./3.)) < eps);
}

int main()
{
    runProdTest<float>();
    runProdTest<double>();
    runProdTest<long double>();

    runProdTest<complexf>();
    runProdTest<complexd>();
    runProdTest<complexdd>();

    return 0;
}