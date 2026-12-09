#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include "array/array.hpp"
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

using namespace gallite::basisfunc;

template <typename T, typename G>
void runBasisTest(T eps_base = T(1E-7))
{
    auto eps = std::abs(eps_base);
    TEST_ASSERT(heaviside(static_cast<T>(-1.)) == static_cast<T>(0.));
    TEST_ASSERT(heaviside(static_cast<T>(1.)) == static_cast<T>(1.));

    if constexpr (std::is_same<T, complexf>::value || std::is_same<T, complexd>::value || std::is_same<T, complexdd>::value)
    {
        Monomial<T, G> monomial_second_ord(2);
        TEST_ASSERT(std::abs(monomial_second_ord(static_cast <G> (2.)) - static_cast <T> (4.)) < eps);

        std::cout << "monomial_second_ord assert passed!\n";

        Monomial<T, G> monomial_first_ord(1, std::function([](G arg){UNUSED(arg); return static_cast <T> (5.);}));
        TEST_ASSERT(std::abs(monomial_first_ord(static_cast <G> (2.)) - static_cast <T> (10.)) < eps);

        std::cout << "monomial_first_ord assert passed!\n";

        G loc = static_cast <G> (2.);
        std::function<T(G)> heaviside_part([loc](G arg){return T(heaviside<G>(arg - loc));});
        std::function<G(G)> on_arg([loc](G arg){return arg - loc;});    
        Monomial<T, G> monomial_heaviside(3, heaviside_part, on_arg);
        std::cout << std::abs(monomial_heaviside(static_cast <G> (-12.))) << " vs " << eps;
        std::cout << ' ' << std::abs(monomial_heaviside(static_cast <G> (-12.))) << ' ' << eps << '\n';
        std::cout << std::abs(monomial_heaviside(static_cast <G> (5.))) << " vs " << std::abs(static_cast <T> (27.));
        std::cout << ' ' << std::abs(monomial_heaviside(static_cast <G> (5.)) - static_cast <T> (27.)) << ' ' << eps << '\n';

        TEST_ASSERT(std::abs(monomial_heaviside(static_cast <G> (-12.))) < eps && 
                    std::abs(monomial_heaviside(static_cast <G> (5.)) - static_cast <T> (27.)) < eps);

        std::cout << "monomial_heaviside assert passed!\n";

        G freq = static_cast<G>(2.) * getPI<G>();
        std::function<T(G)> intrinsic_coeff = std::function<T(G)>([freq](G arg){return T(0., 1.) * T(arg) * T(freq);});
        Harmonic<T, G> basic_harmonic(freq, intrinsic_coeff);

        G point = static_cast<G>(1.);
        std::cout << basic_harmonic(point) << ' ' << intrinsic_coeff(point) * 
                             std::exp(T(0., 1.) * T(freq) * point) << '\n'; // T(0., 1.) * T(2.) *getPI<T>() * 
        TEST_ASSERT(std::abs(basic_harmonic(point) - intrinsic_coeff(point) * 
                             std::exp(T(0., 1.) * T(freq) * point)) < eps); //  T(0., 1.) * T(2.) * * getPI<T>()

        std::cout << "basic_harmonic assert passed!\n";    
    }
    else if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value || std::is_same<T, long double>::value)
    {
        TEST_ASSERT(true);
    }
}

int main()
{
    runBasisTest<float, float>(1E-5f);
    runBasisTest<double, double>(1E-7);
    runBasisTest<long double, long double>(1E-9);

    runBasisTest<complexf, float>(complexf(1E-5f));
    // runBasisTest<complexf, complexf>(complexf(1E-6f));

    runBasisTest<complexd, double>(complexf(1E-7));
    // runBasisTest<complexd, complexd>();

    runBasisTest<complexdd, long double>(complexf(1E-9l));
    // runBasisTest<complexdd, complexdd>();

    return 0;
}