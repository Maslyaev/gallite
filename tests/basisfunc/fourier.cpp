#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include "array/array.hpp"
#include "basisfunc/prod.hpp"
#include "basisfunc/fourier.hpp"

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
using namespace gallite::fourier;

template <typename T, typename G>
void runFourierTest()
{
    G eps = static_cast<G> (1E-4); // Low error threshold to account for float args  
    TEST_ASSERT(factorial_straight(6) == 720);

    Array<G> freqs = fftfreq(128, static_cast<G> (0.5));
    TEST_ASSERT(std::abs(freqs.at(0) - static_cast<G>(0.))           < eps &&
                std::abs(freqs.at(10) - static_cast<G>(0.15625))     < eps &&
                std::abs(freqs.at(20) - static_cast<G>(0.3125))      < eps &&
                std::abs(freqs.at(127) - static_cast<G>(-0.015625))  < eps);

    Array<G> test_grid = linspace<G>(0., 10., std::pow(2, 7));
    std::function<T(G)> sine([](G arg){return std::sin(static_cast<T>(arg));});
    Array<T> test_sine = apply<T, G>(test_grid, sine);
    Array<T> test_fft = fft<T>(test_sine);

    std::cout << ".at(0)" << std::abs(test_fft.at(0) - std::complex<G> (23.072129)) << '\n';
    std::cout << ".at(5)" << std::abs(test_fft.at(5) - std::complex<G> (-2.321193, -2.750496)) << '\n';
    std::cout << ".at(10)" << std::abs(test_fft.at(10) - std::complex<G> (-0.309366, -1.247028)) << '\n';

    // TEST_ASSERT(true)
    TEST_ASSERT(std::abs(test_fft.at(0) - std::complex<G> (23.072129)) < std::abs(static_cast <T> (eps))           &&
                std::abs(test_fft.at(5) - std::complex<G> (-2.321193, -2.750496)) < std::abs(static_cast <T> (eps)) &&
                std::abs(test_fft.at(10) - std::complex<G> (-0.309366, -1.247028)) < std::abs(static_cast <T> (eps))
                );

    Array<T> reverted_fft = ifft<T>(test_fft);
    TEST_ASSERT(is_close(reverted_fft, test_sine, static_cast <T> (eps)));

    Array<T> internal_nodes(static_cast<T> (0.1), static_cast<T> (9.9), 15); 
    gallite::prod::Domain1D<G> domain(static_cast<T> (0.), static_cast<T> (10.), internal_nodes, 4);

    CorrectedFourierSeries<T, G> series('u', 2, domain, domain.size());

    
}

int main()
{
    runFourierTest<complexf, float>();
    runFourierTest<complexd, double>();
    runFourierTest<complexdd, long double>();

    return 0;
}