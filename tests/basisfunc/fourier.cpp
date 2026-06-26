#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>
#include <iomanip>

#include "array/array.hpp"
#include "basisfunc/prod.hpp"
#include "basisfunc/fourier.hpp"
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

using namespace gallite::array;
using namespace gallite::fourier;

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#define PARAMARR(T) Array<T>

template <typename T, typename G>
void runFourierTest()
{
    // return void();
    // Inactive test due to the functionality being moved to another (manual?) tests and since then being unchanged.
    // TODO: rethink testing approach here
  
    G eps = static_cast<G> (1E-4); // Low error threshold to account for float args  
    TEST_ASSERT(factorialStraight(6) == 720);

    Array<G> freqs = fftfreq(128, static_cast<G> (0.5));
    TEST_ASSERT(std::abs(freqs.at(0) - static_cast<G>(0.))           < eps &&
                std::abs(freqs.at(10) - static_cast<G>(0.15625))     < eps &&
                std::abs(freqs.at(20) - static_cast<G>(0.3125))      < eps &&
                std::abs(freqs.at(127) - static_cast<G>(-0.015625))  < eps);

    Array<G> test_grid = linspace<G>(0., 10., std::pow(2, 7));
    std::function<T(G)> sine([](G arg){return std::sin(static_cast<T>(arg));});
    
    Array<T> test_sine = apply<T, G>(test_grid, sine);
    std::cout << "t & x values: ";
    for (unsigned long int idx = 0; idx < test_grid.size(); idx++)
    {
        std::cout << test_grid.at(idx) << ": " << test_sine.at(idx) << " | ";
    }
    std::cout << '\n';

    Array<T> test_fft = fft<T>(test_sine);

    std::cout << ".at(0) " << test_fft.at(0) << " vs " << std::complex<G> (23.8001518) <<'\n'; // std::abs(
    std::cout << ".at(5) " << test_fft.at(5) << " vs " << std::complex<G> (-2.39402086, -2.45530298) << '\n';
    std::cout << ".at(10) " << test_fft.at(10) << " vs " << std::complex<G> (-0.351884020, -1.11472248) << '\n';

    TEST_ASSERT(std::abs(test_fft.at(0) - std::complex<G> (23.8001518)) < std::abs(static_cast <T> (eps))           &&
                std::abs(test_fft.at(5) - std::complex<G> (-2.39402086, -2.45530298)) < std::abs(static_cast <T> (eps)) &&
                std::abs(test_fft.at(10) - std::complex<G> (-0.351884020, -1.11472248)) < std::abs(static_cast <T> (eps))
                );

    std::cout << "First FFT check passed;\n";

    Array<T> reverted_fft = ifft<T>(test_fft);
    reverted_fft = T(1.)/T(reverted_fft.size()) * reverted_fft;
    // reverted_fft.numpyOutput();
    TEST_ASSERT(is_close(reverted_fft, test_sine, static_cast <T> (eps)));
}

template<typename T, typename G>
void runCFSTest(G eps = G(1E-10))
{
    // return void();
    // Inactive test due to the functionality being moved to another (manual?) tests and since then being unchanged. 
    // TODO: rethink testing approach here

    ; // Low error threshold to account for float args      

    int eq_order = 2;
    Array<G> internal_nodes = linspace<G>(G(0), // -gallite::basisfunc::getPI<G>(), 
                                          G(2) * gallite::basisfunc::getPI<G>(), 64);

    internal_nodes = internal_nodes.get_slice({1, -1, 1});

    gallite::prod::Domain1D<G> domain(-gallite::basisfunc::getPI<G>(),
                                      gallite::basisfunc::getPI<G>(),
                                      internal_nodes, 4);

    Array<G> test_grid = domain.getGrid(true);
    std::function<T(G)> sine([](G arg){return std::sin(static_cast<T>(arg));});
    Array<G> freqs = fftfreq(test_grid.size(), test_grid.at(1) - test_grid.at(0));
    
    freqs.numpyOutput(); // std::ostream& stream = 
    // UNUSED(stream);

    // std::cout << std::fixed << std::setprecision(10);
    // for (auto const freq: freqs)
    //     std::cout << freq << ' '; 
    // std::cout << '\n';

    Array<T> sine_array = apply<T, G>(test_grid, sine);
    Array<T> fft_comps = fft(sine_array);

    std::cout << "Components: " << fft_comps.at(0) << ' ' << fft_comps.at(1) << '\n';
    CorrectedFourierSeries<T, G> series('u', eq_order, domain, freqs.vals);
    std::cout << "Harmonic: " << series.harmonic_terms.size() << " poly: " << series.polynomial_terms.size();
    std::cout << " Heaviside: " << series.heaviside_terms.size() << '\n';

    Array<T> params = fft_comps; // /T(domain.size());
    params.append(zeros<T>(eq_order + 1 + internal_nodes.size()));
    PARAMREF(T) ref(params.begin(), params.end());
    series.setCoeffRef(ref);
    
    std::cout << "Initial series at " << test_grid.at(10) << " : " << sine_array.at(10);
    std::cout << " vs " << series(test_grid.at(10)) << '\n';

    TEST_ASSERT(std::abs(sine_array.at(10) - series(test_grid.at(10))) < std::abs(eps));

    params.at(series.A_n.size()) += static_cast <T> (1.);
    std::cout << "After linear component addition: series at " << test_grid.at(10) << " : " << sine_array.at(10)
                                                                                               + static_cast<T>(test_grid.at(10));
    std::cout << " vs " << series(test_grid.at(10)) << '\n';
    TEST_ASSERT(std::abs(sine_array.at(10) + static_cast<T>(test_grid.at(10)) - series(test_grid.at(10))) < std::abs(eps));
}

int main()
{
    runCFSTest<complexf, float>();

    runFourierTest<complexf, float>();
    runFourierTest<complexd, double>();
    runFourierTest<complexdd, long double>();

    return 0;
}