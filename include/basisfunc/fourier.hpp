#pragma once

#include <cstdlib>
#include <stdexcept>
#include <complex>
#include <functional>
#include <vector>
#include <tuple>

#include "array/array.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/prod.hpp"

#ifndef DEFFUNC
#define DEFFUNC(T) std::function<T(T)>
#endif

namespace gallite::fourier{

// using std::vector;

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>

int factorial_straight(int n);

unsigned int bitReverse(unsigned int x, int log2n);

// template <typename T, typename G>
// std::function<T(G)> constructExpPart(std::vector<std::function<T(G)>> intrinsic_coeffs,
//                                       T exponential, int power);

template <typename T, typename G>
std::vector<basisfunc::TermExpEvalPart<T, G>>
    constructExpPart(std::vector<std::tuple<std::vector<std::function<T(G)>>, T, int>> term_eval_components);

// std::function<T(G)> 

template <typename T>
array::Array<T> fftfreq(int n, T d);

template <typename T>
array::Array<T> fft(array::Array<T> f);

template <typename T>
array::Array<T> ifft(array::Array<T> padded_arr, int original_comp_count = 0);

template<class T>
void performFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, int log2n);

template<class T>
void performIFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, int log2n);

template <typename T>
array::Array<T> performFFT_req(array::Array<T> f, int n_freq, int s = 1);

template <typename T>
array::Array<T> performIFFT(array::Array<T> f, int n_freq, int s = 1);

template <typename T, typename G>
array::Array<T> fourierCoeffToIntegration(array::Array<T> fourier_coeffs, prod::Domain1D<G> domain);

template <typename T, typename G>
class CorrectedFourierSeries { // : basisfunc::BasisFunction
    public:
    int order;

    std::vector<basisfunc::Harmonic<T, G>> harmonic_terms; // why there is an issue?
    PARAMREF(T) A_n;

    std::vector<basisfunc::Monomial<T, G>> polynomial_terms;
    PARAMREF(T) a_n;

    std::vector<basisfunc::Monomial<T, G>> heaviside_terms;
    // array::Array<G*> discont_loc; // projected discontinuities location 
    PARAMREF(T) b_n;

    void setPolynomialComps(int order, prod::Domain1D<G> domain, bool include_heaviside,
                            std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                            std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {});

    std::tuple<int, int, int> comp_num;
    int var;

    CorrectedFourierSeries();

    CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           int fourier_trunk_num = 0, bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<G> freq, bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           array::Array<G> freq, bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<basisfunc::Harmonic<T, G>> harmonic_comp, //G domain_right = static_cast<G> (1.),
                           bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    int getParamCount() const;

    std::function<T(G)> createCallable(int d_ord) const;

    T operator()(G arg, int d_ord = 0) const;

    array::Array<T> operator()(array::Array<G> arg, int d_ord = 0) const;

    // array::Array<T> operator()(array::Array<std::complex<T>> arg) const;

    void setCoeffRef(PARAMREF(T)& parameters);

    std::tuple<std::function<T(G)>, T, int> getFactor(const int index, int diff_ord = 0) const;

    std::tuple<std::function<T(G)>, T, int> getHarmonicFactor(const int index, int diff_ord = 0) const;

    std::tuple<std::function<T(G)>, T, int> getPolynomialFactor(const int index, int diff_ord = 0) const;

    std::tuple<std::function<T(G)>, T, int> getHeavisideFactor(const int index, int diff_ord = 0) const;

    void logComponents() const;
};

// template <typename T, typename G>
// T term_deriv(vector<CorrectedFourierSeries<T, G>> terms, 
//              std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
//              T arg, int var, int param_idx);

} // namespace gallite::basisfun