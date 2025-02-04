#pragma once

#include <cstdlib>
#include <stdexcept>
#include <complex>
#include <functional>
#include <vector>
#include <tuple>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

// #define PARAMREF(T) std::vector<std::reference_wrapper<T>> // Does T even work here?
#define COMPLEX_TO_COMPLEX_LAMBDA std::function<std::complex<double>(std::complex<double>)>

namespace gallite::fourier{

#define PARAMREF(T) array::Array<std::reference_wrapper<T>> // Does T even work here?

int factorial_straight(int n);

COMPLEX_TO_COMPLEX_LAMBDA constructEvalFunc(std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs,
                                            std::complex<double> exponential, int power);

template <typename T>
array::Array<T> fftfreq(int n, T d);

template <typename T>
array::Array<T> fft(array::Array<T> f);

template <typename T>
array::Array<T> ifft(array::Array<T> padded_arr, int original_comp_count = 0);

template <typename T>
array::Array<T> performFFT(array::Array<T> f, int n_freq, int s = 1);

template <typename T>
array::Array<T> performIFFT(array::Array<T> f, int n_freq, int s = 1);

template <typename T, typename G>
class CorrectedFourierSeries { // : basisfunc::BasisFunction
    int order;

    std::vector<basisfunc::Harmonic<T>> harmonic_terms; // why there is an issue?
    PARAMREF(T) A_n;

    std::vector<basisfunc::Monomial<T>> polynomial_terms;
    PARAMREF(T) a_n;

    std::vector<basisfunc::Monomial<T>> heaviside_terms;
    array::Array<G*> discont_loc; // projected discontinuities location 
    PARAMREF(T) b_n;

    public:
    std::tuple<int, int, int> comp_num;
    char var;

    CorrectedFourierSeries(){}

    CorrectedFourierSeries(char var, int order, prod::Domain1D domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           int fourier_trunk_num = 0, //G domain_right = static_cast<G> (1.),
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(char var, int order, prod::Domain1D domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<T> freq, //G domain_right = static_cast<G> (1.),
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(char var, int order, prod::Domain1D domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp, //G domain_right = static_cast<G> (1.),
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
                           );

    int getParamCount() const;

    std::function<std::complex<T>(T)> createCallable() const;

    // std::tuple<PARAMREF(T), std::vector<std::function<T(T)>>, std::vector<T>> split_exp() const;

    T operator()(T arg) const;

    // std::complex<T> operator()(std::complex<T> arg) const;

    array::Array<T> operator()(array::Array<T> arg) const;

    array::Array<T> operator()(array::Array<std::complex<T>> arg) const;

    // array::Array<T> grad(T arg);

    // array::Array<std::function<T(T)>> pgrad(T arg, bool full = false);

    // std::function<T(T)> pderiv(T arg, int param_idx);

    void setCoeffRef(PARAMREF(T) parameters);

    std::tuple<std::function<T(T)>, T, int> getFactor(int index, int diff_ord = 0);

    std::tuple<std::function<T(T)>, T, int> getHarmonicFactor(int index, int diff_ord = 0);

    std::tuple<std::function<T(T)>, T, int> getPolynomialFactor(int index, int diff_ord = 0);

    std::tuple<std::function<T(T)>, T, int> getHeavisideFactor(int index, int diff_ord = 0);

};

template <typename T, typename G>
T term_deriv(std::vector<CorrectedFourierSeries<T, G>> terms, 
                           std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
                           T arg, char var, int param_idx);

} // namespace gallite::basisfun