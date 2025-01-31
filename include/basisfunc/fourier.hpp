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
array::Array<std::complex<T>> fft(array::Array<T> f, int n_freq, int s = 1);

template <typename T>
array::Array<std::complex<T>> ifft(array::Array<std::complex<T>> f, int n_freq, int s);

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

    CorrectedFourierSeries(char var, int order, array::Array<G*> discont_loc, //std::vector<T>& grid, std::vector<T>& discont_idxs = {},
                           int fourier_trunk_num = 0,
                           std::vector<T> freq = {},
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp = {},
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
                           )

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