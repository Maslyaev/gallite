#pragma once

#include <cstdlib>
#include <stdexcept>
#include <complex>
#include <functional>
#include <vector>
#include <tuple>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

# define PARAMREF(T) std::vector<std::reference_wrapper<T>>

namespace gallite::fourier{

int factorial_straight(int n);

template <typename T>
array::Array<std::complex<T>> fft(array::Array<T> f, int n_freq, int s = 1);

template <typename T>
array::Array<std::complex<T>> ifft(array::Array<std::complex<T>> f, int n_freq, int s);

template <typename T, typename G>
class CorrectedFourierSeries { // : basisfunc::BasisFunction
    int order;

    std::vector<basisfunc::Harmonic<T>> harmonic_terms;
    PARAMREF(T) A_n;

    std::vector<basisfunc::Monomial<T>> polynomial_terms;
    PARAMREF(T) a_n;

    std::vector<basisfunc::Monomial<T>> heaviside_terms;
    std::vector<G> discont_loc; // projected discontinuities location 
    PARAMREF(T) b_n;

    public:
    int comp_num;
    char var;

    CorrectedFourierSeries(){}

    CorrectedFourierSeries(char var, int order, std::vector<G> discont_loc, //std::vector<T>& grid, std::vector<T>& discont_idxs = {},
                           int fourier_trunk_num = 0,
                           std::vector<T> freq = {},
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp = {},
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {},
                           ); // = {}

    std::function<std::complex<T>(T)> create_callable() const;

    std::tuple<PARAMREF(T), std::vector<std::function<T(T)>>, std::vector<T>> split_exp() const;

    T operator()(T arg) const;

    // std::complex<T> operator()(std::complex<T> arg) const;

    array::Array<T> operator()(array::Array<T> arg) const;

    array::Array<T> operator()(array::Array<std::complex<T>> arg) const;

    // array::Array<T> grad(T arg);

    // array::Array<std::function<T(T)>> pgrad(T arg, bool full = false);

    // std::function<T(T)> pderiv(T arg, int param_idx);

    void set_coeffref(std::vector<PARAMREF(T)> parameters);

    std::tuple<std::vector<T>, std::vector<T>>    arg_diff_exp(int diff_order);

    std::tuple<std::vector<T>, std::vector<int>>  arg_diff_poly(int diff_order);

    std::tuple<std::vector<T>, int>               arg_diff_heaviside(int diff_order);
};

template <typename T, typename G>
T term_deriv(std::vector<CorrectedFourierSeries<T, G>> terms, 
                           std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
                           T arg, char var, int param_idx);

} // namespace gallite::basisfun