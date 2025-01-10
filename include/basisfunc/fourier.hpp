#pragma once

#include <cstdlib>
#include <stdexcept>
#include <complex>
#include <functional>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

# define PARAMREF(T) std::vector<std::reference_wrapper<std::complex<T>>>

namespace gallite::fourier{

int factorial_straight(int n);

template <typename T>
array::Array<std::complex<T>> fft(array::Array<T> f, int n_freq, int s = 1);

template <typename T>
array::Array<std::complex<T>> ifft(array::Array<std::complex<T>> f, int n_freq, int s);


template <typename T> 
class CorrectedFourierSeries{ //  : public BasisFunction 
    int order;

    std::vector<basisfunc::Harmonic<T>> harmonic_terms; // why there is an issue?
    std::vector<std::complex<T>> A_n;

    std::vector<basisfunc::Monomial<T>> polynomial_terms;
    std::vector<std::complex<T>> a_n;

    std::vector<basisfunc::Monomial<T>> heaviside_terms;
    std::vector<T> discont_loc; // projected discontinuities location
    std::vector<std::complex<T>> b_n;

    public:
    char var;

    CorrectedFourierSeries();

    CorrectedFourierSeries(char var, int order, std::vector<T> discont_loc, //std::vector<T>& grid, std::vector<T>& discont_idxs = {},
                           int fourier_trunk_num = 0,
                           std::vector<std::complex<T>> freq = {},                      
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp = {},
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {},
                           );

    std::function<std::complex<T>(T)> create_callable() const;

    std::complex<T> operator()(T arg) const;

    std::complex<T> operator()(std::complex<T> arg) const;

    array::Array<std::complex<T>> operator()(array::Array<T> arg) const;

    array::Array<std::complex<T>> operator()(array::Array<std::complex<T>> arg) const;

    array::Array<std::complex<T>> grad(T arg);

    array::Array<std::function<std::complex<T>(std::complex<T>)>> pgrad(T arg, bool full = false);

    std::function<std::complex<T>(std::complex<T>)> pderiv(T arg, int param_idx);

    void set_coeffref(std::vector<PARAMREF(T)> parameters);

    CorrectedFourierSeries<T> diff();
};

template <typename T>
std::complex<T> term_deriv(std::vector<CorrectedFourierSeries<T>> terms, 
                           std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
                           T arg, char var, int param_idx);

} // namespace gallite::basisfun