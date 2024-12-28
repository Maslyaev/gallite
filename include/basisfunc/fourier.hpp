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
class CorrectedFourierSeries : public BasisFunction {
    int order;
    int dim;

    public:
    CorrectedFourierSeries(int order, std::vector<T>& grid, std::vector<T>& discont_idxs,
                           int fourier_trunk_num = 0,
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp = {},
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {},
                           );
    //     :order{order}, dim{dim}{ // add domain definition?
    // }

    std::function<std::complex<T>(T)> create_callable() const;

    std::complex<T> get_multipliers(std::complex<T> arg, int idx) const;

    std::complex<T> operator()(T arg) const;

    array::Array<std::complex<T>> operator()(array::Array<T> arg) const;

    array::Array<std::complex<T>> grad(T arg);

    array::Array<std::function<std::complex<T>(std::complex<T>)>> pgrad(T arg, bool full = false);

    CorrectedFourierSeries<T> operator+(CorrectedFourierSeries<T>& other);
};

template <typename T>
std::complex<T> term_deriv(std::vector<CorrectedFourierSeries<T>> terms, 
                           std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
                           T arg, char var, int param_idx);

} // namespace gallite::basisfun