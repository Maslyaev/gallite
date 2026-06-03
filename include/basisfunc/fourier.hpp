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

typedef unsigned int uint;
typedef long unsigned int luint;

namespace gallite::fourier{

// using std::vector;

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>

uint factorialStraight(uint n);

uint bitReverse(uint x, uint log2n);

template <typename T, typename G>
std::vector<basisfunc::TermExpEvalPart<T, G>>
    constructExpPart(std::vector<std::tuple<std::vector<std::function<T(G)>>, T, uint>> term_eval_components);

template <typename T>
array::Array<T> fftfreq(luint n, T d);

template <typename T>
array::Array<T> fft(const array::Array<T>& f);

template <typename T>
array::Array<T> ifft(const array::Array<T>& padded_arr, luint original_comp_count = 0);

template<class T>
void performFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, uint log2n);

template<class T>
void performIFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, uint log2n);

template <typename T>
array::Array<T> performFFT_req(array::Array<T> f, luint n_freq, luint s = 1);

template <typename T>
array::Array<T> performIFFT(array::Array<T> f, luint n_freq, luint s = 1);

template <typename T, typename G>
array::Array<T> fourierCoeffToIntegration(array::Array<T> fourier_coeffs, const prod::Domain1D<G>& domain);

template <typename T, typename G>
class CorrectedFourierSeries {
    public:
    uint var;
    uint order; // "long" int taken to account for vector.size method!

    std::vector<basisfunc::Harmonic<T, G>> harmonic_terms; // why there is an issue?
    PARAMREF(T) A_n;

    std::vector<basisfunc::Monomial<T, G>> polynomial_terms;
    PARAMREF(T) a_n;

    std::vector<basisfunc::Monomial<T, G>> heaviside_terms;
    
    // array::Array<G*> discont_loc; // projected discontinuities location 
    PARAMREF(T) b_n;

    void setPolynomialComps(uint order, const prod::Domain1D<G>& domain, bool include_heaviside,
                            std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                            std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {});

    std::tuple<luint, luint, luint> comp_num;

    // public:
    CorrectedFourierSeries();

    CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
                           luint fourier_trunk_num = 0, bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
                           std::vector<G> freq, bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
                           array::Array<G> freq, bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
                           std::vector<basisfunc::Harmonic<T, G>> harmonic_comp,
                           bool include_heaviside = true,
                           std::vector<basisfunc::Monomial<T, G>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T, G>> heaviside_comp = {}
                           );

    luint getParamCount() const;

    luint nfreq() const;

    std::tuple<luint, luint, luint> getSplitParamCount() const; 

    std::function<T(G)> createCallable(uint d_ord) const;

    std::function<T(G)> createFourierCallable(uint d_ord) const;

    std::function<T(G)> createPolyCallable(uint d_ord) const;

    T operator()(G arg, uint d_ord = 0) const;

    T callFourierPart(G arg, uint d_ord = 0) const;

    T callPolyPart(G arg, uint d_ord = 0) const;

    array::Array<T> operator()(array::Array<G> arg, uint d_ord = 0) const;

    array::Array<T> callFourierPart(array::Array<G> arg, uint d_ord = 0) const;

    array::Array<T> callPolyPart(array::Array<G> arg, uint d_ord = 0) const;

    // array::Array<T> operator()(array::Array<std::complex<T>> arg) const;

    void setCoeffRef(PARAMREF(T)& parameters);

    std::tuple<std::function<T(G)>, T, uint> getFactor(luint index, uint diff_ord = 0) const;

    std::tuple<std::function<T(G)>, T, uint> getHarmonicFactor(luint index, uint diff_ord = 0) const;

    std::tuple<std::function<T(G)>, T, uint> getPolynomialFactor(luint index, uint diff_ord = 0) const;

    std::tuple<std::function<T(G)>, T, uint> getHeavisideFactor(luint index, uint diff_ord = 0) const;

    void logComponents() const;

    std::pair<std::vector<T>, std::vector<T>> compareWithOtherCFS(const CorrectedFourierSeries<T, G>& other) const;
};

// template <typename T, typename G>
// T term_deriv(vector<CorrectedFourierSeries<T, G>> terms, 
//              std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
//              T arg, int var, int param_idx);

} // namespace gallite::basisfun