#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
#include <utility>
#include <numeric> 

#include "basisfunc/fourier.hpp"
#include "array/array.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/prod.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexl
#define complexl std::complex<long>
#endif

#ifndef complexll
#define complexll std::complex<long long>
#endif

namespace gallite::fourier{

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#define COMPLEX_TO_COMPLEX_LAMBDA std::function<std::complex<double>(std::complex<double>)>

constexpr std::complex<double> I1(0., 1.);

constexpr long long PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

// static COMPLEX_TO_COMPLEX_LAMBDA SCOMPLEXIDENTITY = [](std::complex<double> arg){return arg;};

int factorial_straight(int n){ // Remove into some file for better code usability?
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    int res = 1; 
    for (int i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}

COMPLEX_TO_COMPLEX_LAMBDA constructEvalFunc(std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs,
                                            std::complex<double> exponential, int power)
{
    return [intrinsic_coeffs, exponential, power](std::complex<double> arg)
            {
                std::function<std::complex<double>(std::complex<double>, COMPLEX_TO_COMPLEX_LAMBDA)> 
                        accfunc = [arg](std::complex<double> accval, COMPLEX_TO_COMPLEX_LAMBDA next_func)
                                {return accval * next_func(arg);};
                std::complex<double> coeff_val = std::accumulate(intrinsic_coeffs.begin(), intrinsic_coeffs.end(),
                                                                 std::complex(1., 0.), accfunc);
                return coeff_val * std::exp(exponential * arg) * std::pow(arg, power);
            };
}

// Add parent abstract class of basis functions

// Implement generalized FFT algorithms for n-point evaluation (e.g. Rader)


template <typename T>
array::Array<T> fftfreq(int n, T d)
{
    array::Array<T> components(n);
    d = d * static_cast <T> (n);
    if (n % 2 == 0)
    {
        for (int i = 0; i < n/2 - 1; i++)
            components.at(i) = i / d;

        for (int i = static_cast <int> (- n/2 - 1); i <= -1; i++)
            components.at(components.size() + i) = i / d;
    }
    else
    {
        for (int i = 0; i <= (n-1)/2.; i++)
            components.at(i) = i / d;

        for (int i = static_cast <int> (- (n - 1) / 2); i <= -1; i++)
            components.at(components.size() + i) = i / d;
    }
    return components;
}


template <typename T>
array::Array<T> fft(array::Array<T> f){
    // zero-padding
    int padded_size = std::pow(2, std::ceil(std::log2(f.size())));
    array::Array<T> padded_arr = f;
    padded_arr.append(array::zeros(padded_size - f.size())); // std::vector<int>{padded_size - f.size()}
    return performFFT(padded_arr, padded_arr.size());
}

template <typename T>
array::Array<T> ifft(array::Array<T> padded_arr, int original_comp_count){ // = 0
    if (original_comp_count == 0)
        original_comp_count = padded_arr.size();
    array::Array<T> res = performIFFT(padded_arr, padded_arr.size());
    return res.get_slice(std::make_tuple(0, original_comp_count, 1));
}

template <typename T>
array::Array<T> performFFT(array::Array<T> f, int n_freq, int s){ //  = 1
    //simple fft implementation, TODO: improve by bitwise permutation addition, validate with some edge cases
    if(n_freq == 1)
    {
        array::Array<T> res(1);
        res.at(0)= f.at(0);
        return res;
    }
    else
    {
        int n_freq_half = static_cast <int> (n_freq/2.);
        array::Array<T> res(n_freq);

        array::Array<T> fftres = performFFT(f, n_freq_half, 2*s);
        res.set_slice(std::make_tuple(0, n_freq_half, 1), fftres);
        
        fftres = performFFT(f.get_slice(std::make_tuple(s, f.size(), 1)), n_freq_half, 2*s);
        res.set_slice(std::make_tuple(n_freq_half, n_freq, 1), fftres);

        for (int k = 0; k < n_freq_half; k++)
        {
            T p = res.at(k);
            T q = std::exp(T(-2.) * k * getPI<T>() * I1 / static_cast<std::complex<double>>(n_freq)) * res.at(k+n_freq_half); 
            // Rewrite use of pre-computed basis funcs
            res.at(k) = q + p;
            res.at(k + n_freq_half) = p - q;
        }
        return res;        
    }
}

template <typename T>
array::Array<T> performIFFT(array::Array<T> f, int n_freq, int s){ //  = 1
    //simple ifft implementation, TODO: improve by bitwise permutation addition, validate with some edge cases 
    if(n_freq == 1)
    {
        array::Array<T> res(1);
        res.at(0)= f.at(0);
        return res;
    }
    else
    {
        int n_freq_half = static_cast <int> (n_freq/2.);
        array::Array<T> res(n_freq);

        array::Array<T> ifftres = performIFFT(f, n_freq_half, 2*s);
        res.set_slice(std::make_tuple(0, n_freq_half, 1), ifftres);
        
        ifftres = performIFFT(f.get_slice(std::make_tuple(s, f.size(), 1)), n_freq_half, 2*s);
        res.set_slice(std::make_tuple(n_freq_half, n_freq, 1), ifftres);

        for (int k = 0; k < n_freq_half; k++)
        {
            T p = res.at(k);
            T q = std::exp(T(2.) * k * getPI<T>() * I1 / static_cast<std::complex<double>>(n_freq)) * res.at(k+n_freq_half);
            res.at(k) = q + p;
            res.at(k + n_freq_half) = p - q;
        }

        if (s == 1)
            res = res / static_cast <T> (res.size());

        return res;
    }
}

// template class CorrectedFourierSeries<std::complex<double>, double>;

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(){}

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D domain,
                                                     int fourier_trunk_num, //  = 0
                                                     std::vector<basisfunc::Monomial<T>> polynomial_comp, //  = {}
                                                     std::vector<basisfunc::Monomial<T>> heaviside_comp // = {}
                                                     )
    : var(var), order(order)
    {
        A_n.reserve(fourier_trunk_num);
        harmonic_terms.reserve(fourier_trunk_num);
        for (int idx = 0; idx < fourier_trunk_num; idx++)
        {
            harmonic_terms.push_back(basisfunc::Harmonic<T>(1.* idx / domain.right()));
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {A_n.size(), a_n.size(), b_n.size()};
    }


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D domain,
                           std::vector<T> freq,
                           std::vector<basisfunc::Monomial<T>> polynomial_comp, // = {}
                           std::vector<basisfunc::Monomial<T>> heaviside_comp   // = {}
                           )
    : var(var), order(order) //, discont_loc(discont_loc)
    {
        A_n.reserve(freq.size());
        harmonic_terms.reserve(freq.size());
        for (auto const& frequency : freq)
        {
            harmonic_terms.push_back(basisfunc::Harmonic<T>(frequency));
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {A_n.size(), a_n.size(), b_n.size()};
    }

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D domain,
                                                     std::vector<basisfunc::Harmonic<T>> harmonic_comp,
                                                     std::vector<basisfunc::Monomial<T>> polynomial_comp, //  = {}
                                                     std::vector<basisfunc::Monomial<T>> heaviside_comp   // = {}
                                                     )
    : var(var), order(order) //, discont_loc(discont_loc)
    {
        A_n.reserve(harmonic_comp.size());
        harmonic_terms.reserve(harmonic_comp.size());
        for (auto const& harmonic : harmonic_comp)
        {
            harmonic_terms.push_back(harmonic);
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {A_n.size(), a_n.size(), b_n.size()};
    }

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setPolynomialComps(int order, prod::Domain1D domain,
                                                      std::vector<basisfunc::Monomial<T>> polynomial_comp, // = {}
                                                      std::vector<basisfunc::Monomial<T>> heaviside_comp   // = {}
                                                      )
{
    a_n.reserve(this.order + 1);
    if (polynomial_comp.empty()){
        polynomial_terms.reserve(this.order + 1);
        for (int idx = 0; idx < this.order + 1; idx++)
        {
            std::function<T(T)> polynomial_callable = [idx](T arg){return static_cast <T> (factorial_straight(idx + 1));};
            polynomial_terms.push_back(basisfunc::Monomial<T>(idx + 1, polynomial_callable));
        }
        polynomial_terms.shrink_to_fit();
    }
    else
    {
        if (polynomial_comp.size() != this.order + 1)
            throw std::invalid_argument("Mismatching series length and a number of passed polynomials");
        polynomial_terms = polynomial_comp;            
    }
    
    b_n.reserve(discont_loc.size());
    heaviside_terms.reserve(discont_loc.size());

    if (heaviside_comp.empty())
    {
        for (int idx = 0; idx < discont_loc.size(); idx++)
        {
            std::function<T(T)> on_arg = [loc = discont_loc[idx]](T arg){return arg - loc;};
            std::function<T(T)> heaviside_callable = [order, loc = discont_loc[idx]](T arg)
                                                     {return static_cast <T> (factorial_straight(order)) *
                                                      basisfunc::heaviside(arg - loc);};

            heaviside_terms.push_back(basisfunc::Monomial<T>(idx + 1, heaviside_callable, on_arg));
        }
        heaviside_terms.shrink_to_fit();
    }
    else
    {
        if (heaviside_comp.size() != discont_loc.size())
            throw std::invalid_argument("Mismatching series length and a number of passed harmonics");
        heaviside_terms = heaviside_comp;
    }
}

template <typename T, typename G>
int CorrectedFourierSeries<T, G>::getParamCount() const
{
    return std::get<0>(comp_num) + std::get<1>(comp_num) + std::get<2>(comp_num);
}

template <typename T, typename G>
std::function<T(T)> CorrectedFourierSeries<T, G>::createCallable() const 
{
    return [this](T arg){
                            T fourier_part = (static_cast <T> (0), static_cast <T> (0));
                            for (int idx = 0; idx < this->A_n.size(); idx++)
                                fourier_part += this->A_n[idx] * this->harmonic_terms[idx](arg);

                            T polynomial_part = static_cast <T> (0);
                            for (int idx = 0; idx < this->a_n.size(); idx++)
                                polynomial_part += this->a_n[idx] * this->polynomial_terms[idx](arg);

                            T discont_part = static_cast <T> (0);
                            for (int idx = 0; idx < this->b_n.size(); idx++)
                                discont_part += b_n[idx] * this->heaviside_terms[idx](arg);

                            return fourier_part + polynomial_part + discont_part;
                        };
}

template <typename T, typename G>
T CorrectedFourierSeries<T, G>::operator()(T arg) const
{
    std::function<T(T)> callable_form = createCallable();
    return callable_form(arg);
}

template <typename T, typename G>
array::Array<T> CorrectedFourierSeries<T, G>::operator()(array::Array<T> arg) const
{
    std::function<T(T)> callable_form = createCallable();
    return arg.apply(callable_form);
}

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setCoeffRef(PARAMREF(T)& parameters) // validate if references are neccessary PARAMREF(T) A_n, PARAMREF(T) a_n, PARAMREF(T) b_n
{
    size_t const A_n_size = A_n.size();
    size_t const a_n_size = a_n.size();
    size_t const b_n_size = b_n.size();
    
    // Validate correctness of parameter setting
    A_n(parameters.begin(), parameters.begin() + A_n_size);
    a_n(parameters.begin() + A_n_size, parameters.begin() + A_n_size + a_n_size);
    b_n(parameters.begin() + A_n_size + a_n_size, parameters.end());
}

template <typename T, typename G>
std::tuple<std::function<T(T)>, T, int> CorrectedFourierSeries<T, G>::getFactor(const int index, int diff_ord) const //  = 0
{
    if (index < A_n.size())
        return getHarmonicFactor(index, diff_ord);
    else if (index >= A_n.size() && index < A_n.size() + a_n.size())
        return getPolynomialFactor(index - A_n.size(), diff_ord);
    else if (index >= A_n.size() + a_n.size() && index < A_n.size() + a_n.size() + b_n.size())
        return getHeavisideFactor(index - A_n.size() - a_n.size(), diff_ord);
    else
        throw std::out_of_range("Incorrect parameter index: out of length of param vector");
}

template <typename T, typename G>
std::tuple<std::function<T(T)>, T, int> CorrectedFourierSeries<T, G>::getHarmonicFactor(const int index, int diff_ord) const //  = 0
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file
    if (diff_ord == 0)
        return std::make_tuple(harmonic_terms[index].intrinsic_coeff, harmonic_terms[index].exponent, 0); // [](T arg){return static_cast<T> (1.)}
    else
        return std::make_tuple([diff_ord, exp=harmonic_terms[index].exponent, coeff=harmonic_terms[index].intrinsic_coeff]
                                (T arg){return coeff(arg) * std::pow(exp, diff_ord);},
                                harmonic_terms[index].exponent, 0);
}

template <typename T, typename G>
std::tuple<std::function<T(T)>, T, int> CorrectedFourierSeries<T, G>::getPolynomialFactor(const int index, int diff_ord) const // = 0
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file        
    if (diff_ord == 0)
        return std::make_tuple(polynomial_terms[index].intrinsic_coeff, 0, polynomial_terms[index].power); // If need be, modify to include intrinsic coeff
    else
        if (polynomial_terms[index].power - diff_ord >= 0)
        {
            T deriv_power_factors = static_cast <T> (1.);
            for (int pow_idx = 0; pow_idx < diff_ord; pow_idx++)
                deriv_power_factors *= (polynomial_terms[index].power - pow_idx);
            return std::make_tuple([deriv_power_factors, coeff = polynomial_terms[index].intrinsic_coeff](T arg)
                                    {return deriv_power_factors * coeff(arg);},
                                    0, polynomial_terms[index].power - diff_ord);
        }
        else
            return std::make_tuple([](T arg){return static_cast <T> (0.);}, 0, 0);
}

template <typename T, typename G>
std::tuple<std::function<T(T)>, T, int> CorrectedFourierSeries<T, G>::getHeavisideFactor(const int index, int diff_ord) const //  = 0
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file        
    if (diff_ord == 0)
        return std::make_tuple(heaviside_terms[index].intrinsic_coeff, 0, heaviside_terms[index].power); // If need be, modify to include intrinsic coeff
    else
        if (heaviside_terms[index].power - diff_ord >= 0)
        {
            T deriv_power_factors = static_cast <T> (1.);
            for (int pow_idx = 0; pow_idx < diff_ord; pow_idx++)
                deriv_power_factors *= (heaviside_terms[index].power - pow_idx);
            return std::make_tuple([deriv_power_factors, coeff = heaviside_terms[index].intrinsic_coeff](T arg)
                                    {return deriv_power_factors * coeff(arg);},
                                    0, heaviside_terms[index].power - diff_ord);
        }
        else
            return std::make_tuple([](T arg){return static_cast <T> (0.);}, 0, 0);
}

template <typename T, typename G>
T eval_term(std::vector<CorrectedFourierSeries<T, G>> terms, 
            std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params, T arg)
{
    T val = static_cast <T> (1.);
    for (CorrectedFourierSeries<T, G> const& term : terms)
    {
        term.coeffref(std::get<0>(params), std::get<1>(params), std::get<2>(params));
        val *= term(arg);
    }
    return val;
}

template <typename T, typename G>
T term_deriv(std::vector<CorrectedFourierSeries<T, G>> terms, 
             std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
             T arg, char var, int param_idx)
{
    // TODO: Optimize calls of exponential due to higher cost of exp(a)*exp(b), than exp(a+b)
    T val;
    if (terms.size() == 2)    // T val = static_cast <T> (1.);
    {
        T deriv_val = static_cast <T> (0.);
        for (int term_idx = 0; term_idx < terms.size(); term_idx++) // CorrectedFourierSeries<T>& term : terms
        {
            if (terms[term_idx].var != var)
                continue; 
            terms.at(term_idx).setCoeffRef(params);
            T term_deriv = terms.at(term_idx).pderiv(arg, param_idx);
            for (int outer_idx = 0; outer_idx < terms.size(); outer_idx++)
            {
                if (outer_idx == term_idx)
                    continue;
                
                term_deriv *= terms.at(term_idx)(arg);
            }
            deriv_val += term_deriv;
        }
        return deriv_val;
    }
}

// Explicit declarations

// getPI

template double getPI();

template long getPI();

template long long getPI();

template complexd getPI();

template complexl getPI();

template complexll getPI();


// Fourier frequencies

template array::Array<double> fftfreq<double>(int n, double d);

template array::Array<long> fftfreq<long>(int n, long d);

template array::Array<long long> fftfreq<long long>(int n, long long d);

template array::Array<complexd> fftfreq<complexd>(int n, complexd d);

template array::Array<complexl> fftfreq<complexl>(int n, complexl d);

template array::Array<complexll> fftfreq<complexll>(int n, complexll d);

// FFT interface

template array::Array<double> fft<double>(array::Array<double> f);

template array::Array<long> fft<long>(array::Array<long> f);

template array::Array<long long> fft<long long>(array::Array<long long> f);

template array::Array<complexd> fft<complexd>(array::Array<complexd> f);

template array::Array<complexl> fft<complexl>(array::Array<complexl> f);

template array::Array<complexll> fft<complexll>(array::Array<complexll> f);

// IFFT interface

template array::Array<double> ifft<double>(array::Array<double> padded_arr, int original_comp_count);

template array::Array<long> ifft<long>(array::Array<long> padded_arr, int original_comp_count);

template array::Array<long long> ifft<long long>(array::Array<long long> padded_arr, int original_comp_count);

template array::Array<complexd> ifft<complexd>(array::Array<complexd> padded_arr, int original_comp_count);

template array::Array<complexl> ifft<complexl>(array::Array<complexl> padded_arr, int original_comp_count);

template array::Array<complexll> ifft<complexll>(array::Array<complexll> padded_arr, int original_comp_count);

// Main Fast Fourier Transform

template array::Array<double> performFFT<double>(array::Array<double> f, int n_freq, int s = 1);

template array::Array<long> performFFT<long>(array::Array<long> f, int n_freq, int s = 1);

template array::Array<long long> performFFT<long long>(array::Array<long long> f, int n_freq, int s = 1);

template array::Array<complexd> performFFT<complexd>(array::Array<complexd> f, int n_freq, int s = 1);

template array::Array<complexl> performFFT<complexl>(array::Array<complexl> f, int n_freq, int s = 1);

template array::Array<complexll> performFFT<complexll>(array::Array<complexll> f, int n_freq, int s = 1);

// Object explicit declarations

template class CorrectedFourierSeries<double, double>;

template class CorrectedFourierSeries<long, long>;

template class CorrectedFourierSeries<long long, long long>;

template class CorrectedFourierSeries<complexd, double>;

template class CorrectedFourierSeries<complexd, complexd>;

template class CorrectedFourierSeries<complexl, long>;

template class CorrectedFourierSeries<complexl, complexl>;

template class CorrectedFourierSeries<complexll, long long>;

template class CorrectedFourierSeries<complexll, complexll>;

// Term deriv function

template double term_deriv<double, double>(std::vector<CorrectedFourierSeries<double, double>> terms, 
                                           std::tuple<PARAMREF(double), PARAMREF(double), PARAMREF(double)> params,
                                           double arg, char var, int param_idx);

template long term_deriv<long, long>(std::vector<CorrectedFourierSeries<long, long>> terms, 
                                     std::tuple<PARAMREF(long), PARAMREF(long), PARAMREF(long)> params,
                                     long arg, char var, int param_idx);

template long long term_deriv<long long, long long>(std::vector<CorrectedFourierSeries<long long, long long>> terms,
                                                    std::tuple<PARAMREF(long long), PARAMREF(long long), 
                                                               PARAMREF(long long)> params,
                                                    long long arg, char var, int param_idx);

template complexd term_deriv<complexd, double>(std::vector<CorrectedFourierSeries<complexd, double>> terms, 
                                               std::tuple<PARAMREF(complexd), PARAMREF(complexd), PARAMREF(complexd)> params,
                                               complexd arg, char var, int param_idx);

template complexd term_deriv<complexd, complexd>(std::vector<CorrectedFourierSeries<complexd, complexd>> terms, 
                                                 std::tuple<PARAMREF(complexd), PARAMREF(complexd), PARAMREF(complexd)> params,
                                                 complexd arg, char var, int param_idx);

template complexl term_deriv<complexl, long>(std::vector<CorrectedFourierSeries<complexl, long>> terms, 
                                             std::tuple<PARAMREF(complexl), PARAMREF(complexl), PARAMREF(complexl)> params,
                                             complexl arg, char var, int param_idx);

template complexl term_deriv<complexl, complexl>(std::vector<CorrectedFourierSeries<complexl, complexl>> terms, 
                                                 std::tuple<PARAMREF(complexl), PARAMREF(complexl), PARAMREF(complexl)> params,
                                                 complexl arg, char var, int param_idx);

template complexll term_deriv<complexll, long long>(std::vector<CorrectedFourierSeries<complexll, long long>> terms, 
                                                    std::tuple<PARAMREF(complexll), PARAMREF(complexll), 
                                                               PARAMREF(complexll)> params,
                                                    complexll arg, char var, int param_idx);

template complexll term_deriv<complexll, complexll>(std::vector<CorrectedFourierSeries<complexll, complexll>> terms, 
                                                    std::tuple<PARAMREF(complexll), PARAMREF(complexll), 
                                                               PARAMREF(complexll)> params,
                                                    complexll arg, char var, int param_idx);


} // namespace gallite::basisfunc