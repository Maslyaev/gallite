#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
#include <utility>
#include <numeric>
#include <type_traits>
#include <iostream>

#include "basisfunc/fourier.hpp"
#include "array/array.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/prod.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite::fourier{

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

#ifndef DEFFUNC
#define DEFFUNC(T) std::function<T(T)>
#endif

constexpr std::complex<double> I1(0., 1.);

// static const complexd I1()
template <typename T>
T getI1()
{
    return static_cast<T> (I1);
}

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

// static DEFFUNC SCOMPLEXIDENTITY = [](std::complex<double> arg){return arg;};

int factorial_straight(int n){ // Remove into some file for better code usability?
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    int res = 1; 
    for (int i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}

// TODO: template
template <typename T, typename G>
std::function<T(G)> constructEvalFunc(std::vector<std::function<T(G)>> intrinsic_coeffs,
                                      T exponential, int power)
{
    return std::function<T(G)> ([intrinsic_coeffs, exponential, power](G arg)
                       {
                        //    std::cout << " intrinsic_coeffs size in EvalFuncConstr " << intrinsic_coeffs.size() << '\n';                        
                           std::function<T(T, std::function<T(G)>)> 
                           accfunc = std::function<T(T, std::function<T(G)>)>([arg](T accval, std::function<T(G)> next_func)
                                                                              {return accval * next_func(arg);});
                           T coeff_val = std::accumulate(intrinsic_coeffs.begin(), intrinsic_coeffs.end(), T(1.), accfunc);
                        //    std::cout << " coeff_val " << coeff_val << '\n';
                           return coeff_val * std::exp(exponential * static_cast<T>(arg)) *
                                  static_cast<T>(std::pow(arg, power));
                       });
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
            components.at(i) = static_cast<T> (i) / d;

        for (int i = static_cast <int> (- n/2 - 1); i <= -1; i++)
            components.at(components.size() + i) = static_cast<T> (i) / d;
    }
    else
    {
        for (int i = 0; i <= (n-1)/2.; i++)
            components.at(i) = static_cast<T> (i) / d;

        for (int i = static_cast <int> (- (n - 1) / 2); i <= -1; i++)
            components.at(components.size() + i) = static_cast<T> (i) / d;
    }
    return components;
}


template <typename T>
array::Array<T> fft(array::Array<T> f){
    // zero-padding
    int padded_size = std::pow(2, std::ceil(std::log2(f.size())));
    array::Array<T> padded_arr = f;
    padded_arr.append(array::zeros<T>(padded_size - f.size())); // std::vector<int>{padded_size - f.size()}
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
array::Array<T> performFFT(array::Array<T> f, int n_freq, int s){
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
            T q = std::exp(getPI<T>() * getI1<T>() * static_cast<T>(-2. * k / n_freq)) //  static_cast<T>(n_freq)
                  * res.at(k+n_freq_half);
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
            T q = std::exp(T(2.) * T(k) * getPI<T>() * getI1<T>() / T(n_freq)) * res.at(k+n_freq_half);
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
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D<G> domain,
                                                     int fourier_trunk_num, //  = 0
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                     )
    : var(var), order(order)
    {
        // A_n.reserve(fourier_trunk_num);
        harmonic_terms.reserve(fourier_trunk_num);
        for (int idx = 0; idx < fourier_trunk_num; idx++)
        {
            harmonic_terms.push_back(basisfunc::Harmonic<T, G>( G(idx) / domain.right() )); // TODO: implement templated domain
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        // comp_num = {A_n.size(), a_n.size(), b_n.size()};
        comp_num = {fourier_trunk_num, order + 1, domain.discontinuities().size()};
    }


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D<G> domain,
                                                     std::vector<G> freq,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp, // = {}
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp   // = {}
                                                    )
    : var(var), order(order)
    {
        // A_n.reserve(freq.size());
        harmonic_terms.reserve(freq.size());
        for (auto const& frequency : freq)
        {
            harmonic_terms.push_back(basisfunc::Harmonic<T, G>(frequency));
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {freq.size(), order + 1, domain.discontinuities().size()};
    }

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D<G> domain,
                                                     array::Array<G> freq,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp, // = {}
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp   // = {}
                                                    )
    : var(var), order(order)
    {
        // A_n.reserve(freq.size());
        harmonic_terms.reserve(freq.size());
        for (auto const& frequency : freq)
        {
            harmonic_terms.push_back(basisfunc::Harmonic<T, G>(frequency));
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {freq.size(), order + 1, domain.discontinuities().size()};
    }


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(char var, int order, prod::Domain1D<G> domain,
                                                     std::vector<basisfunc::Harmonic<T, G>> harmonic_comp,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                     )
    : var(var), order(order)
    {
        // A_n.reserve(harmonic_comp.size());
        harmonic_terms.reserve(harmonic_comp.size());
        for (auto const& harmonic : harmonic_comp)
        {
            harmonic_terms.push_back(harmonic);
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {harmonic_comp.size(), order + 1, domain.discontinuities().size()};
    }

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setPolynomialComps(int order, prod::Domain1D<G> domain,
                                                      std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                      std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                      )
{
    // a_n.reserve(this->order + 1);
    if (polynomial_comp.empty())
    {
        polynomial_terms.reserve(this->order + 1);
        for (int idx = 0; idx < this->order + 1; idx++)
        {
            std::function<T(G)> polynomial_callable = [idx](G arg){return static_cast <T> (factorial_straight(idx + 1));};
            polynomial_terms.push_back(basisfunc::Monomial<T, G>(idx + 1, polynomial_callable)); // TODO: possible error, incorrect coeff!
        }
        polynomial_terms.shrink_to_fit();
    }
    else
    {
        if (polynomial_comp.size() != this->order + 1)
            throw std::invalid_argument("Mismatching series length and a number of passed polynomials");
        polynomial_terms = polynomial_comp;            
    }
    
    array::Array<G> discontiunities = domain.discontinuities();
    // b_n.reserve(discontiunities.size());
    heaviside_terms.reserve(discontiunities.size());

    if (heaviside_comp.empty())
    {
        for (int idx = 0; idx < discontiunities.size(); idx++)
        {
            std::function<G(G)> on_arg = std::function<G(G)>([loc = discontiunities.at(idx)](G arg){return arg - loc;});
            std::function<T(G)> 
            heaviside_callable = std::function<T(G)>([order, loc = discontiunities.at(idx)](G arg)
                                                     {return static_cast <T> (factorial_straight(order)) *
                                                     static_cast <T>(basisfunc::heaviside<G>(arg - loc));});

            heaviside_terms.push_back(basisfunc::Monomial<T, G>(idx + 1, heaviside_callable, on_arg));
        }
        heaviside_terms.shrink_to_fit();
    }
    else
    {
        if (discontiunities.size() != discontiunities.size())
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
std::function<T(G)> CorrectedFourierSeries<T, G>::createCallable() const 
{
    return std::function<T(G)>([this](G arg)
                               {
                                   T fourier_part = (static_cast <T> (0), static_cast <T> (0));
                                   for (int idx = 0; idx < this->A_n.size(); idx++)
                                       fourier_part += (this->A_n[idx]).get() * this->harmonic_terms[idx](arg);

                                   T polynomial_part = static_cast <T> (0);
                                   for (int idx = 0; idx < this->a_n.size(); idx++)
                                       polynomial_part += (this->a_n[idx]).get() * this->polynomial_terms[idx](arg);

                                   T discont_part = static_cast <T> (0);
                                   for (int idx = 0; idx < this->b_n.size(); idx++)
                                       discont_part += (b_n[idx]).get() * this->heaviside_terms[idx](arg);

                                   return fourier_part + polynomial_part + discont_part;
                                });
}

template <typename T, typename G>
T CorrectedFourierSeries<T, G>::operator()(G arg) const
{
    std::function<T(G)> callable_form = createCallable();
    return callable_form(arg);
}

template <typename T, typename G>
array::Array<T> CorrectedFourierSeries<T, G>::operator()(array::Array<G> arg) const
{
    std::function<T(G)> callable_form = createCallable();
    return array::apply<T, G>(arg, callable_form);
}

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setCoeffRef(PARAMREF(T)& parameters)
{
    if (parameters.size() != this->getParamCount())
        throw std::runtime_error("Incorrect number of passed parameters.");
        
    size_t const A_n_size = std::get<0>(comp_num);
    size_t const a_n_size = std::get<1>(comp_num);
    size_t const b_n_size = std::get<2>(comp_num);
    
    // Validate correctness of parameter setting
    A_n = std::vector<std::reference_wrapper<T>>(parameters.begin(), parameters.begin() + A_n_size);
    a_n = std::vector<std::reference_wrapper<T>>(parameters.begin() + A_n_size, parameters.begin() + A_n_size + a_n_size);
    b_n = std::vector<std::reference_wrapper<T>>(parameters.begin() + A_n_size + a_n_size, parameters.end());
}

template <typename T, typename G>
std::tuple<std::function<T(G)>, T, int> CorrectedFourierSeries<T, G>::getFactor(const int index, int diff_ord) const //  = 0
{
    if (index < A_n.size())
        return getHarmonicFactor(index, diff_ord);
    else if (index >= A_n.size() && index < A_n.size() + a_n.size())
        return getPolynomialFactor(index - A_n.size(), diff_ord);
    else if (index >= A_n.size() + a_n.size() && index < A_n.size() + a_n.size() + b_n.size())
        return getHeavisideFactor(index - A_n.size() - a_n.size(), diff_ord);
    else
    {
        std::cout << "Index is " << index << " out of " << A_n.size() + a_n.size() + b_n.size() << '\n'; 
        throw std::out_of_range("Incorrect parameter index: out of length of param vector");

    }
}

template <typename T, typename G>
std::tuple<std::function<T(G)>, T, int> CorrectedFourierSeries<T, G>::getHarmonicFactor(const int index, int diff_ord) const
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file
    if (diff_ord == 0)
        return std::make_tuple(harmonic_terms[index].intrinsic_coeff, harmonic_terms[index].exponent, 0);
    else
        return std::make_tuple(std::function<T(G)>([diff_ord, exp=harmonic_terms[index].exponent, 
                                                    coeff=harmonic_terms[index].intrinsic_coeff]
                                                   (G arg){return coeff(arg) * std::pow(exp, diff_ord);}),
                               harmonic_terms[index].exponent, 0);
}

template <typename T, typename G>
std::tuple<std::function<T(G)>, T, int> CorrectedFourierSeries<T, G>::getPolynomialFactor(const int index, int diff_ord) const
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file        
    if (diff_ord == 0)
        return std::make_tuple(polynomial_terms[index].intrinsic_coeff, 0, polynomial_terms[index].power);
    else
        if (polynomial_terms[index].power - diff_ord >= 0)
        {
            T deriv_power_factors = static_cast <T> (1.);
            for (int pow_idx = 0; pow_idx < diff_ord; pow_idx++)
                deriv_power_factors *= (polynomial_terms[index].power - pow_idx);
            return std::make_tuple([deriv_power_factors, coeff = polynomial_terms[index].intrinsic_coeff](G arg)
                                   {return deriv_power_factors * coeff(arg);},
                                   0, polynomial_terms[index].power - diff_ord);
        }
        else
            return std::make_tuple([](G arg){return static_cast <T> (0.);}, 0, 0);
}

template <typename T, typename G>
std::tuple<std::function<T(G)>, T, int> CorrectedFourierSeries<T, G>::getHeavisideFactor(const int index, int diff_ord) const
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file        
    if (diff_ord == 0)
        return std::make_tuple(heaviside_terms[index].intrinsic_coeff, 0, heaviside_terms[index].power);
    else
        if (heaviside_terms[index].power - diff_ord >= 0)
        {
            T deriv_power_factors = static_cast <T> (1.);
            for (int pow_idx = 0; pow_idx < diff_ord; pow_idx++)
                deriv_power_factors *= (heaviside_terms[index].power - pow_idx);
            return std::make_tuple([deriv_power_factors, coeff = heaviside_terms[index].intrinsic_coeff](G arg)
                                    {return deriv_power_factors * coeff(arg);},
                                    0, heaviside_terms[index].power - diff_ord);
        }
        else
            return std::make_tuple([](G arg){return static_cast <T> (0.);}, 0, 0);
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

// template <typename T, typename G>
// T term_deriv(std::vector<CorrectedFourierSeries<T, G>> terms, 
//             //  std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
//             PARAMREF(T) params,
//              T arg, char var, int param_idx)
// {
//     // TODO: Optimize calls of exponential due to higher cost of exp(a)*exp(b), than exp(a+b)
//     T val;
//     if (terms.size() == 2)    // T val = static_cast <T> (1.);
//     {
//         T deriv_val = static_cast <T> (0.);
//         for (int term_idx = 0; term_idx < terms.size(); term_idx++) // CorrectedFourierSeries<T>& term : terms
//         {
//             if (terms[term_idx].var != var)
//                 continue; 
//             terms.at(term_idx).setCoeffRef(params);
//             T term_deriv = terms.at(term_idx).pderiv(arg, param_idx);
//             for (int outer_idx = 0; outer_idx < terms.size(); outer_idx++)
//             {
//                 if (outer_idx == term_idx)
//                     continue;
                
//                 term_deriv *= terms.at(term_idx)(arg);
//             }
//             deriv_val += term_deriv;
//         }
//         return deriv_val;
//     }
// }

// Explicit instantiation

// getPI

template float getPI();

template double getPI();

template long double getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

// fftfreq

template array::Array<float> fftfreq(int n, float d);

template array::Array<double> fftfreq(int n, double d);

template array::Array<long double> fftfreq(int n, long double d);

template array::Array<complexf> fftfreq(int n, complexf d);

template array::Array<complexd> fftfreq(int n, complexd d);

template array::Array<complexdd> fftfreq(int n, complexdd d);

// constructEvalFunc

template std::function<float(float)> 
    constructEvalFunc<float, float>(std::vector<std::function<float(float)>> intrinsic_coeffs,
                                    float exponential, int power);

template std::function<complexf(float)> 
    constructEvalFunc<complexf, float>(std::vector<std::function<complexf(float)>> intrinsic_coeffs,
                                       complexf exponential, int power);

template std::function<complexf(complexf)> 
    constructEvalFunc<complexf, complexf>(std::vector<std::function<complexf(complexf)>> intrinsic_coeffs,
                                          complexf exponential, int power);                                       

template std::function<double(double)> 
    constructEvalFunc<double, double>(std::vector<std::function<double(double)>> intrinsic_coeffs,
                                      double exponential, int power);

template std::function<complexd(double)> 
    constructEvalFunc<complexd, double>(std::vector<std::function<complexd(double)>> intrinsic_coeffs,
                                        complexd exponential, int power);

template std::function<complexd(complexd)> 
    constructEvalFunc<complexd, complexd>(std::vector<std::function<complexd(complexd)>> intrinsic_coeffs,
                                          complexd exponential, int power);    

template std::function<long double(long double)> 
    constructEvalFunc<long double, long double>(std::vector<std::function<long double(long double)>> intrinsic_coeffs,
                                                long double exponential, int power);

template std::function<complexdd(long double)> 
    constructEvalFunc<complexdd, long double>(std::vector<std::function<complexdd(long double)>> intrinsic_coeffs,
                                              complexdd exponential, int power);

template std::function<complexdd(complexdd)> 
    constructEvalFunc<complexdd, complexdd>(std::vector<std::function<complexdd(complexdd)>> intrinsic_coeffs,
                                            complexdd exponential, int power);                                              

// // Fourier frequencies

// template array::Array<complexf> fftfreq<complexf>(int n, complexf d);

// template array::Array<complexd> fftfreq<complexd>(int n, complexd d);

// template array::Array<complexdd> fftfreq<complexdd>(int n, complexdd d);

// FFT interface

template array::Array<complexf> fft<complexf>(array::Array<complexf> f);

template array::Array<complexd> fft<complexd>(array::Array<complexd> f);

template array::Array<complexdd> fft<complexdd>(array::Array<complexdd> f);

// IFFT interface

template array::Array<complexf> ifft<complexf>(array::Array<complexf> padded_arr, int original_comp_count);

template array::Array<complexd> ifft<complexd>(array::Array<complexd> padded_arr, int original_comp_count);

template array::Array<complexdd> ifft<complexdd>(array::Array<complexdd> padded_arr, int original_comp_count);

// Main Fast Fourier Transform

template array::Array<complexf> performFFT<complexf>(array::Array<complexf> f, int n_freq, int s = 1);

template array::Array<complexd> performFFT<complexd>(array::Array<complexd> f, int n_freq, int s = 1);

template array::Array<complexdd> performFFT<complexdd>(array::Array<complexdd> f, int n_freq, int s = 1);

// Object explicit declarations

template class CorrectedFourierSeries<complexf, float>;

template class CorrectedFourierSeries<complexf, complexf>;

template class CorrectedFourierSeries<complexd, double>;

template class CorrectedFourierSeries<complexd, complexd>;

template class CorrectedFourierSeries<complexdd, long double>;

template class CorrectedFourierSeries<complexdd, complexdd>;

// Term deriv function

// template float term_deriv<float, float>(std::vector<CorrectedFourierSeries<float, float>> terms, 
//                                            std::tuple<PARAMREF(float), PARAMREF(float), PARAMREF(float)> params,
//                                            float arg, char var, int param_idx);

// template double term_deriv<double, double>(std::vector<CorrectedFourierSeries<double, double>> terms, 
//                                      std::tuple<PARAMREF(double), PARAMREF(double), PARAMREF(double)> params,
//                                      double arg, char var, int param_idx);

// template long double term_deriv<long double, long double>(std::vector<CorrectedFourierSeries<long double, long double>> terms,
//                                                     std::tuple<PARAMREF(long double), PARAMREF(long double), 
//                                                                PARAMREF(long double)> params,
//                                                     long double arg, char var, int param_idx);

// template complexf term_deriv<complexf, float>(std::vector<CorrectedFourierSeries<complexf, float>> terms, 
//                                               PARAMREF(complexf) params,
//                                               complexf arg, char var, int param_idx);

// template complexf term_deriv<complexf, complexf>(std::vector<CorrectedFourierSeries<complexf, complexf>> terms, 
//                                                  PARAMREF(complexf) params,
//                                                  complexf arg, char var, int param_idx);

// template complexd term_deriv<complexd, double>(std::vector<CorrectedFourierSeries<complexd, double>> terms, 
//                                                PARAMREF(complexd) params,
//                                                complexd arg, char var, int param_idx);

// template complexd term_deriv<complexd, complexd>(std::vector<CorrectedFourierSeries<complexd, complexd>> terms, 
//                                                  PARAMREF(complexd) params,
//                                                  complexd arg, char var, int param_idx);

// template complexdd term_deriv<complexdd, long double>(std::vector<CorrectedFourierSeries<complexdd, long double>> terms, 
//                                                       PARAMREF(complexdd) params,
//                                                       complexdd arg, char var, int param_idx);

// template complexdd term_deriv<complexdd, complexdd>(std::vector<CorrectedFourierSeries<complexdd, complexdd>> terms, 
//                                                     PARAMREF(complexdd) params,
//                                                     complexdd arg, char var, int param_idx);


} // namespace gallite::basisfunc