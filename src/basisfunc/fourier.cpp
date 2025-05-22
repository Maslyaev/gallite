#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
#include <utility>
#include <numeric>
#include <type_traits>
#include <iostream>
#include <map>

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

// bitReverse approach taken from www.sanfoundry.com/
unsigned int bitReverse(unsigned int x, int log2n)
{
    int n = 0;
    // int mask = 0x1;
    for (int i = 0; i < log2n; i++)
    {
        n <<= 1;
        n |= (x & 1);
        x >>= 1;
    }
    return n;
}

// TODO: implement library of exponentials 
// static std::map<int, double> exponentials;

template<class T>
void performFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, int log2n)
{
    // typedef typename iterator_traits<iter_t>::value_type T;
    const T J(0, 1);
    int n = 1 << log2n;
    for (unsigned int i = 0; i < n; ++i)
    {
        b.at(bitReverse(i, log2n)) = a.at(i);
    }

    for (int s = 1; s <= log2n; ++s)
    {
        int m = 1 << s;
        int m2 = m >> 1;

        T w(1, 0), wm(exp(-J * (getPI<T>() / T(m2))));
        // if (exponentials.count(m2))
        // {
        //     wm = exponentials.at(m2);
        // }
        // else
        // {
        //     wm = exp(-J * (getPI<T>() / T(m2)));
        //     exponentials.emplace(std::make_pair(m2, wm));
        // }
        for (int j = 0; j < m2; ++j)
        {
            T t, u; int k;
            #pragma omp parallel for shared(w, b, n, m, m2) private(k, t, u)
            for (k = j; k < n; k += m)
            {
                t = w * b.at(k + m2);
                u = b.at(k);

                b.at(k) = u + t;
                b.at(k + m2) = u - t;
            }

            w *= wm;
        }
    }
}

template<class T>
void performIFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, int log2n)
{
    // typedef typename iterator_traits<iter_t>::value_type T;
    const T J(0, 1);
    int n = 1 << log2n;
    for (unsigned int i = 0; i < n; ++i)
    {
        b.at(bitReverse(i, log2n)) = a.at(i);
    }

    for (int s = 1; s <= log2n; ++s)
    {
        int m = 1 << s;
        int m2 = m >> 1;

        T w(1, 0);
        T wm = exp(J * (getPI<T>() / T(m2)));
        for (int j = 0; j < m2; ++j)
        {
            #pragma omp parallel for
            for (int k = j; k < n; k += m)
            {
                T t = w * b.at(k + m2);
                T u = b.at(k);

                b.at(k) = u + t;
                b.at(k + m2) = u - t;
            }

            w *= wm;
        }
    }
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

// TODO: investigate unnecessary & redundant function constructions 
template <typename T, typename G>
std::function<T(G)> constructEvalFunc(std::vector<std::function<T(G)>> intrinsic_coeffs,
                                      T exponential, int power)
{
    return std::function<T(G)> ([intrinsic_coeffs, exponential, power](G arg)
                       {
                            std::function<T(T, std::function<T(G)>)> 
                                accfunc = std::function<T(T, std::function<T(G)>)>([arg](T accval,
                                                                                         std::function<T(G)> next_func)
                                                                                   {return accval * next_func(arg);});

                            T coeff_val = std::accumulate(intrinsic_coeffs.begin(), intrinsic_coeffs.end(), T(1.), accfunc);
                            return coeff_val * std::exp(exponential * static_cast<T>(arg)) *
                                   static_cast<T>(std::pow(arg, power));
                       });
}

template <typename T, typename G>
std::function<T(G)> constructEvalFunc(std::vector<std::tuple<std::vector<std::function<T(G)>>, T, int>> term_eval_components)
{
    return std::function<T(G)> ([term_eval_components](G arg)
                {
                    T sum_val(0.);
                    for (std::tuple<std::vector<std::function<T(G)>>, T, int> const term_eval_comp : term_eval_components)
                    {
                        sum_val += constructEvalFunc(std::get<0>(term_eval_comp),
                                                     std::get<1>(term_eval_comp),
                                                     std::get<2>(term_eval_comp))(arg);
                    }

                    return sum_val;
                });
}

// Add parent abstract class of basis functions

// TODO: Implement generalized FFT algorithms for n-point evaluation (e.g. Rader)

template <typename T>
array::Array<T> fftfreq(int n, T d)
{
    array::Array<T> components(n);
    d = d * static_cast <T> (n);//-1); -1
    if (n % 2 == 0)
    {
        for (int i = 0; i <= n/2 - 1; i++)
            components.at(i) = static_cast<T> (i) / d;

        for (int i = static_cast <int> (- n/2 ); i <= -1; i++)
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
    padded_arr.append(array::zeros<T>(padded_size - f.size()));
    array::Array<T> res = padded_arr;
    // res = performFFT_req(res, res.size(), 1);
    performFFT_bitwise(padded_arr, res, std::log2(res.size()));
    return res;
}

template <typename T>
array::Array<T> ifft(array::Array<T> padded_arr, int original_comp_count){ // = 0
    if (original_comp_count == 0)
        original_comp_count = padded_arr.size();
    // array::Array<T> res = performIFFT(padded_arr, padded_arr.size());
    array::Array<T> res = padded_arr;
    // res = performIFFT(res, res.size(), 1);    
    performIFFT_bitwise(padded_arr, res, std::log2(res.size()));
    return res.get_slice(std::make_tuple(0, original_comp_count, 1));
}

template <typename T>
array::Array<T> performFFT_req(array::Array<T> f, int n_freq, int s){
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

        #pragma omp parallel sections
        {
            #pragma omp section
            {
                array::Array<T> fftresl = performFFT_req(f, n_freq_half, 2*s);
                res.set_slice(std::make_tuple(0, n_freq_half, 1), fftresl);
            }

            #pragma omp section
            {
                array::Array<T> fftresr = performFFT_req(f.get_slice(std::make_tuple(s, f.size(), 1)), n_freq_half, 2*s);
                res.set_slice(std::make_tuple(n_freq_half, n_freq, 1), fftresr);
            }
        }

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

template <typename T, typename G>
array::Array<T> fourierCoeffToIntegration(array::Array<T> fourier_coeffs, prod::Domain1D<G> domain)
{
    return fourier_coeffs * static_cast<T> ((domain.right() - domain.left())/G(domain.size()));
}


// template class CorrectedFourierSeries<std::complex<double>, double>;

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(){}

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain,
                                                     int fourier_trunk_num, bool include_heaviside,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                     )
    : var(var), order(order)
    {
        // A_n.reserve(fourier_trunk_num);
        harmonic_terms.reserve(fourier_trunk_num);
        for (int idx = 0; idx < fourier_trunk_num; idx++)
        {
            throw std::runtime_error("Prone to errors method of CFS declaration, Goto approach is from fftfreq.");
            harmonic_terms.push_back(basisfunc::Harmonic<T, G>( G(idx) / domain.right() )); // TODO: implement templated domain
        }

        setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

        int heaviside_terms_num = 0;
        if (include_heaviside)
            heaviside_terms_num = domain.discontinuities().size();

        comp_num = {fourier_trunk_num, order + 1, heaviside_terms_num};
    }


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain,
                                                     std::vector<G> freq, bool include_heaviside,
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

        setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

        int heaviside_terms_num = 0;
        if (include_heaviside)
            heaviside_terms_num = domain.discontinuities().size();

        comp_num = {freq.size(), order + 1, heaviside_terms_num};
    }

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain,
                                                     array::Array<G> freq, bool include_heaviside,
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

        setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

        int heaviside_terms_num = 0;
        if (include_heaviside)
            heaviside_terms_num = domain.discontinuities().size();
        comp_num = {freq.size(), order + 1, heaviside_terms_num};
    }


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(int var, int order, prod::Domain1D<G> domain,
                                                     std::vector<basisfunc::Harmonic<T, G>> harmonic_comp, 
                                                     bool include_heaviside,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                     )
    : var(var), order(order)
    {
        // A_n.reserve(harmonic_comp.size());
        harmonic_terms.reserve(harmonic_comp.size());
        for (auto const& elem : harmonic_comp)
            harmonic_terms.push_back(elem);

        setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

        int heaviside_terms_num = 0;
        if (include_heaviside)
            heaviside_terms_num = domain.discontinuities().size();
        comp_num = {harmonic_comp.size(), order + 1, heaviside_terms_num};
    }

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setPolynomialComps(int order, prod::Domain1D<G> domain, bool include_heaviside,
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
            std::function<T(G)> polynomial_callable = [idx](G arg){return T(1.) /
                                                                   static_cast <T> (factorial_straight(idx + 1));};
            polynomial_terms.push_back(basisfunc::Monomial<T, G>(idx + 1, polynomial_callable));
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
    if (include_heaviside)
    {
        heaviside_terms.reserve(domain.discontinuities().size());

        if (heaviside_comp.empty())
        {
            for (int idx = 0; idx < domain.discontinuities().size(); idx++)
            {
                std::function<G(G)> on_arg = std::function<G(G)>([loc = domain.discontinuities().at(idx)]
                                                                 (G arg){return arg - loc;});
                std::function<T(G)> 
                heaviside_callable = std::function<T(G)>([order, loc = domain.discontinuities().at(idx)](G arg)
                                                        {return static_cast <T> (factorial_straight(order)) *
                                                        static_cast <T>(basisfunc::heaviside<G>(arg - loc));});

                heaviside_terms.push_back(basisfunc::Monomial<T, G>(this->order, heaviside_callable, on_arg));
            }
            heaviside_terms.shrink_to_fit();
        }
        else
        {
            if (domain.discontinuities().size() != heaviside_comp.size())
                throw std::invalid_argument("Mismatching series length and a number of passed harmonics");
            heaviside_terms = heaviside_comp;
        }
    }
}

template <typename T, typename G>
int CorrectedFourierSeries<T, G>::getParamCount() const
{
    return std::get<0>(comp_num) + std::get<1>(comp_num) + std::get<2>(comp_num);
}

template <typename T, typename G>
std::function<T(G)> CorrectedFourierSeries<T, G>::createCallable(int d_ord) const 
{
    return std::function<T(G)>([this, d_ord](G arg)
                               {
                                   array::Array<T> f_p_vals = array::zeros<T>(A_n.size());
                                   for (int idx = 0; idx < this->A_n.size(); idx++)
                                       f_p_vals.at(idx) = (this->A_n[idx]).get() * this->harmonic_terms[idx](arg, d_ord);
                                   T f_part = f_p_vals.sum();

                                   array::Array<T> p_p_vals = array::zeros<T>(a_n.size());                                
                                   for (int idx = 0; idx < this->a_n.size(); idx++)
                                       p_p_vals.at(idx) = (this->a_n[idx]).get() * this->polynomial_terms[idx](arg, d_ord);
                                   T p_part = p_p_vals.sum();

                                   array::Array<T> h_p_vals = array::zeros<T>(b_n.size()); 
                                   for (int idx = 0; idx < this->b_n.size(); idx++)
                                       h_p_vals.at(idx) = (b_n[idx]).get() * this->heaviside_terms[idx](arg, d_ord);
                                   T d_part = h_p_vals.sum();

                                   return f_part + p_part + d_part;
                                });
}

template <typename T, typename G>
T CorrectedFourierSeries<T, G>::operator()(G arg, int d_ord) const
{
    std::function<T(G)> callable_form = createCallable(d_ord);
    return callable_form(arg);
}

template <typename T, typename G>
array::Array<T> CorrectedFourierSeries<T, G>::operator()(array::Array<G> arg, int d_ord) const
{
    std::function<T(G)> callable_form = createCallable(d_ord);
    return array::apply<T, G>(arg, callable_form);
}

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setCoeffRef(PARAMREF(T)& parameters)
{
    if (parameters.size() != this->getParamCount())
    {
        std::cout << parameters.size() << " vs " << this->getParamCount() << " expected.\n";
        throw std::runtime_error("Incorrect number of passed parameters.");
    }
        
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
                deriv_power_factors *= (heaviside_terms[index].power - pow_idx); // Huh?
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

// constructEvalFunc for vector of arguments

template std::function<complexf(complexf)> 
    constructEvalFunc<complexf, complexf>(std::vector<std::tuple<std::vector<std::function<complexf(complexf)>>, 
                                                                             complexf, int>> term_eval_components);

template std::function<complexf(float)> 
    constructEvalFunc<complexf, float>(std::vector<std::tuple<std::vector<std::function<complexf(float)>>, 
                                                                          complexf, int>> term_eval_components);


template std::function<complexd(complexd)> 
    constructEvalFunc<complexd, complexd>(std::vector<std::tuple<std::vector<std::function<complexd(complexd)>>, 
                                                                             complexd, int>> term_eval_components);

template std::function<complexd(double)> 
    constructEvalFunc<complexd, double>(std::vector<std::tuple<std::vector<std::function<complexd(double)>>, 
                                                                           complexd, int>> term_eval_components);

template std::function<complexdd(complexdd)> 
    constructEvalFunc<complexdd, complexdd>(std::vector<std::tuple<std::vector<std::function<complexdd(complexdd)>>, 
                                                                               complexdd, int>> term_eval_components);

template std::function<complexdd(long double)> 
    constructEvalFunc<complexdd, long double>(std::vector<std::tuple<std::vector<std::function<complexdd(long double)>>, 
                                                                                 complexdd, int>> term_eval_components);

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

template array::Array<complexf> performFFT_req<complexf>(array::Array<complexf> f, int n_freq, int s = 1);

template array::Array<complexd> performFFT_req<complexd>(array::Array<complexd> f, int n_freq, int s = 1);

template array::Array<complexdd> performFFT_req<complexdd>(array::Array<complexdd> f, int n_freq, int s = 1);

// bitwise variation of Fast Fourier Transform

template void performFFT_bitwise<complexf>(const array::Array<complexf>& a, array::Array<complexf>& b, int log2n);

template void performFFT_bitwise<complexd>(const array::Array<complexd>& a, array::Array<complexd>& b, int log2n);

template void performFFT_bitwise<complexdd>(const array::Array<complexdd>& a, array::Array<complexdd>& b, int log2n);

// bitwise variation of inverse Fast Fourier Transform

template void performIFFT_bitwise<complexf>(const array::Array<complexf>& a, array::Array<complexf>& b, int log2n);

template void performIFFT_bitwise<complexd>(const array::Array<complexd>& a, array::Array<complexd>& b, int log2n);

template void performIFFT_bitwise<complexdd>(const array::Array<complexdd>& a, array::Array<complexdd>& b, int log2n);

// fourierCoeffToIntegration

// template <typename T, typename G>
// array::Array<T> fourierCoeffToIntegration(array::Array<T> fourier_coeffs, prod::Domain1D<G> domain)
// {
//     return fourier_coeffs * static_cast<T> ((domain.right() - domain.left())/domain.size());
// }

template array::Array<complexf> fourierCoeffToIntegration<complexf, float>(array::Array<complexf> fourier_coeffs,
                                                                           prod::Domain1D<float> domain);

template array::Array<complexf> fourierCoeffToIntegration<complexf, complexf>(array::Array<complexf> fourier_coeffs,
                                                                              prod::Domain1D<complexf> domain);

template array::Array<complexd> fourierCoeffToIntegration<complexd, double>(array::Array<complexd> fourier_coeffs,
                                                                            prod::Domain1D<double> domain);

template array::Array<complexd> fourierCoeffToIntegration<complexd, complexd>(array::Array<complexd> fourier_coeffs,
                                                                              prod::Domain1D<complexd> domain);

template array::Array<complexdd> fourierCoeffToIntegration<complexdd, long double>(array::Array<complexdd> fourier_coeffs,
                                                                                   prod::Domain1D<long double> domain);

template array::Array<complexdd> fourierCoeffToIntegration<complexdd, complexdd>(array::Array<complexdd> fourier_coeffs,
                                                                                 prod::Domain1D<complexdd> domain);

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
//                                            float arg, int var, int param_idx);

// template double term_deriv<double, double>(std::vector<CorrectedFourierSeries<double, double>> terms, 
//                                      std::tuple<PARAMREF(double), PARAMREF(double), PARAMREF(double)> params,
//                                      double arg, int var, int param_idx);

// template long double term_deriv<long double, long double>(std::vector<CorrectedFourierSeries<long double, long double>> terms,
//                                                     std::tuple<PARAMREF(long double), PARAMREF(long double), 
//                                                                PARAMREF(long double)> params,
//                                                     long double arg, int var, int param_idx);

// template complexf term_deriv<complexf, float>(std::vector<CorrectedFourierSeries<complexf, float>> terms, 
//                                               PARAMREF(complexf) params,
//                                               complexf arg, int var, int param_idx);

// template complexf term_deriv<complexf, complexf>(std::vector<CorrectedFourierSeries<complexf, complexf>> terms, 
//                                                  PARAMREF(complexf) params,
//                                                  complexf arg, int var, int param_idx);

// template complexd term_deriv<complexd, double>(std::vector<CorrectedFourierSeries<complexd, double>> terms, 
//                                                PARAMREF(complexd) params,
//                                                complexd arg, int var, int param_idx);

// template complexd term_deriv<complexd, complexd>(std::vector<CorrectedFourierSeries<complexd, complexd>> terms, 
//                                                  PARAMREF(complexd) params,
//                                                  complexd arg, int var, int param_idx);

// template complexdd term_deriv<complexdd, long double>(std::vector<CorrectedFourierSeries<complexdd, long double>> terms, 
//                                                       PARAMREF(complexdd) params,
//                                                       complexdd arg, int var, int param_idx);

// template complexdd term_deriv<complexdd, complexdd>(std::vector<CorrectedFourierSeries<complexdd, complexdd>> terms, 
//                                                     PARAMREF(complexdd) params,
//                                                     complexdd arg, int var, int param_idx);


} // namespace gallite::basisfunc