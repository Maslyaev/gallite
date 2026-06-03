#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
#include <utility>
#include <numeric>
#include <type_traits>
#include <iostream>
#include <map>
#include <vector>
#include <cmath>

#include "basisfunc/fourier.hpp"
#include "array/array.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/prod.hpp"

typedef unsigned int uint;
typedef long unsigned int luint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

#ifndef DEFFUNC
#define DEFFUNC(T) function<T(T)>
#endif


namespace gallite::fourier{

// using std::vector;
using std::function;

constexpr complexdd I1(0., 1.);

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
uint bitReverse(uint x, uint log2n)
{
    uint n = 0;
    // int mask = 0x1;
    for (uint i = 0; i < log2n; i++)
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
void performFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, uint log2n)
{
    const T J(0, 1);
    uint n(1 << log2n);
    for (uint i = 0; i < n; ++i)
    {
        b.at(bitReverse(i, log2n)) = a.at(i);
    }

    for (uint s = 1; s <= log2n; ++s)
    {
        uint m = 1 << s;
        uint m2 = m >> 1;

        T w(1, 0), wm(exp(-J * (getPI<T>() / T(m2))));

        for (uint j = 0; j < m2; ++j)
        {
            T t, u; uint k;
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
void performIFFT_bitwise(const array::Array<T>& a, array::Array<T>& b, uint log2n)
{
    const T J(0, 1);
    uint n(1 << log2n);
    for (uint i = 0; i < n; ++i)
    {
        b.at(bitReverse(i, log2n)) = a.at(i);
    }

    for (uint s = 1; s <= log2n; ++s)
    {
        uint m = 1 << s;
        uint m2 = m >> 1;

        T w(1, 0);
        T wm = exp(J * (getPI<T>() / T(m2)));
        for (uint j = 0; j < m2; ++j)
        {
            #pragma omp parallel for
            for (uint k = j; k < n; k += m)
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

uint factorialStraight(uint n){ // Remove into some file for better code usability?
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    uint res = 1; 
    for (uint i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}

// TODO: investigate unnecessary & redundant function constructions 
// template <typename T, typename G>
// function<T(G)> constructExpPart(std::vector<function<T(G)>> intrinsic_coeffs,
//                                       T exponential, int power)
// {
//     return function<T(G)> ([intrinsic_coeffs, exponential, power](G arg)
//                        {
//                             function<T(T, function<T(G)>)> 
//                                 accfunc = function<T(T, function<T(G)>)>([arg](T accval,
//                                                                                          function<T(G)> next_func)
//                                                                                    {return accval * next_func(arg);});

//                             T coeff_val = std::accumulate(intrinsic_coeffs.begin(), intrinsic_coeffs.end(), T(1.), accfunc);
//                             return coeff_val * std::exp(exponential * static_cast<T>(arg)) *
//                                    static_cast<T>(std::pow(arg, power));
//                        });
// }

template <typename T, typename G>
std::vector<basisfunc::TermExpEvalPart<T, G>> constructExpPart(std::vector<std::tuple<std::vector<function<T(G)>>, T, uint>>
                                                               term_eval_components)
{
    std::vector<basisfunc::TermExpEvalPart<T, G>> exp_part_by_term;
    exp_part_by_term.reserve(term_eval_components.size());
    for (std::tuple<std::vector<function<T(G)>>, T, uint>& eval_comp : term_eval_components)
    {
        basisfunc::TermExpEvalPart<T, G> eval_part(eval_comp);
        eval_part.createEval();
        exp_part_by_term.push_back(std::move(eval_part));
    }
    return exp_part_by_term;
}

// Add parent abstract class of basis functions

// TODO: Implement generalized FFT algorithms for n-point evaluation (e.g. Rader)

template <typename T>
array::Array<T> fftfreq(luint n, T d)
{
    array::Array<T> components(n);
    std::cout << "in fftfreq d " << d << " n " << n << " to " ;//  '\n';
    d = d * static_cast <T> (n);
    std::cout << "d' = " << d << '\n';
    if (n % 2 == 0)
    {
        for (luint i = 0; i <= n/2 - 1; i++)
            components.at(i) = static_cast <T> (i) / d;

        for (luint i = static_cast <luint> (n/2); i != luint(0); i--)
            components.at(components.size() - i) = - static_cast <T> (i) / d;
    }
    else
    {
        for (luint i = 0; i <= (n-1)/2.; i++)
            components.at(i) = static_cast<T> (i) / d;

        for (luint i = static_cast <luint> ((n-1)/2); i != luint(0); i--)
            components.at(components.size() - i) = - static_cast <T> (i) / d;
    }

    std::cout << "----------------- fftfreq -----------------\n";
    components.numpyOutput();
    return components;
}


template <typename T>
array::Array<T> fft(const array::Array<T>& f){
    // zero-padding
    luint padded_size = std::pow(2, std::ceil(std::log2(f.size())));
    array::Array<T> padded_arr = f;
    padded_arr.append(array::zeros<T>(padded_size - f.size()));
    array::Array<T> res = padded_arr;
    // res = performFFT_req(res, res.size(), 1);
    performFFT_bitwise<T>(padded_arr, res, uint(std::log2(res.size())));
    return res;
}

template <typename T>
array::Array<T> ifft(const array::Array<T>& padded_arr, luint original_comp_count){
    if (original_comp_count == 0)
        original_comp_count = padded_arr.size();
    
    array::Array<T> res = padded_arr;
    
    performIFFT_bitwise<T>(padded_arr, res, std::log2(res.size()));
    return res.get_slice(std::make_tuple(0, original_comp_count, 1));
}

template <typename T>
array::Array<T> performFFT_req(array::Array<T> f, luint n_freq, luint s){
    //simple fft implementation, TODO: improve by bitwise permutation addition, validate with some edge cases
    if(n_freq == 1)
    {
        array::Array<T> res(1);
        res.at(0)= f.at(0);
        return res;
    }
    else
    {
        luint n_freq_half = static_cast <luint> (n_freq/2.);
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

        for (luint k = 0; k < n_freq_half; k++)
        {
            T p = res.at(k);
            T q = std::exp(getPI<T>() * getI1<T>() * static_cast<T>(-2. * k / n_freq))
                  * res.at(k+n_freq_half);
            // Rewrite use of pre-computed basis funcs
            res.at(k) = q + p;
            res.at(k + n_freq_half) = p - q;
        }
        return res;
    }
}

template <typename T>
array::Array<T> performIFFT(array::Array<T> f, luint n_freq, luint s){ //  = 1
    //simple ifft implementation, TODO: improve by bitwise permutation addition, validate with some edge cases 
    if(n_freq == 1)
    {
        array::Array<T> res(1);
        res.at(0)= f.at(0);
        return res;
    }
    else
    {
        luint n_freq_half = static_cast <luint> (n_freq/2.);
        array::Array<T> res(n_freq);

        array::Array<T> ifftres = performIFFT(f, n_freq_half, 2*s);
        res.set_slice(std::make_tuple(0, n_freq_half, 1), ifftres);
        
        ifftres = performIFFT(f.get_slice(std::make_tuple(s, f.size(), 1)), n_freq_half, 2*s);
        res.set_slice(std::make_tuple(n_freq_half, n_freq, 1), ifftres);

        for (luint k = 0; k < n_freq_half; k++)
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
array::Array<T> fourierCoeffToIntegration(array::Array<T> fourier_coeffs, const prod::Domain1D<G>& domain)
{
    return fourier_coeffs * static_cast<T> ((domain.right() - domain.left())/G(domain.size()));
}


// template class CorrectedFourierSeries<std::complex<double>, double>;

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(){}

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
                                                     luint fourier_trunk_num, bool include_heaviside,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                     )
: var(var), order(order)
{
    // A_n.reserve(fourier_trunk_num);
    harmonic_terms.reserve(fourier_trunk_num);
    for (luint idx = 0; idx < fourier_trunk_num; idx++)
    {
        throw std::runtime_error("Prone to errors method of CFS declaration, Goto approach is from fftfreq.");
        harmonic_terms.push_back(basisfunc::Harmonic<T, G>( G(idx) / domain.right() )); // TODO: implement templated domain
    }

    setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

    luint heaviside_terms_num = 0;
    if (include_heaviside)
        heaviside_terms_num = domain.discontinuities().size();

    comp_num = {fourier_trunk_num, order + 1, heaviside_terms_num};
}


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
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

    luint heaviside_terms_num = 0;
    if (include_heaviside)
        heaviside_terms_num = domain.discontinuities().size();

    comp_num = {freq.size(), order + 1, heaviside_terms_num};
}

template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
                                                     array::Array<G> freq, bool include_heaviside,
                                                     std::vector<basisfunc::Monomial<T, G>> polynomial_comp, // = {}
                                                     std::vector<basisfunc::Monomial<T, G>> heaviside_comp   // = {}
                                                    )
: var(var), order(order)
{
    harmonic_terms.reserve(freq.size());
    for (auto const& frequency : freq)
    {
        harmonic_terms.push_back(basisfunc::Harmonic<T, G>(frequency));
    }

    setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

    luint heaviside_terms_num = 0;
    if (include_heaviside)
        heaviside_terms_num = domain.discontinuities().size();
    comp_num = {freq.size(), order + 1, heaviside_terms_num};
}


template <typename T, typename G>
CorrectedFourierSeries<T, G>::CorrectedFourierSeries(uint var, uint order, const prod::Domain1D<G>& domain,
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

    this->setPolynomialComps(order, domain, include_heaviside, polynomial_comp, heaviside_comp);

    luint heaviside_terms_num = 0;
    if (include_heaviside)
        heaviside_terms_num = domain.discontinuities().size();
    comp_num = {harmonic_comp.size(), order + 1, heaviside_terms_num};
}

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::setPolynomialComps(uint order, const prod::Domain1D<G>& domain, bool include_heaviside,
                                                      std::vector<basisfunc::Monomial<T, G>> polynomial_comp,
                                                      std::vector<basisfunc::Monomial<T, G>> heaviside_comp
                                                      )
{
    // a_n.reserve(this->order + 1);
    if (polynomial_comp.empty())
    {
        polynomial_terms.reserve(this->order + 1);
        std::cout << "In setPolynomialComps of CorrectedFourierSeries:\n"; 

        for (uint idx = 0; idx < this->order + 1; idx++)
        {
            T val = T(1.)/static_cast <T> (factorialStraight(idx + 1));
            std::cout << idx << ' ' << val << '\n'; 

            function<T(G)> polynomial_callable = [val](G arg){UNUSED(arg); return val;};
            polynomial_terms.push_back(basisfunc::Monomial<T, G>(idx + 1, polynomial_callable));
        }
        polynomial_terms.shrink_to_fit();
        
    }
    else
    {
        luint ordref(this->order + 1);
        if (polynomial_comp.size() != ordref)
            throw std::invalid_argument("Mismatching series length and a number of passed polynomials");
        polynomial_terms = polynomial_comp;            
    }
    
    array::Array<G> discontiunities = domain.discontinuities();
    if (include_heaviside)
    {
        heaviside_terms.reserve(domain.discontinuities().size());

        if (heaviside_comp.empty())
        {
            for (luint idx = 0; idx < domain.discontinuities().size(); idx++)
            {
                function<G(G)> on_arg = function<G(G)>([loc = domain.discontinuities().at(idx)]
                                                       (G arg){return arg - loc;});
                function<T(G)> 
                heaviside_callable = function<T(G)>([order, loc = domain.discontinuities().at(idx)](G arg)
                                                    {return static_cast <T> (factorialStraight(order)) *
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
    
    // std::cout << "Setting polynomial part with " << polynomial_comp.size() << " poly. terms and " << heaviside_comp.size() << " heaviside terms\n";
}

template <typename T, typename G>
luint CorrectedFourierSeries<T, G>::getParamCount() const
{
    return std::get<0>(comp_num) + std::get<1>(comp_num) + std::get<2>(comp_num);
}

template <typename T, typename G>
luint CorrectedFourierSeries<T, G>::nfreq() const
{
    return harmonic_terms.size();
}

template <typename T, typename G>
std::tuple<luint, luint, luint> CorrectedFourierSeries<T, G>::getSplitParamCount() const
{
    return std::make_tuple(std::get<0>(comp_num), std::get<1>(comp_num), std::get<2>(comp_num)); // <luint, luint, luint>
}

template <typename T, typename G>
function<T(G)> CorrectedFourierSeries<T, G>::createCallable(uint d_ord) const 
{
    return function<T(G)>([this, d_ord](G arg)
                          {
                            array::Array<T> f_p_vals = array::zeros<T>(A_n.size());
                            for (luint idx = 0; idx < this->A_n.size(); idx++)
                                f_p_vals.at(idx) = (this->A_n[idx]).get() * this->harmonic_terms[idx](arg, d_ord);
                            T f_part = f_p_vals.sum();

                            array::Array<T> p_p_vals = array::zeros<T>(a_n.size());
                            for (luint idx = 0; idx < this->a_n.size(); idx++)
                                p_p_vals.at(idx) = (this->a_n[idx]).get() * this->polynomial_terms[idx](arg, d_ord);
                            T p_part = p_p_vals.sum();

                            array::Array<T> h_p_vals = array::zeros<T>(b_n.size()); 
                            for (luint idx = 0; idx < this->b_n.size(); idx++)
                                h_p_vals.at(idx) = (b_n[idx]).get() * this->heaviside_terms[idx](arg, d_ord);
                            T d_part = h_p_vals.sum();

                            return f_part + p_part + d_part;
                        });
}

template <typename T, typename G>
function<T(G)> CorrectedFourierSeries<T, G>::createFourierCallable(uint d_ord) const 
{
    return function<T(G)>([this, d_ord](G arg)
                          {
                            array::Array<T> f_p_vals = array::zeros<T>(A_n.size());
                            for (luint idx = 0; idx < this->A_n.size(); idx++)
                                f_p_vals.at(idx) = (this->A_n[idx]).get() * this->harmonic_terms[idx](arg, d_ord);
                            T f_part = f_p_vals.sum();

                            return f_part;
                        });
}

template <typename T, typename G>
function<T(G)> CorrectedFourierSeries<T, G>::createPolyCallable(uint d_ord) const 
{
    return function<T(G)>([this, d_ord](G arg)
                          {
                            array::Array<T> p_p_vals = array::zeros<T>(a_n.size());
                            for (luint idx = 0; idx < this->a_n.size(); idx++)
                                p_p_vals.at(idx) = (this->a_n[idx]).get() * this->polynomial_terms[idx](arg, d_ord);
                            T p_part = p_p_vals.sum();

                            return p_part;
                        });
}

template <typename T, typename G>
T CorrectedFourierSeries<T, G>::operator()(G arg, uint d_ord) const
{
    T f_part(0.);
    for (luint idx = 0; idx < this->A_n.size(); idx++)
    {    
        f_part += (this->A_n[idx]).get() * this->harmonic_terms[idx](arg, d_ord);
    }

    T p_part(0.);
    for (luint idx = 0; idx < this->a_n.size(); idx++)
    {
        p_part += (this->a_n[idx]).get() * this->polynomial_terms[idx](arg, d_ord);
    }

    T d_part(0.);
    for (luint idx = 0; idx < this->b_n.size(); idx++)
        d_part += (b_n[idx]).get() * this->heaviside_terms[idx](arg, d_ord);

    return f_part + p_part + d_part;    
}

template <typename T, typename G>
T CorrectedFourierSeries<T, G>::callFourierPart(G arg, uint d_ord) const
{
    T f_part(0.);
    for (luint idx = 0; idx < this->A_n.size(); idx++)
    {    
        f_part += (this->A_n[idx]).get() * this->harmonic_terms[idx](arg, d_ord);
    }

    return f_part;    
}

template <typename T, typename G>
array::Array<T> CorrectedFourierSeries<T, G>::operator()(array::Array<G> arg, uint d_ord) const
{
    function<T(G)> callable_form = createCallable(d_ord);
    return array::apply<T, G>(arg, callable_form);
}

template <typename T, typename G>
array::Array<T> CorrectedFourierSeries<T, G>::callFourierPart(array::Array<G> arg, uint d_ord) const
{
    function<T(G)> callable_form = createFourierCallable(d_ord);
    return array::apply<T, G>(arg, callable_form);
}

template <typename T, typename G>
array::Array<T> CorrectedFourierSeries<T, G>::callPolyPart(array::Array<G> arg, uint d_ord) const
{
    function<T(G)> callable_form = createPolyCallable(d_ord);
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
    // size_t const b_n_size = std::get<2>(comp_num);
    
    // Validate correctness of parameter setting
    A_n = std::vector<std::reference_wrapper<T>>(parameters.begin(), parameters.begin() + A_n_size);
    a_n = std::vector<std::reference_wrapper<T>>(parameters.begin() + A_n_size, parameters.begin() + A_n_size + a_n_size);
    b_n = std::vector<std::reference_wrapper<T>>(parameters.begin() + A_n_size + a_n_size, parameters.end());
    std::cout << "A_n.size(): " << A_n.size() << ", a_n.size() " << a_n.size() << ", b_n.size() " << b_n.size() << '\n';
}

template <typename T, typename G>
std::tuple<function<T(G)>, T, uint> CorrectedFourierSeries<T, G>::getFactor(luint index, uint diff_ord) const //  = 0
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
        throw std::out_of_range("Incorrect parameter index: out of length of param std::vector");
    }
}

template <typename T, typename G>
std::tuple<function<T(G)>, T, uint> CorrectedFourierSeries<T, G>::getHarmonicFactor(luint index, uint diff_ord) const
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file
    if (diff_ord == 0)
        return std::make_tuple(harmonic_terms[index].intrinsic_coeff, harmonic_terms[index].exponent, uint(0));
    else
        return std::make_tuple(function<T(G)>([diff_ord, exp=harmonic_terms[index].exponent, 
                                               coeff=harmonic_terms[index].intrinsic_coeff]
                                              (G arg){return coeff(arg) * std::pow(exp, T(diff_ord));}),
                               harmonic_terms[index].exponent, uint(0));
}

template <typename T, typename G>
std::tuple<function<T(G)>, T, uint> CorrectedFourierSeries<T, G>::getPolynomialFactor(luint index, uint diff_ord) const
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file        
    if (diff_ord == 0)
        return std::make_tuple(polynomial_terms[index].intrinsic_coeff, 0, polynomial_terms[index].power);
    else
        if (polynomial_terms[index].power - diff_ord >= 0)
        {
            T deriv_power_factors = static_cast <T> (1.);
            for (uint pow_idx = 0; pow_idx < diff_ord; pow_idx++)
                deriv_power_factors *= (polynomial_terms[index].power - pow_idx);
            return std::make_tuple([deriv_power_factors, coeff = polynomial_terms[index].intrinsic_coeff](G arg)
                                   {return deriv_power_factors * coeff(arg);},
                                   0, static_cast<uint>(polynomial_terms[index].power - diff_ord));
        }
        else
            return std::make_tuple([](G arg){UNUSED(arg); return static_cast <T> (0.);}, 0, uint(0));
}

template <typename T, typename G>
std::tuple<function<T(G)>, T, uint> CorrectedFourierSeries<T, G>::getHeavisideFactor(luint index, uint diff_ord) const
{
    // TODO: In refactoring move to the corresponding class in basis.cpp file        
    if (diff_ord == 0)
        return std::make_tuple(heaviside_terms[index].intrinsic_coeff, 0, heaviside_terms[index].power);
    else
        if (heaviside_terms[index].power - diff_ord >= 0)
        {
            T deriv_power_factors = static_cast <T> (1.);
            for (uint pow_idx = 0; pow_idx < diff_ord; pow_idx++)
                deriv_power_factors *= (heaviside_terms[index].power - pow_idx); // Huh?
            return std::make_tuple([deriv_power_factors, coeff = heaviside_terms[index].intrinsic_coeff](G arg)
                                    {return deriv_power_factors * coeff(arg);},
                                    0, static_cast<uint>(heaviside_terms[index].power - diff_ord));
        }
        else
            return std::make_tuple([](G arg){UNUSED(arg); return static_cast <T> (0.);}, 0, uint(0));
}

template <typename T, typename G>
void CorrectedFourierSeries<T, G>::logComponents() const
{
    std::cout << "Components of the Corrected Fourier Series:\nA_i: ";
    for (auto const& elem : this->A_n)
        std::cout << elem.get() << ' ';
    std::cout << "\na_i ";

    for (auto const& elem : this->a_n)
        std::cout << elem.get() << ' ';
    std::cout << "\nb_i ";

    for (auto const& elem : this->b_n)
        std::cout << elem.get() << ' ';
    std::cout << "\n";
}

template <typename T, typename G>
std::pair<std::vector<T>, std::vector<T>> 
    CorrectedFourierSeries<T, G>::compareWithOtherCFS(const CorrectedFourierSeries<T, G>& other) const
{
    auto this_param_count  = getSplitParamCount();
    auto other_param_count = other.getSplitParamCount();
    
    if (std::get<0>(this_param_count) != std::get<0>(other_param_count))
        throw std::runtime_error("Mismatching lenghts of fourier comp. in CorrectedFourierSeries.compareWithOtherCFS()");

    if (std::get<1>(this_param_count) != std::get<1>(other_param_count))
        throw std::runtime_error("Mismatching lenghts of polynom. comp. of CorrectedFourierSeries.compareWithOtherCFS()");

    std::vector<T> diff_fourier_comp(std::get<0>(this_param_count)), diff_poly_comp(std::get<1>(this_param_count));

    for (luint idx = 0; idx < std::get<0>(this_param_count); idx++)
    {
        // diff_fourier_comp.at(idx) = A_n.at(idx) - other.A_n.at(idx);
        
        T l(A_n.at(idx)), r(other.A_n.at(idx));
        diff_poly_comp.at(idx) = l - r;
    }

    for (luint idx = 0; idx < std::get<1>(this_param_count); idx++)
    {
        T l(a_n.at(idx)), r(other.a_n.at(idx));
        diff_poly_comp.at(idx) = l - r;
    }

    return std::make_pair(diff_fourier_comp, diff_poly_comp);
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

template array::Array<float> fftfreq(luint n, float d);

template array::Array<double> fftfreq(luint n, double d);

template array::Array<long double> fftfreq(luint n, long double d);

template array::Array<complexf> fftfreq(luint n, complexf d);

template array::Array<complexd> fftfreq(luint n, complexd d);

template array::Array<complexdd> fftfreq(luint n, complexdd d);

// constructExpPart                                             

// constructExpPart for std::vector of arguments

template std::vector<basisfunc::TermExpEvalPart<complexf, complexf>>
    constructExpPart<complexf, complexf>(std::vector<std::tuple<std::vector<function<complexf(complexf)>>, 
                                                                             complexf, uint>> term_eval_components);

template std::vector<basisfunc::TermExpEvalPart<complexf, float>>
    constructExpPart<complexf, float>(std::vector<std::tuple<std::vector<function<complexf(float)>>, 
                                                                          complexf, uint>> term_eval_components);


template std::vector<basisfunc::TermExpEvalPart<complexd, complexd>>
    constructExpPart<complexd, complexd>(std::vector<std::tuple<std::vector<function<complexd(complexd)>>, 
                                                                             complexd, uint>> term_eval_components);

template std::vector<basisfunc::TermExpEvalPart<complexd, double>>
    constructExpPart<complexd, double>(std::vector<std::tuple<std::vector<function<complexd(double)>>, 
                                                                           complexd, uint>> term_eval_components);

template std::vector<basisfunc::TermExpEvalPart<complexdd, complexdd>>
    constructExpPart<complexdd, complexdd>(std::vector<std::tuple<std::vector<function<complexdd(complexdd)>>, 
                                                                               complexdd, uint>> term_eval_components);

template std::vector<basisfunc::TermExpEvalPart<complexdd, long double>>
    constructExpPart<complexdd, long double>(std::vector<std::tuple<std::vector<function<complexdd(long double)>>, 
                                                                                 complexdd, uint>> term_eval_components);

// // Fourier frequencies

// template array::Array<complexf> fftfreq<complexf>(int n, complexf d);

// template array::Array<complexd> fftfreq<complexd>(int n, complexd d);

// template array::Array<complexdd> fftfreq<complexdd>(int n, complexdd d);

// FFT interface

template array::Array<complexf> fft<complexf>(const array::Array<complexf>& f);

template array::Array<complexd> fft<complexd>(const array::Array<complexd>& f);

template array::Array<complexdd> fft<complexdd>(const array::Array<complexdd>& f);

// IFFT interface

template array::Array<complexf> ifft<complexf>(const array::Array<complexf>& padded_arr, luint original_comp_count);

template array::Array<complexd> ifft<complexd>(const array::Array<complexd>& padded_arr, luint original_comp_count);

template array::Array<complexdd> ifft<complexdd>(const array::Array<complexdd>& padded_arr, luint original_comp_count);

// Main Fast Fourier Transform

template array::Array<complexf> performFFT_req<complexf>(array::Array<complexf> f, luint n_freq, luint s = 1);

template array::Array<complexd> performFFT_req<complexd>(array::Array<complexd> f, luint n_freq, luint s = 1);

template array::Array<complexdd> performFFT_req<complexdd>(array::Array<complexdd> f, luint n_freq, luint s = 1);

// bitwise variation of Fast Fourier Transform

template void performFFT_bitwise<complexf>(const array::Array<complexf>& a, array::Array<complexf>& b, uint log2n);

template void performFFT_bitwise<complexd>(const array::Array<complexd>& a, array::Array<complexd>& b, uint log2n);

template void performFFT_bitwise<complexdd>(const array::Array<complexdd>& a, array::Array<complexdd>& b, uint log2n);

// bitwise variation of inverse Fast Fourier Transform

template void performIFFT_bitwise<complexf>(const array::Array<complexf>& a, array::Array<complexf>& b, uint log2n);

template void performIFFT_bitwise<complexd>(const array::Array<complexd>& a, array::Array<complexd>& b, uint log2n);

template void performIFFT_bitwise<complexdd>(const array::Array<complexdd>& a, array::Array<complexdd>& b, uint log2n);

// fourierCoeffToIntegration

template array::Array<complexf> fourierCoeffToIntegration<complexf, float>(array::Array<complexf> fourier_coeffs,
                                                                           const prod::Domain1D<float>& domain);

template array::Array<complexf> fourierCoeffToIntegration<complexf, complexf>(array::Array<complexf> fourier_coeffs,
                                                                              const prod::Domain1D<complexf>& domain);

template array::Array<complexd> fourierCoeffToIntegration<complexd, double>(array::Array<complexd> fourier_coeffs,
                                                                            const prod::Domain1D<double>& domain);

template array::Array<complexd> fourierCoeffToIntegration<complexd, complexd>(array::Array<complexd> fourier_coeffs,
                                                                              const prod::Domain1D<complexd>& domain);

template array::Array<complexdd> fourierCoeffToIntegration<complexdd, long double>(array::Array<complexdd> fourier_coeffs,
                                                                                   const prod::Domain1D<long double>& domain);

template array::Array<complexdd> fourierCoeffToIntegration<complexdd, complexdd>(array::Array<complexdd> fourier_coeffs,
                                                                                 const prod::Domain1D<complexdd>& domain);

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