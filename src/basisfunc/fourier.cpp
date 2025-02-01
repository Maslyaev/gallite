#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
#include <utility>
#include <numeric> 

#include <array/array.hpp>
#include <basisfunc/basis.hpp>
#include <basisfunc/prod.hpp>

namespace gallite::fourier{

#define PARAMREF(T) array::Array<std::reference_wrapper<T>>// std::vector<> // Does T even work here?
#define COMPLEX_TO_COMPLEX_LAMBDA std::function<std::complex<double>(std::complex<double>)>

constexpr std::complex<double> I1(0., 1.);
constexpr double PI = 3.14159265358979323846;
static COMPLEX_TO_COMPLEX_LAMBDA SCOMPLEXIDENTITY = [](std::complex<double> arg){return arg;};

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
array::Array<T> fft(array::Array<T> f){
    // zero-padding
    int padded_size = std::pow(2, std::ceil(std::log2(f.size())));
    array::Array<T> padded_arr = f;
    padded_arr.append(array::zeros(std::vector<int>{padded_size - f.size()}));
    return performFFT(padded_arr, padded_arr.size());
}

template <typename T>
array::Array<T> ifft(array::Array<T> padded_arr, int original_comp_count = 0){
    if (original_comp_count == 0)
        original_comp_count = padded_arr.size();
    array::Array<T> res = performIFFT(padded_arr, padded_arr.size());
    return res.get_slice(std::make_tuple(0, original_comp_count, 1))
}

template <typename T>
array::Array<T> performFFT(array::Array<T> f, int n_freq, int s = 1){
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
            T q = std::exp(-2. * k * PI * I1 / static_cast<std::complex<double>>(n_freq)) * res.at(k+n_freq_half);
            res.at(k) = q + p;
            res.at(k + n_freq_half) = p - q;
        }
        return res;        
    }
}

template <typename T>
array::Array<T> performIFFT(array::Array<T> f, int n_freq, int s = 1){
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
            T q = std::exp(2. * k * PI * I1 / static_cast<std::complex<double>>(n_freq)) * res.at(k+n_freq_half);
            res.at(k) = q + p;
            res.at(k + n_freq_half) = p - q;
        }
        if (s == 1)
            res = res / static_cast <T> (res.size());        
        return res;
    }
}

template <typename T, typename G>
class CorrectedFourierSeries {
    int order;

    std::vector<basisfunc::Harmonic<T>> harmonic_terms; // why there is an issue?
    PARAMREF(T) A_n;

    std::vector<basisfunc::Monomial<T>> polynomial_terms;
    PARAMREF(T) a_n;

    std::vector<basisfunc::Monomial<T>> heaviside_terms;
    // std::vector<G*> discont_loc; // projected discontinuities location 
    PARAMREF(T) b_n;

    public:
    std::tuple<int, int, int> comp_num;
    char var;

    CorrectedFourierSeries(){}

    // CorrectedFourierSeries(char var, int order, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
    //                        int fourier_trunk_num = 0,
    //                        std::vector<T> freq = {},
    //                        std::vector<basisfunc::Harmonic<T>> harmonic_comp = {},
    //                        std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
    //                        std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
    //                        )
    // : var(var), order(order) //, discont_loc(discont_loc)
    // {
    //     if (fourier_trunk_num == 0)
    //         fourier_trunk_num = grid.size(); // Possibly, use higher number of terms: 2*grid.size() + 1

    //     if(grid.front() != static_cast <T>(0) || grid.back() == static_cast <T>(0)){
    //         throw std::invalid_argument{"Incorrect grid passed: it must begin with 0 and end in x_0 != 0."};
    //     }

    //     A_n.reserve(fourier_trunk_num);
    //     if (harmonic_comp.empty()){
    //         harmonic_terms.reserve(fourier_trunk_num);
    //         for (int idx = 0; idx < fourier_trunk_num; idx++)
    //         {
    //             // std::function<T(T)> harmonic_callable = [=](T arg){return 1.};
    //             if (freq.size() == 0)
    //                 harmonic_terms.push_back(basisfunc::Harmonic<T>(1.* idx / grid.back()));
    //             else
    //                 harmonic_terms.push_back(basisfunc::Harmonic<T>(freq[idx]));                    
    //         }
    //         harmonic_terms.shrink_to_fit();
    //     }
    //     else
    //     {
    //         if (harmonic_comp.size() != fourier_trunk_num)
    //             throw std::invalid_argument('Mismatching series length and a number of passed harmonics');
    //         harmonic_terms = harmonic_comp;
    //     }

    //     a_n.reserve(this.eq_order + 1);
    //     if (polynomial_comp.empty()){
    //         polynomial_terms.reserve(this.eq_order + 1);
    //         for (int idx = 0; idx < this.eq_order + 1; idx++)
    //         {
    //             std::function<T(T)> polynomial_callable = [=](T arg){return static_cast <T> (factorial_straight(idx + 1))};
    //             polynomial_terms.push_back(basisfunc::Monomial<T>(idx + 1, polynomial_callable));
    //         }
    //         polynomial_terms.shrink_to_fit();
    //     }
    //     else
    //     {
    //         if (polynomial_comp.size() != this.eq_order + 1)
    //             throw std::invalid_argument('Mismatching series length and a number of passed polynomials');
    //         polynomial_terms = polynomial_comp;            
    //     }
        
    //     b_n.reserve(discont_idxs.size());
    //     heaviside_terms.reserve(discont_idxs.size());

    //     if (heaviside_comp.empty())
    //     {
    //         for (int idx = 0; idx < discont_idxs.size(); idx++)
    //         {
    //             std::function<T(T)> on_arg = [loc](T arg){return arg - loc};
    //             std::function<T(T)> heaviside_callable = [=](T arg){return static_cast <T> (factorial_straight(order)) *
    //                                                                 basisfunc::heaviside(arg - loc)};

    //             heaviside_terms.push_back(basisfunc::Monomial<T>(idx + 1, heaviside_callable, on_arg));
    //         }
    //         heaviside_terms.shrink_to_fit();
    //     }
    //     else
    //     {
    //         if (heaviside_comp.size() != discont_idxs.size())
    //             throw std::invalid_argument('Mismatching series length and a number of passed harmonics');
    //         heaviside_terms = heaviside_comp;
    //     }

    //     comp_num = {A_n.size(), a_n.size(), b_n.size()};
    // }

    CorrectedFourierSeries(char var, int order, prod::Domain1D domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<T> freq = {}, //G domain_right = static_cast<G> (1.),
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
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

    CorrectedFourierSeries(char var, int order, prod::Domain1D domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<T> freq, //G domain_right = static_cast<G> (1.),
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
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

    CorrectedFourierSeries(char var, int order, prod::Domain1D domain, // Make polymorphic in relation to freq_num vs freq_vals vs harmonics 
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp, //G domain_right = static_cast<G> (1.),
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {}
                           )
    : var(var), order(order) //, discont_loc(discont_loc)
    {
        A_n.reserve(fourier_comp_num);
        harmonic_terms.reserve(fourier_comp_num);
        for (int idx = 0; idx < fourier_comp_num; idx++)
        {
            harmonic_terms.push_back(basisfunc::Harmonic<T>(1.* idx / domain.right()));
        }

        setPolynomialComps(order, domain, polynomial_comp, heaviside_comp);

        comp_num = {A_n.size(), a_n.size(), b_n.size()};
    }

    void setPolynomialComps(int order, prod::Domain1D domain,
                            std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                            std::vector<basisfunc::Monomial<T>> heaviside_comp = {})
    {
        a_n.reserve(this.order + 1);
        if (polynomial_comp.empty()){
            polynomial_terms.reserve(this.order + 1);
            for (int idx = 0; idx < this.order + 1; idx++)
            {
                std::function<T(T)> polynomial_callable = [=](T arg){return static_cast <T> (factorial_straight(idx + 1))};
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
        
        b_n.reserve(discont_idxs.size());
        heaviside_terms.reserve(discont_idxs.size());

        if (heaviside_comp.empty())
        {
            for (int idx = 0; idx < discont_idxs.size(); idx++)
            {
                std::function<T(T)> on_arg = [loc](T arg){return arg - loc};
                std::function<T(T)> heaviside_callable = [=](T arg){return static_cast <T> (factorial_straight(order)) *
                                                                    basisfunc::heaviside(arg - loc)};

                heaviside_terms.push_back(basisfunc::Monomial<T>(idx + 1, heaviside_callable, on_arg));
            }
            heaviside_terms.shrink_to_fit();
        }
        else
        {
            if (heaviside_comp.size() != discont_idxs.size())
                throw std::invalid_argument("Mismatching series length and a number of passed harmonics");
            heaviside_terms = heaviside_comp;
        }
    }
                        
    int getParamCount() const
    {
        return std::get<0>(comp_num) + std::get<1>(comp_num) + std::get<2>(comp_num);
    }

    std::function<T(T)> createCallable() const 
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

    // std::tuple<std::vector<std::function<T(T)>>, std::vector<T>> split_exp() const // PARAMREF(T), 
    // {
    //     std::vector<std::function<T(T)>> coeffs(A_n.size());
    //     std::vector<T> exponentials(A_n.size());
        
    //     for (basisfunc::Harmonic<T> const& harmonic : harmonic_terms)
    //     {
    //         auto [coeff, exp] = harmonic.split_exp();

    //         coeffs.push_back(coeff);
    //         exponentials.push_back(exp);
    //     }
    //     return {coeffs, exponentials}; // A_n, 
    // }

    T operator()(T arg) const
    {
        std::function<T(T)> callable_form = createCallable();
        return callable_form(arg);
    }

    // T operator()(T arg) const
    // {
    //     return (*this)(static_cast <std::complex<double>> arg);
    // }

    array::Array<T> operator()(array::Array<T> arg) const
    {
        std::function<T(T)> callable_form = createCallable();
        return arg.apply(callable_form);
    }


    // array::Array<T> operator()(array::Array<T> arg) const
    // {
    //     return (*this)(arg.to_complex());
    // }


    void setCoeffRef(PARAMREF(T)& parameters) // validate if references are neccessary PARAMREF(T) A_n, PARAMREF(T) a_n, PARAMREF(T) b_n
    {
        size_t const A_n_size = A_n.size();
        size_t const a_n_size = a_n.size();
        size_t const b_n_size = b_n.size();
        
        // Validate correctness of parameter setting
        A_n(parameters.begin(), parameters.begin() + A_n_size);
        a_n(parameters.begin() + A_n_size, parameters.begin() + A_n_size + a_n_size);
        b_n(parameters.begin() + A_n_size + a_n_size, parameters.end());
    }

    std::tuple<std::function<T(T)>, T, int> getFactor(int index, int diff_ord = 0)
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

    std::tuple<std::function<T(T)>, T, int> getHarmonicFactor(int index, int diff_ord = 0)
    {
        // TODO: In refactoring move to the corresponding class in basis.cpp file
        if (diff_ord == 0)
            return std::make_tuple(harmonic_terms[index].intrinsic_coeff, harmonic_terms[index].exponent, 0); // [](T arg){return static_cast<T> (1.)}
        else
            return std::make_tuple([diff_ord, exp=harmonic_terms[index].exponent, coeff=harmonic_terms[index].intrinsic_coeff]
                                   (T arg){return coeff(arg) * std::pow(exp, diff_ord)},
                                   harmonic_terms[index].exponent, 0);
    }

    std::tuple<std::function<T(T)>, T, int> getPolynomialFactor(int index, int diff_ord = 0)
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
                                       {return deriv_power_factors * coeff(arg)},
                                       0, polynomial_terms[index].power - diff_ord);
            }
            else
                return std::make_tuple([](T arg){return static_cast <T> (0.)}, 0, 0);
    }

    std::tuple<std::function<T(T)>, T, int> getHeavisideFactor(int index, int diff_ord = 0)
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
                                       {return deriv_power_factors * coeff(arg)},
                                       0, heaviside_terms[index].power - diff_ord);
            }
            else
                return std::make_tuple([](T arg){return static_cast <T> (0.)}, 0, 0);
    }

    // std::tuple<std::vector<T>, std::vector<T>> arg_diff_exp(T arg, int diff_order){
    //     int exp_size = harmonic_terms.size();
    //     std::vector<T> coeffs(exp_size), exponentials(exp_size);

    //     for (int term_idx = 0; term_idx < exp_size; term_idx++)
    //     {
    //         coeffs.push_back(std::pow(harmonic_terms[term_idx].exponent, diff_order) *
    //                          harmonic_terms[term_idx].intrinsic_coeff(arg));
    //         exponentials.push_back(harmonic_terms[term_idx].exponent);
    //     }
    //     return {coeffs, exponentials};
    // }

    // std::tuple<std::vector<T>, std::vector<int>> arg_diff_poly(int diff_order){
    //     int poly_size = polynomial_terms;
    //     std::vector<T> coeffs(poly_size);
    //     std::vector<int> exponentials(poly_size);

    //     for (int term_idx = 0; term_idx < exp_size; term_idx++)
    // }



    // std::tuple<std::vector<T>, int>               arg_diff_heaviside(int diff_order);

    // CorrectedFourierSeries<T> diff(){
    //     std::vector<basisfunc::Harmonic<T>> harmonic_derivatives(harmonic_terms.size());
    //     std::vector<basisfunc::Monomial<T>> monomial_derivatives(monomial_terms.size());
    //     std::vector<basisfunc::Monomial<T>> heaviside_derivatives(heaviside_terms.size());

    //     for (basisfunc::Harmonic<T>& term : harmonic_terms)
    //         harmonic_derivatives.push_back(term.diff());

    //     for (basisfunc::Monomial<T>& term : polynomial_terms)
    //         monomial_derivatives.push_back(term.diff());

    //     for (basisfunc::Monomial<T>& term : heaviside_terms)
    //         heaviside_derivatives.push_back(term.diff());
    // }

};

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
            if (term.var != var)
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


} // namespace gallite::basisfunc