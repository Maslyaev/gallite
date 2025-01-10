#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
// #include 

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

# define PARAMREF(T) std::vector<std::reference_wrapper<std::complex<T>>> // Does T even work here?

namespace gallite::fourier{


int factorial_straight(int n){ // Remove into some file for better code usability?
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    int res = 1; 
    for (int i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}

constexpr double PI = 3.14159265358979323846;
// Add parent abstract class of basis functions

template <typename T>
array::Array<std::complex<T>> fft(array::Array<T> f, int n_freq, int s = 1){
    //simple fft implementation, improve by bitwise permutation addition, validate with 
    if(n_freq == 1)
    {
        array::Array<T> res{1};
        res.full(f[0]);
        return res;
    }
    else
    {
        int n_freq_half = static_cast <int> (std::floor(n_freq/2.));
        array::Array<T> res{0};
        res.append(fft(f[std::tuple(0, n_freq_half, 2*s)], n_freq_half, 2*s));
        res.append(fft(f[std::tuple(s, n_freq_half, 2*s)], n_freq_half, 2*s));
        for (int k = 0; k < n_freq_half - 1; k++)
        {
            T p = f[k];
            std::complex<T> q = std::exp(-2.*PI*i1 / N * k) * res[k+n_freq_half];
            res[k] = q + p;
            res[k + n_freq_half] = p - q;
            return res;
        }
    }
}

template <typename T>
array::Array<std::complex<T>> ifft(array::Array<std::complex<T>> f, int n_freq, int s){
    //simple ifft implementation, improve by bitwise permutation addition, validate with 
    if(n_freq == 1)
    {
        array::Array<std::complex<T>> res{1};
        res.full(f[0]);
        return res;         
    }
    else
    {
        int n_freq_half = static_cast <int> (std::floor(n_freq/2.));
        array::Array<std::complex<T>> res{0};
        res.append(fft(f[std::tuple(0, n_freq_half, 2*s)], n_freq_half, 2*s));
        res.append(fft(f[std::tuple(s, n_freq_half, 2*s)], n_freq_half, 2*s));
        for (int k = 0; k < n_freq_half - 1; k++)
        {
            T p = f[k];
            std::complex<T> q = 1./N * std::exp(2.*PI*i1 / N * k) * res[k+n_freq_half];
            res[k] = q + p;
            res[k + n_freq_half] = p - q;
            return res;
        }
    }
}



template <typename T>   // Validate T or std::complex<T> usage
class CorrectedFourierSeries { // : basisfunc::BasisFunction
    int order;

    std::vector<basisfunc::Harmonic<T>> harmonic_terms; // why there is an issue?
    std::vector<std::complex<T>> A_n;

    std::vector<basisfunc::Monomial<T>> polynomial_terms;
    std::vector<std::complex<T>> a_n;

    std::vector<basisfunc::Monomial<T>> heaviside_terms;
    std::vector<T> discont_loc; // projected discontinuities location 
    std::vector<std::complex<T>> b_n;

    // std::function<std::complex<T>(T)> callable_form;

    public:
    char var;

    CorrectedFourierSeries(){}

    CorrectedFourierSeries(char var, int order, std::vector<T> discont_loc, //std::vector<T>& grid, std::vector<T>& discont_idxs = {},
                           int fourier_trunk_num = 0,
                           std::vector<std::complex<T>> freq = {},                           
                           std::vector<basisfunc::Harmonic<T>> harmonic_comp = {},
                           std::vector<basisfunc::Monomial<T>> polynomial_comp = {},
                           std::vector<basisfunc::Monomial<T>> heaviside_comp = {},
                           )
    : var(var), order(order), discont_loc(discont_loc)
    {
        if (fourier_trunk_num == 0)
            fourier_trunk_num = grid.size(); // Possibly, use higher number of terms: 2*grid.size() + 1

        if(grid.front() != static_cast <T>(0) || grid.back() == static_cast <T>(0)){
            throw std::invalid_argument{"Incorrect grid passed: it must begin with 0 and end in x_0 != 0."};
        }

        A_n.reserve(fourier_trunk_num);
        if (harmonic_comp.empty()){
            harmonic_terms.reserve(fourier_trunk_num);
            for (int idx = 0; idx < fourier_trunk_num; idx++)
            {
                // std::function<T(T)> harmonic_callable = [=](T arg){return 1.};
                if (freq.size() == 0)
                    harmonic_terms.push_back(basisfunc::Harmonic<T>(1.* idx / grid.back()));
                else
                    harmonic_terms.push_back(basisfunc::Harmonic<T>(freq[idx]));                    
            }
            harmonic_terms.shrink_to_fit();
        }
        else
        {
            if (harmonic_comp.size() != fourier_trunk_num)
                throw std::invalid_argument('Mismatching series length and a number of passed harmonics');
            harmonic_terms = harmonic_comp;
        }

        a_n.reserve(this.eq_order + 1);
        if (polynomial_comp.empty()){
            polynomial_terms.reserve(this.eq_order + 1);
            for (int idx = 0; idx < this.eq_order + 1; idx++)
            {
                std::function<T(T)> polynomial_callable = [=](T arg){return static_cast <T> (factorial_straight(idx + 1))};
                polynomial_terms.push_back(basisfunc::Monomial<T>(idx + 1, polynomial_callable));
            }
            polynomial_terms.shrink_to_fit();
        }
        else
        {
            if (polynomial_comp.size() != this.eq_order + 1)
                throw std::invalid_argument('Mismatching series length and a number of passed polynomials');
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
                throw std::invalid_argument('Mismatching series length and a number of passed harmonics');
            heaviside_terms = heaviside_comp;
        }
    }

    std::function<std::complex<T>(T)> create_callable() const 
    {
        return [this](std::complex<T> arg){
                                std::complex<T> fourier_part = (static_cast <T> (0), static_cast <T> (0));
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

    std::complex<T> operator()(std::complex<T> arg) const
    {
        std::function<std::complex<T>(T)> callable_form = create_callable();
        return callable_form(arg);
    }

    std::complex<T> operator()(T arg) const
    {
        return (*this)(static_cast <std::complex<double>> arg);
    }

    array::Array<std::complex<T>> operator()(array::Array<std::complex<T>> arg) const
    {
        std::function<std::complex<T>(std::complex<T>)> callable_form = create_callable();
        return arg.apply(callable_form);
    }


    array::Array<std::complex<T>> operator()(array::Array<T> arg) const
    {
        return (*this)(arg.to_complex());
    }

    array::Array<std::complex<T>> grad(T arg){
        std::vector<T> res_vec;
        res_vec.reserve(A_n.size() + a_n.size() + b_n.size());
        for (int idx = 0; idx < A_n.size(); idx++)
            res_vec.push_back(A_n * harmonic_terms[idx].diff()(arg)); // std::exp(1i * exp_comp[idx] * arg)
        
        for (int idx = 0; idx < a_n.size(); idx++)
            res_vec.push_back(a_n * polynomial_terms[idx].diff()(arg));

        for (int idx = 0; idx < b_n.size(); idx++)
            res_vec.push_back(b_n * heaviside_terms[idx].diff()(arg));

        array::Array result(res_vec.size());
        result.from_vector(res_vec);
        return result;
    }

    array::Array<std::function<std::complex<T>(std::complex<T>)>> pgrad(T arg, bool full = false)
    {
        std::vector<std::complex<T>> res_vec();
        int grad_size = A_n.size();
        if (! full)
            grad_size += a_n.size() + b_n.size();

        res_vec.reserve(grad_size);
        for (int param_idx = 0; param_idx < grad_size; param_idx++) 
        {
            res_vec.push_back(pderiv(arg, param_idx));
        }
        res_vec.shrink_to_fit();
        return res_vec;
    }

    std::function<std::complex<T>(std::complex<T>)> pderiv(T arg, int param_idx)
    {
        if (param_idx < A_n.size())
            return harmonic_terms[param_idx](arg);
        else if (param_idx < A_n.size() + a_n.size())
            return polynomial_terms[param_idx - A_n.size() + 1](arg);
        else
            return heaviside_terms[param_idx - A_n.size() - a_n.size()](arg);
    }

    // array::Array<std::complex<T>>& get_harmonic_coeff()
    // {
    //     return &A_n;
    // }

    // array::Array<std::complex<T>>& get_poly_coeff()
    // {
    //     return &a_n;
    // }

    // array::Array<std::complex<T>>& get_heaviside_coeff()
    // {
    //     return &b_n;
    // }

    // std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> coeffref(){
    //     PARAMREF(T) A_n_refs(A_n.begin(), A_n.end());
    //     PARAMREF(T) a_n_refs(a_n.begin(), a_n.end());
    //     PARAMREF(T) b_n_refs(b_n.begin(), b_n.end());

    //     return A_n_refs;
    // }

    void set_coeffref(std::vector<PARAMREF(T)> parameters){ // validate if references are neccessary PARAMREF(T) A_n, PARAMREF(T) a_n, PARAMREF(T) b_n
        this->A_n = parameters.at(0);
        this->a_n = parameters.at(1);
        this->b_n = parameters.at(2);
    }


    CorrectedFourierSeries<T> diff(){
        std::vector<basisfunc::Harmonic<T>> harmonic_derivatives(harmonic_terms.size());
        std::vector<basisfunc::Monomial<T>> monomial_derivatives(monomial_terms.size());
        std::vector<basisfunc::Monomial<T>> heaviside_derivatives(heaviside_terms.size());

        for (basisfunc::Harmonic<T>& term : harmonic_terms)
            harmonic_derivatives.push_back(term.diff());

        for (basisfunc::Monomial<T>& term : polynomial_terms)
            monomial_derivatives.push_back(term.diff());

        for (basisfunc::Monomial<T>& term : heaviside_terms)
            heaviside_derivatives.push_back(term.diff());
    }

};

template <typename T>
T eval_term(std::vector<CorrectedFourierSeries<T>> terms, 
            std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params, T arg)
{
    T val = static_cast <T> (1.);
    for (CorrectedFourierSeries<T>& term : terms)
    {
        term.coeffref(std::get<0>(params), std::get<1>(params), std::get<2>(params));
        val *= term(arg);
    }
    return val;
}

template <typename T>
std::complex<T> term_deriv(std::vector<CorrectedFourierSeries<T>> terms, 
                           std::tuple<PARAMREF(T), PARAMREF(T), PARAMREF(T)> params,
                           T arg, char var, int param_idx)
{
    // TODO: Optimize calls of exponential due to higher cost of exp(a)*exp(b), than exp(a+b)
    std::complex<T> val;
    if (terms.size() == 2)    // T val = static_cast <T> (1.);
    {
        T deriv_val = static_cast <T> (0.);
        for (int term_idx = 0; term_idx < terms.size(); term_idx++) // CorrectedFourierSeries<T>& term : terms
        {
            if (term.var != var)
                continue; 
            terms.at(term_idx).set_coeffref(params);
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