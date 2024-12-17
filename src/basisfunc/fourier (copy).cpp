#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <complex>
// #include 

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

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



template <typename T>
class CorrectedFourierSeries { // : basisfunc::BasisFunction
    int order;

    std::vector<T> discont_loc; // projected discontinuities location 
    // std::vector<std::complex<T>> exp_comp;

    std::vector<std::function<T(T)>> basis_multipliers;

    std::vector<basisfunc::Harmonic<T>> harmonic_terms; // why there is an issue?
    std::vector<T> A_n;

    std::vector<basisfunc::Monomial<T>> polynomial_terms;
    std::vector<T> a_n;

    std::vector<basisfunc::Monomial<T>> heaviside_terms;
    std::vector<T> b_n;

    std::function<std::complex<T>(T)> callable_form;

    public:
    CorrectedFourierSeries(int order, std::vector<T>& grid, std::vector<T>& discont_idxs,
                           std::vector<std::function<std::complex<T>(std::complex<T>)>> multiplers = {},
                           std::vector<std::function<std::complex<T>(std::complex<T>)>> basis_func = {})
    : order(order), basis_multipliers(multiplers) //, discontinuities{discontinuities}
    { // add domain definition?
        int fourier_trunk_num = grid.size(); // Possibly, use higher number of terms: 2*grid.size() + 1
        A_n.reserve(fourier_trunk_num);
        exp_comp.reserve(fourier_trunk_num);

        a_n.reserve(this.eq_order + 1);
        b_n.reserve(discont_idxs.size());

        if(grid.front() != static_cast <T>(0) || grid.back() == static_cast <T>(0)){
            throw std::invalid_argument{"Incorrect grid passed: it must begin with 0 and end in x_0 != 0."};
        }

        discont_loc.reserve(discont_idxs.size());
        for (int & discont_idx : discont_idxs)
            discont_loc.push_back(grid.at(discont_idx));

        discont_loc.shrink_to_fit();

        for (int grid_idx = 0; grid_idx < grid.size(); ++grid_idx)
            exp_comp.push_back(static_cast <std::complex<T>> (1i * 2. * grid_idx * PI / grid.back()));

        if (basis_func.empty())
        {
            basis.reserve(order)
        }
    }

    void set_parameters(std::vector<T>& A, std::vector<T>& a, std::vector<T>& b){
        if (A.size() != A_n.size() || a.size() != a_n.size() || b.size() != b_n.size()){
            throw std::invalid_argument{"Mismatching lengths of passed vectors with arguments"};
        }
        A_n = A;
        a_n = a;
        b_n = b;

        callable_form = create_callable();        
    }

    std::function<std::complex<T>(T)> create_callable() const 
    {
        return [this](T arg){
                                std::complex<T> fourier_part = (static_cast <T> (0), static_cast <T> (0));
                                for (int idx = 0; idx < this->A_n.size(); idx++)
                                    fourier_part += this->A_n[idx] * std::exp(this->exp_comp[idx] * arg); 

                                T polynomial_part = static_cast <T> (0);
                                for (int idx = 0; idx < this->a_n.size(); idx++)
                                    polynomial_part += this->a_n[idx] / static_cast <T> (factorial_straight(idx + 1)) *
                                                       std::pow(arg, idx + 1);

                                T discont_part = static_cast <T> (0);
                                for (int idx = 0; idx < this->b_n.size(); idx++)
                                    discont_part += b_n[idx] * std::pow((arg - this->discont_loc[idx]), order) / 
                                                    static_cast <T> (factorial_straight(order)) *
                                                    heaviside(arg - this->discont_loc[idx]);

                                return fourier_part + polynomial_part + discont_part;
                            };
    }

    std::complex<T> get_multipliers(std::complex<T> arg, int idx) const
    {
        if (basis_multipliers.empty())
        {
            return std.complex(static_cast <T> (1), static_cast <T> (0));
        }
        else
        {
            return basis_multipliers[idx](arg);
        }
    }

    std::complex<T> operator()(T arg){
        return callable_form(arg);
    }

    array::Array<std::complex<T>> operator()(array::Array<T> arg){
        return arg.apply(callable_form);
    }

    array::Array<std::complex<T>> grad(T arg){
        std::vector<T> res_vec;
        res_vec.reserve(A_n.size() + a_n.size() + b_n.size());
        for (int idx = 0; idx < A_n.size(); idx++)
            res_vec.push_back(std::exp(1i * exp_comp[idx] * arg));
        
        for (int idx = 0; idx < a_n.size(); idx++)
            res_vec.push_back(std::pow(arg, idx+1) / static_cast <T> (factorial_straight(idx+1)));

        for (int idx = 0; idx < b_n.size(); idx++)
            res_vec.push_back(std::pow(arg - discont_loc[idx], order) / static_cast <T> (factorial_straight(order))) * 
            heaviside(arg - discont_loc[idx]);

        array::Array result(res_vec.size());
        result.from_vector(res_vec);
        return result;
    }

    // template <> // implement template
    array::Array<std::function<std::complex<T>(std::complex<T>)>> pgrad(T arg, bool full = false)
    {
        std::vector<std::complex<T>> res_vec();
        int grad_size = A_n.size();
        if (! full)
            grad_size += a_n.size() + b_n.size();

        res_vec.reserve(grad_size);
        // loop over param idxes
        for (int param_idx = 0; param_idx < grad_size; param_idx++) 
        {
            if (param_idx < A_n.size())
                res_vec.push_back(std::exp(this->exp_comp[idx] * arg));
            else if (param_idx < A_n.size() + a_n.size())
                res_vec.push_back(std::pow(arg, param_idx - A_n.size() + 1) / 
                                  static_cast <T> (factorial_straight(param_idx - A_n.size() + 1)));
            else
                res_vec.push_back(std::pow((arg - this->discont_loc[param_idx - A_n.size()]), order) / 
                                  static_cast <T> (factorial_straight(order)) *
                                  heaviside(arg - this->discont_loc[param_idx - A_n.size()]));

        }
        res_vec.shrink_to_fit();
        return res_vec;
    }

    CorrectedFourierSeries<T> operator+(CorrectedFourierSeries<T>& other){
        if (this->basis_multipliers.size() == other.basis_multipliers.size())
        {
            if (this->basis_multipliers.empty())
                std::vector<std::function<std::complex>> coeff_mult = {};
            else
            {
                int size = this->basis_multipliers.size();
                std::vector<std::function<std::complex<T>(std::complex<T>)>> coeff_mult;
                coeff_mult.reserve(size);
                for (int idx = 0; idx < size; idx++)
                {
                    auto func = [this_c = this->coeff_mult[idx], other_c = other.coeff_mult[idx]](std::complex<T> arg)
                    {
                        return this_c(arg) + other_c(arg);  
                    };
                    coeff_mult.push_back(func);
                }
            }
        }
        else if (this->basis_multipliers.empty())
        {
            int size = other.basis_multipliers.size();
            std::vector<std::function<std::complex<T>(std::complex<T>)>> coeff_mult;
            coeff_mult.reserve(size);
            for (int idx = 0; idx < size; idx++)
            {
                auto func = [other_c = other.coeff_mult[idx]](std::complex<T> arg)
                {
                    return static_cast <T> (1.) + other_c(arg);  
                }
                coeff_mult.push_back(func);
            }
        }
        else if (other.basis_multipliers.empty())
        {
            int size = this->basis_multipliers.size();
            std::vector<std::function<std::complex<T>(std::complex<T>)>> coeff_mult;
            coeff_mult.reserve(size);
            for (int idx = 0; idx < size; idx++)
            {
                auto func = [this_c = this->.coeff_mult[idx]](std::complex<T> arg)
                {
                    return static_cast <T> (1.) + this_c(arg);  
                };
                coeff_mult.push_back(func);
            }
        }
        else
        {
            throw std::runtime_error('Two funcs, represented by corrected Fourier series have different num of basis func.');
        }

        CorrectedFourierSeries<T> result{};


    }

};

    
} // namespace gallite::basisfunc