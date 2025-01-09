#include <functional>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include <array/array.hpp>
#include <basisfunc/prod.hpp>
#include <basisfunc/basis.hpp>
#include <basisfunc/fourier.hpp>
#include <core/operator.hpp>

# define PARAMREF(T) std::vector<std::reference_wrapper<std::complex<T>>>  // was std::complex<T> inside that neccessary
# define PARAMVEC(T) std::vector<std::complex<double>> 

namespace gallite::equation{

template <typename T>
class Solution{
    private:
    std::map<char, fourier::CorrectedFourierSeries<T>> solution;

    public:
    Solution(std::vector<char> variables, std::vector<int> orders; std::vector<int> n_comp)
    // : variables(variables)
    {
        // Insert solution declarations
    }

    array::Array<T> apply(array::Array<T> domain)
    {
        // std::function<T(T)> callable = Solution
        // return domain.apply()
    }
};


class Integrate
{
    private:

    std::map<char, std::tuple<PARAMVEC(double), PARAMVEC(double), PARAMVEC(double)>> solution_params;
    std::map<char, Equation> equations;
    std::vector<int> orders;
    int n_freq;
    array::Array<double> discontinuities;

    public:
    Integrate(int n_freq = 0)
    : n_freq(n_freq)
    {

    }

    void set_domain(array::Array<double> grid, array::Array<double> discontinuities){
        if (grid.at(0) > grid.at(grid.size() - 1)){

        }
    }

    // std::tuple<PARAMVEC(double), PARAMVEC(double), PARAMVEC(double)> get_initial_params(std::vector<op::BoundaryCond<double, double>> cond){
    //     for (op::BoundaryCond<double, double>& condition : cond){
    //         switch (condition.type())
    //         {
    //         case op::CondType::Dirichlet:
    //             if order
    //             break;
            
    //         default:
    //             break;
    //         }
    //     }  
    //     PARAMVEC(double) params = 
    // }  

    void solve(double right, int interp_points = 10, std::vector<op::BoundaryCond<double, double>> bconds ){
        prod::LegendrePoly<double> legendre_roots_gen(interp_points);
        legendre_roots_gen.shift_roots(0, right);

        for (auto const& [key, val] : solution_comps)
        {
            
        }
    }

    std::vector<std::function<double(std::vector<std::complex<double>>)>> get_funcs(){
        // Obtain vector of algebraic equations to solve instead of original DE
        std::vector<std::function<double(std::vector<std::complex<double>>)>> funcs;
        
        int poly_params_num = 0;
        for (int& ord : orders)
            poly_params_num += ord + 1;

        funcs.reserve((n_freq + discontinuities.size()) * solution_params.size() + poly_params_num);
        
        for (auto const& [var, equation] : equations)
        // int eq_idx = 0; eq_idx < this->solution_params.size(); eq_idx++
        {
            std::function<double(std::vector<std::complex<double>>)> 
            callable = [equation](std::vector<std::complex<double>> arg){
                equation.construct_discrepancy();
            };
            funcs.pop_back(callable)
        }
    }

    std::vector<std::function<double(std::vector<std::complex<double>>)>> get_jacobian()

};


class Equation
{
    std::vector<Term> terms;

    public:
    std::function<double(std::complex<double>)> 
    construct_discrepancy(std::tuple<PARAMVEC(double), PARAMVEC(double), PARAMVEC(double)> parameters) const
    {
        std::function<double(std::complex<double>)> discr_val = [terms = this->terms](){}
        return grad_comp
    }

    std::function<double(std::complex<double>)> 
    grad_comp(std::tuple<PARAMVEC(double), PARAMVEC(double), PARAMVEC(double)> parameters, int param_num) const
    {
        
        std::function<double(std::complex<double>)> grad_comp = [terms = this->terms](){}
        return 
    }

};

class Term
{
    double coeff_const_part;
    std::function<double(double)> coeff_eval_part; 
    std::map<char, fourier::CorrectedFourierSeries<double>> * pseries;

    std::vector<char> vars;
    std::vector<int> deriv; // Diff for ODE only
    std::vector<int> pow;
    std::vector<std::tuple<std::function<double(double)>, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives
    

    public:
    Term(std::vector<char> vars, std::vector<int> deriv, std::vector<int> pow, 
         std::tuple<double, std::function<double(double)>> coeff = {1., [=](double arg){return 1.;}})
    : vars(vars), deriv(deriv), pow(pow)
    {
        coeff_const_part = std::get<0>(coeff);
        coeff_eval_part = std::get<1>(coeff);
    }

    void set_pointer_to_series(std::map<char, fourier::CorrectedFourierSeries<double>>* pseries)
    {
        this->pseries = pseries;
    }

    std::function<std::complex<double>(double)> value() const // std::map<char, fourier::CorrectedFourierSeries<double>>& series
    {
        std::function<double(double)> coeff_full = [ccp = this->coeff_const_part, cep = this->coeff_eval_part](double arg){
                                                        return ccp * cep(arg);
                                                    };

        // std::map<char, fourier::CorrectedFourierSeries<double>> series = *pseries;
        return [coeff_full, pseries = this->pseries](double arg){
                                                                    std::complex<double> result = 1.;
                                                                    for (auto const& [key, val] : *pseries)
                                                                    {
                                                                        result *= val(arg);
                                                                    }
                                                                    result *= coeff_full(arg);
                                                                    return result;
                                                                };
    }

    std::complex<double> param_grad(double arg, int param_idx, char var) const 
    // std::function<(double)>
    // double arg shall be passed to the return val function or refactor to make it return double valued function. 
    {
        // std::vector<fourier::CorrectedFourierSeries<double>> term_f_series(deriv.size());
        std::complex<double> gradval(0.0, 0.0);
        for (int term_idx = 0; term_idx < deriv.size(); term_idx++)
        {
            // char term_key = ; // implement pseries dereferencing
            if (deriv.at(term_idx) >= 2 && var == vars[term_idx])
            {
                gradval += pseries->at(term_key).differentiate(deriv.at(term_idx));
            }
            elif 
            {
                gradval += pseries->at(term_key);
            }
        }
        fourier::term_deriv();
    }

    std::complex<double> dotprod(basisfunc::Harmonic<double> exp, 
                                //  std::map<char, fourier::CorrectedFourierSeries<double>>& series, 
                                 prod::LegendrePoly<double> polynomial) const
    {
        std::function<std::complex<double>(double)> exp_callable = [exp](double arg){return exp(arg);};
        return prod::gldotprod(exp_callable, this->value(series), polynomial);
    }
};



// class Equation
// {
//     private:
//     std::function<array::Array<double>(array::Array<double>)> 
    
//     public:
//     Equation();

//     void add_operator(std::map<std::string, std::tuple<double, std::vector<int>, std::vector<int>, std::vector<int>>> symb_form);


//     // ~equation();
// };

}