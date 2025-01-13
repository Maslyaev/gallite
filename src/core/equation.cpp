#include <algorithm>
#include <functional>
#include <vector>
#include <map>
#include <string>
#include <tuple>
#include <numeric>

#include <array/array.hpp>
#include <array/linalg.hpp>

#include <basisfunc/prod.hpp>
#include <basisfunc/basis.hpp>
#include <basisfunc/fourier.hpp>
#include <core/operator.hpp>

# define PARAMREF(T) std::vector<std::reference_wrapper<std::complex<T>>>  // was std::complex<T> inside that neccessary
# define PARAMVEC(T) std::vector<std::complex<double>>

namespace gallite::equation{

template <typename T>
class Interface{
    private:
    std::map<char, fourier::CorrectedFourierSeries<T>> solution;

    public:
    Interface(std::vector<char> variables, std::vector<int> orders; std::vector<int> n_comp)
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

struct Domain{
    double left, right;
    std::vector<int> size;
    std::vector<array::Array<double>> grids;
    array::Array<double> discontinuities;
};

struct Solution{
    char var;
    int order;
    std::vector<PARAMREF(double)> parameters;
    fourier::CorrectedFourierSeries<double> series_representation;

    Solution(char var, int order, std::vector<PARAMREF(double)> parameters,
             std::vector<double> discont_loc, std::vector<std::complex<double>> freq)
    : parameters(parameters), var(var), order(order)
    {
        fourier::CorrectedFourierSeries<double> series_representation(var, order, discont_loc, 
                                                                      parameters.size(), freq);
        series_representation.set_coeffref(parameters);
    }

    std::complex<double> operator()(std::complex<double> arg){
        return series_representation(arg);
    }

    array::Array<std::complex<double>> operator()(array::Array<std::complex<double>> arg){
        return series_representation(arg);
    }

    std::complex<double> diff(double arg, int order){

    }
};

class Integrate
{
    private:
    std::vector<char> variables;
    // std::map<char, std::vector<PARAMVEC(double)>> solution_params; // , PARAMVEC(double), PARAMVEC(double)>
    // std::map<char, Equation> equations;
    std::map<char, Solution> solutions;

    std::vector<Equation> equations;

    std::vector<int> orders;
    int n_freq;
    std::vector<std::complex<double>> fourier_basis_freqs; // Define domain associated fourier basis declaration. 
    // array::Array<double> discontinuities;

    Domain domain;

    public:
    Integrate(Domain domain, int n_freq = 0)
    : n_freq(n_freq)
    {
        std::vector<std::complex<double>> fourier_basis_freqs(n_freq);
        for (int idx = 0; idx < n_freq; idx++)
            fourier_basis_freqs.push_back(1.* idx / domain.right);

    }

    // void set_domain(array::Array<double> grid, array::Array<double> discontinuities){
    //     if (grid.at(0) > grid.at(grid.size() - 1)){

    //     }
    // }

    PARAMREF(double) get_param_references(int include_fourier = 1, int include_poly = 1, int include_discr = 1){
        int total_param_num = 0;
        for (auto const& [key, solution] : solutions)
        {
            total_param_num += solution.parameters.at(0).size() * include_fourier +
                               solution.parameters.at(1).size() * include_poly +
                               solution.parameters.at(2).size() * include_discr;
        }

        PARAMREF(double) references(total_param_num);
        for (auto& [key, solution] : solutions) // is const here neccessary?
        {
            for (int param_idx = 0; param_idx < solution.parameters.at(0).size() * include_fourier; param_idx++)
                references.push_back(std::ref(solution.parameters.at(0)[param_idx])); // play with references to const/mut variables

            for (int param_idx = 0; param_idx < solution.parameters.at(1).size() * include_poly; param_idx++)
                references.push_back(std::ref(solution.parameters.at(1)[param_idx])); // play with references to const/mut variables
            
            for (int param_idx = 0; param_idx < solution.parameters.at(2).size() * include_discr; param_idx++)
                references.push_back(std::ref(solution.parameters.at(2)[param_idx])); // play with references to const/mut variables
        }
        return references;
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

        // for (auto const& [key, val] : solution_comps)
        // {
            
        // }
    }

    array::Array<std::complex<double>> values(prod::LegendrePoly<double> interp_polynomial, 
                                              int include_fourier, int include_poly, int include_discr){
        array::Array<std::complex<double>> values_output(0); 
        if (include_fourier)
        {
            // std::vector<int> f_discr_size = {,};
            array::Array<std::complex<double>> 
            discr_fourier = array::zeros<std::complex<double>>(n_freq * static_cast <int> (solutions.size()));

            // Check if all equations have to be scalarly-produced by all basis functions
            // for (int idx = 0; idx < n_freq * solution_params.size(); idx += solution_params.size())
        
            for (int idx = 0; idx < n_freq; idx++)
            {
                for (auto const& eq : equations)
                {
                    basisfunc::Harmonic<double> exponential_basis(fourier_basis_freqs[idx]);
                    discr_fourier.at(idx) = eq.dotprod(exponential_basis, interp_polynomial);
                }
            }
            values_output.append(discr_fourier);
        }

        if (include_poly)
        {
            array::Array<std::complex<double>> discr_poly(0); // = array::zeros<std::complex<double>>(p_discr_size);
            for (int var_idx = 0; var_idx < variables.size(); var_idx++)// (int const& order : orders)
            {
                array::Array<std::complex<double>> discr_poly_var{orders[var_idx] + 1};

                for (int poly_idx = orders[var_idx] + 1; poly_idx >= 0; poly_idx--)
                {
                    std::complex<double> higher_ord_term_sum(0, 0);
                    for (int higher_ord_idx = poly_idx; higher_ord_idx < orders[var_idx] + 1; higher_ord_idx++)
                        higher_ord_term_sum += discr_poly_var.at(higher_ord_idx) *
                                               std::pow(domain.right - domain.right, higher_ord_idx - poly_idx) /
                                               static_cast<std::complex<double>> (fourier::factorial_straight(higher_ord_idx -
                                                                                                              poly_idx + 1));

                    discr_poly_var.at(poly_idx) = // get parameter index
                                                  ((solutions[variables[var_idx]].diff(domain.right, poly_idx-1) -
                                                    solutions[variables[var_idx]].diff(domain.left, poly_idx-1)) /
                                                   (domain.right - domain.left) - higher_ord_term_sum);
                }
                discr_poly.append(discr_poly_var);
            }
            values_output.append(discr_poly);
        }

        if (include_discr)
        {
            double EPS = 1E-6;
            array::Array<std::complex<double>> discr_discontinuities(domain.discontinuities.size() * equations.size());
            for (int equation_idx = 0; equation_idx < equations.size(); equation_idx++)
            {
                for (int discr_idx = 0; discr_idx < domain.discontinuities.size(); discr_idx++)
                {
                    double disc_loc = domain.discontinuities[discr_idx];
                    discr_discontinuities[equation_idx * equations.size() + discr_idx] = equations[idx](disc_loc + EPS) - 
                                                                                         equations[idx](disc_loc - EPS);
                }
            }
            values_output.append(discr_discontinuities);          
        }
        return values_output;
    }    

    array::Array<std::complex<double>> jacobian(int include_fourier, int include_poly, int include_discr){

    for (int param_idx = 0; param_idx < 

    }

    void newton_raphson_solve(double eps, int epochs_max = 1E5, 
                              int include_fourier = 1, int include_poly = 1, int include_discr = 1){        
        PARAMREF(double) param_references = get_param_references(include_fourier, include_poly, include_discr);
        for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
        {
            std::vector<std::complex<double>> param_step = linalg::solve(this->jacobian(include_fourier, include_poly,
                                                                                        include_discr),
                                                                         this->values(include_fourier, include_poly,
                                                                                      include_discr)).to_vector();
            // TODO: define this->jacobian and this->values
            std::transform(param_references.begin(), param_references.end(),
                           param_step.begin(), param_references.begin(),
                           std::plus<std::complex<double>>()); // Verify correctness
            if (std::all_of(param_step.begin(), param_step.end(), [eps](std::complex<double> p){return std::abs(p) < eps;}))
            {
                break;
            }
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
    std::vector<int> deriv_keys; // Diff for ODE only
    std::vector<int> pow;
    std::vector<std::tuple<std::function<double(double)>, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives
    

    public:
    Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow, 
         std::tuple<double, std::function<double(double)>> coeff = {1., [=](double arg){return 1.;}})
    : vars(vars), deriv_keys(deriv_keys), pow(pow)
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
    // double arg shall be passed to the return val function or refactor to make it return double valued function. 
    {
        std::complex<double> gradval(0.0, 0.0);
        for (int term_idx = 0; term_idx < deriv_keys.size(); term_idx++)
        {
            // char term_key = ; // implement pseries dereferencing

            if (deriv_keys.at(term_idx) >= 1 && var == vars[term_idx]) // Why prev value was 2?
            {
                std::complex<double> termval(1.0, 0.0); 
                for (int factor_idx = 0; factor_idx < deriv_keys.size(); factor_idx++)
                {
                    if (factor_idx == term_idx)
                        continue;
                    termval *= pseries->at(deriv_keys.at(term_idx))(arg);
                }
                termval *= pseries->at(deriv_keys.at(term_idx)).differentiate(arg); // check args: deriv.at(term_idx)?
                gradval += termval;
            }
        }
        return gradval;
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