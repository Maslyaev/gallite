#include <algorithm>
#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <numeric>
#include <utility>

#include <array/array.hpp>
#include <array/linalg.hpp>

#include <basisfunc/prod.hpp>
#include <basisfunc/basis.hpp>
#include <basisfunc/fourier.hpp>
#include <core/operator.hpp>

#define COMPLEX_TO_COMPLEX_LAMBDA std::function<std::complex<double>(std::complex<double>)>
#define PARAMREF(T) std::vector<std::reference_wrapper<T>> // was std::complex<T> inside that neccessary
#define PARAMVEC(T) std::vector<T>
#define index2d std::tuple<int, int>
#define param_triplet std::tuple<char, int, int>

namespace gallite::equation{

constexpr std::complex<double> I1(0., 1.);

template<typename RangeType> // , typename OutputIteratorInserter
std::vector<RangeType> cartprod_by_elem(std::vector<RangeType> const &r1, RangeType const &r2)
{
    // Modified tool from reference in https://stackoverflow.com/questions/29451291/cartesian-product-in-c
    std::vector<RangeType> res;
    auto inserter = std::back_inserter(res);
    for (auto i = std::begin(r1); i < std::end(r1); ++i) 
    {
        for (auto j = std::begin(r2); j < std::end(r2); ++j)
        {
            RangeType cur_elem = *i;
            cur_elem.push_back(*j);
            *inserter++ = cur_elem;
        }
    }
    return res;
}

template <typename RangeType>
std::vector<RangeType> cartesian_product(std::vector<RangeType> const &args)
{
    std::vector<RangeType> res;
    for (auto const& elem : args[0])
    {
        RangeType elem_vectorized = {elem};
        res.push_back(elem_vectorized);        
    }
    for (auto arg_pointer = std::begin(args) + 1; arg_pointer < std::end(args); ++arg_pointer)
        res = cartprod_by_elem(res, *arg_pointer);
    return res;
}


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

    Domain(){}
    
};

struct Solution{
    char var;
    int order;
    std::map<char, PARAMREF(std::complex<double>)> parameters;
    fourier::CorrectedFourierSeries<std::complex<double>, double> series_representation;

    Solution(char var, int order, std::map<char, PARAMREF(std::complex<double>)> parameters,
             std::vector<double> discont_loc, std::vector<std::complex<double>> freq)
    : parameters(parameters), var(var), order(order)
    {
        fourier::CorrectedFourierSeries<std::complex<double>, double> series_representation(var, order, discont_loc, 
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

    PARAMREF(std::complex<double>) get_param_references(int include_fourier = 1, int include_poly = 1, int include_discont = 1){
        int total_param_num = 0;
        for (auto const& [key, solution] : solutions)
        {
            total_param_num += solution.parameters.at(0).size() * include_fourier +
                               solution.parameters.at(1).size() * include_poly +
                               solution.parameters.at(2).size() * include_discont;
        }

        PARAMREF(std::complex<double>) references(total_param_num);
        for (auto& [key, solution] : solutions) // is const here neccessary?
        {
            for (int param_idx = 0; param_idx < solution.parameters.at(0).size() * include_fourier; param_idx++)
                references.push_back(std::ref(solution.parameters.at(0)[param_idx])); // play with references to const/mut variables

            for (int param_idx = 0; param_idx < solution.parameters.at(1).size() * include_poly; param_idx++)
                references.push_back(std::ref(solution.parameters.at(1)[param_idx])); // play with references to const/mut variables
            
            for (int param_idx = 0; param_idx < solution.parameters.at(2).size() * include_discont; param_idx++)
                references.push_back(std::ref(solution.parameters.at(2)[param_idx])); // play with references to const/mut variables
        }
        return references;
    }


    void solve(double right, int interp_points = 10, std::vector<op::BoundaryCond<double, double>> bconds ){
        prod::LegendrePoly<double> legendre_roots_gen(interp_points);
        legendre_roots_gen.shift_roots(0, right);

        // for (auto const& [key, val] : solution_comps)
        // {
            
        // }
    }

    array::Array<std::complex<double>> values(prod::LegendrePoly<double> interp_polynomial, 
                                              int include_fourier, int include_poly, int include_discont){
        array::Array<std::complex<double>> values_output(0); 
        if (include_fourier)
        {
            // std::vector<int> f_discr_size = {static_cast <int> (n_freq * solutions.size()),};
            array::Array<std::complex<double>> 
            discr_fourier = array::zeros<std::complex<double>>({static_cast <int> (n_freq * solutions.size()),});

            // Check if all equations have to be scalarly-produced by all basis functions
            // for (int idx = 0; idx < n_freq * solution_params.size(); idx += solution_params.size())
        
            for (int idx = 0; idx < n_freq; idx++)
            {
                for (auto const& eq : equations)
                {
                    basisfunc::Harmonic<std::complex<double>> exponential_basis(fourier_basis_freqs[idx]);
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

        if (include_discont)
        {
            double EPS = 1E-6;
            array::Array<std::complex<double>> discr_discontinuities(domain.discontinuities.size() * equations.size());
            for (int equation_idx = 0; equation_idx < equations.size(); equation_idx++)
            {
                for (int discont_idx = 0; discont_idx < domain.discontinuities.size(); discont_idx++)
                {
                    double disc_loc = domain.discontinuities.at(discont_idx);
                    int discr_pos = equation_idx * equations.size() + discont_idx;
                    discr_discontinuities.at(discr_pos) = equations[equation_idx](disc_loc + EPS) - 
                                                          equations[equation_idx](disc_loc - EPS);
                }
            }
            values_output.append(discr_discontinuities);
        }
        return values_output;
    }    

    array::Array<std::complex<double>> jacobian(int include_fourier = 1, int include_poly = 1, int include_discont = 1){
    int fourier_idx_num = include_fourier * n_freq * solutions.size();
    int poly_idx_num    = include_poly * std::reduce(orders.begin(), orders.end()) + orders.size();
    int discont_idx_num = include_discont * domain.discontinuities.size();
    int dim = fourier_idx_num + poly_idx_num + discont_idx_num;

    // Declare span indexes
    std::vector<int> shape = {dim, dim};
    array::Array<std::complex<double>> jacobian_res(shape); 
    for (int fparam_idx = 0; fparam_idx < fourier_idx_num; fparam_idx++)
    {
        for (int fdiscr_idx = 0; fdiscr_idx < fourier_idx_num; fdiscr_idx++)
        {            
            // index2d fparam_idx(fparam_idx, fdiscr_idx);
            int eq_idx = static_cast <int> (fparam_idx/n_freq); 
            int harmonic_idx = fparam_idx % n_freq;

            basisfunc::Harmonic<std::complex<double>> exponential_basis_func(fourier_basis_freqs[harmonic_idx]);
            std::complex<double> component_value(0., 0.);
            if (include_fourier)
            {
                for (Term const& term : equations[eq_idx].terms)
                {
                    component_value += term.get_diff();
                }

            }
            jacobian_res.at({fparam_idx, fdiscr_idx}) = equations[eq_idx].()
            
        }
    }

    }

    void newton_raphson_solve(double eps, int epochs_max = 1E5, 
                              int include_fourier = 1, int include_poly = 1, int include_discont = 1){        
        PARAMREF(std::complex<double>) param_references = get_param_references(include_fourier, include_poly, include_discont);
        for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
        {
            std::vector<std::complex<double>> param_step = linalg::solve(this->jacobian(param_references include_fourier, include_poly,
                                                                                        include_discont),
                                                                         this->values(include_fourier, include_poly,
                                                                                      include_discont)).to_vector();
            // TODO: define this->jacobian and this->values
            std::transform(param_references.begin(), param_references.end(),
                           param_step.begin(), param_references.begin(),
                           std::plus<std::complex<double>>());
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

        funcs.reserve((n_freq + domain.discontinuities.size()) * solution_params.size() + poly_params_num);
        
        for (Equation const&  equation : equations)
        // int eq_idx = 0; eq_idx < this->solution_params.size(); eq_idx++
        {
            std::function<double(std::vector<std::complex<double>>)> 
            callable = [equation](std::vector<std::complex<double>> arg){
                equation.construct_discrepancy();
            };
            funcs.pop_back(callable)
        }
    }

    // std::vector<std::function<double(std::vector<std::complex<double>>)>> get_jacobian()

};


class Equation
{
    std::vector<Term> terms; 
    std::vector<std::vector<char>> params_occurence;
    public:    

    using iterator = Term*;
    iterator begin() {return terms.data();}
    iterator end() {return terms.data() + terms.size();}

    using const_iterator = Term const*;
    const_iterator begin() const {return terms.data();}
    const_iterator end() const {return terms.data() + terms.size();}

    Equation(std::vector<Term> terms)
    : terms(terms)
    {
        params_occurence.reserve(terms.size()); // Detect parameter occurence in equation
        for (Term const& term : terms)
        {
            std::pair<std::vector<char>, std::vector<int>> term_vec = term.getFactorKeys();

            std::sort(term_vec.first.begin(), term_vec.first.end(),
                      [](unsigned char c1, unsigned char c2){ return std::tolower(c1) < std::tolower(c2);});            
            if (std::find(params_occurence.begin(), params_occurence.end(), term_vec.first) == params_occurence.end())
                params_occurence.push_back(term_vec.first);
        }
        params_occurence.shrink_to_fit();
    }

    int paramDependentMultiplierCount()
    {
        return params_occurence.size();
    }

    std::vector<std::vector<std::pair<char, int>>> getParametersKeys(int param_num)
    {
        std::vector<std::vector<std::pair<char, int>>> keys;
        for (std::vector<char> const& vec : params_occurence)
        {
            std::vector<std::vector<std::pair<char, int>>> param_keys;
            for (char var : vec)// (auto var_idx = vec.begin(); var_idx != vec.end(); var_idx++)
            {
                std::vector<std::pair<char, int>> var_param_keys;
                for (int idx_coef = 0; idx_coef < param_num; idx_coef++)
                {
                    std::pair<char, int> pair = std::make_pair(var, idx_coef);
                    // std::vector<std::pair<char, int>> single_param_pair_vec = {pair};
                    var_param_keys.push_back(pair);
                }
                param_keys.push_back(var_param_keys);
            }
            param_keys = cartesian_product(param_keys);

            keys.insert(keys.end(), param_keys.begin(), param_keys.end());
        }
        return keys;
    }

    std::vector<std::complex<double>> getParamMultipliers(basisfunc::Harmonic<std::complex<double>>& basis_exp,
                                                          std::map<char, 
                                                                   fourier::CorrectedFourierSeries<std::complex<double>, double>>& series, // Code swell
                                                          std::vector<std::vector<std::pair<char, int>>>& keys,
                                                          prod::LegendrePoly<std::complex<double>>& integration_polynomial
                                                          ) const
    {
        std::vector<std::complex<double>> output(keys.size(), static_cast <std::complex<double>> (0.));
        for (Term const& term : terms)
        {
            std::pair<std::vector<char>, std::vector<int>> term_info = term.getFactorKeys();
            
            std::vector<std::vector<std::pair<char, int>>> mentioned_terms;
            for (char key : term_info.first)
            {
                int params_num = std::get<0>(series.at(key).comp_num);
                std::vector<std::pair<char, int>> term_params_keys_matched(params_num);
                for (int param_idx = 0; param_idx < params_num; param_idx++)
                    term_params_keys_matched[params_num] = std::make_pair(key, param_idx);
                mentioned_terms.push_back(term_params_keys_matched);
            }
            mentioned_terms = cartesian_product(mentioned_terms); // reassure 

            for (auto const& term_repr_for_parsing : mentioned_terms)
            {
                std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs = {};
                std::complex<double> exponential = basis_exp.exponent;
                int power = 0;

                for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
                {
                    std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, std::complex<double>, int> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));

                    intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                    exponential += std::get<1>(factor_eval_parts);
                    power += std::get<2>(factor_eval_parts);
                }

                COMPLEX_TO_COMPLEX_LAMBDA eval_fun = [intrinsic_coeffs, exponential, power](std::complex<double> arg)
                                                     {
                                                        std::function<std::complex<double>(std::complex<double>, 
                                                                                           COMPLEX_TO_COMPLEX_LAMBDA)> 
                                                        accfunc = [arg](std::complex<double> accval, 
                                                                        COMPLEX_TO_COMPLEX_LAMBDA next_func)
                                                                  {
                                                                    return accval * next_func(arg);
                                                                  };
                                                        std::complex<double> coeff_val = std::accumulate(intrinsic_coeffs.begin(),
                                                                                                         intrinsic_coeffs.end(), 
                                                                                                         std::complex(1., 0.), 
                                                                                                         accfunc);
                                                        return coeff_val * std::exp(exponential * arg) * std::pow(arg, power);
                                                     };
                 
                int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();
                output[multiplier_idx] += prod::integrate(eval_fun, integration_polynomial); 
            }
        }
    }

    // std::function<double(std::complex<double>)> 
    // construct_discrepancy(std::map<char, PARAMVEC(double)> parameters) const
    // {
    //     std::function<double(std::complex<double>)> discr_val = [terms = this->terms](){};
    //     return grad_comp;
    // }

    // std::function<double(std::complex<double>)> 
    // grad_comp(std::tuple<PARAMVEC(double), PARAMVEC(double), PARAMVEC(double)> parameters, int param_num) const
    // {
        
    //     std::function<double(std::complex<double>)> grad_comp = [terms = this->terms](){};
    //     return 
    // }

};


struct Term
{
    std::complex<double> coeff_const_part;
    COMPLEX_TO_COMPLEX_LAMBDA coeff_eval_part; 
    std::map<char, fourier::CorrectedFourierSeries<std::complex<double>, double>>* pseries;

    std::vector<char> vars;
    std::vector<int> deriv_keys; // Diff for ODE only
    std::vector<int> pow;
    std::vector<std::tuple<std::function<double(double)>, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives

    // public:
    Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow, 
         std::tuple<std::complex<double>, COMPLEX_TO_COMPLEX_LAMBDA>
         coeff = {static_cast <std::complex<double>> (1.), [=](std::complex<double> arg){return 1.;}})
    : vars(vars), deriv_keys(deriv_keys), pow(pow)
    {
        coeff_const_part = std::get<0>(coeff);
        coeff_eval_part = std::get<1>(coeff);
    }

    std::pair<std::vector<char>, std::vector<int>>  getFactorKeys() const // output as variable - deriv order 
    {
        std::vector<char> resulting_factors(std::reduce(pow.begin(), pow.end()));
        std::vector<int>  resulting_deriv_ords(std::reduce(pow.begin(), pow.end()));
        int outer_idx = 0; // A workaround, TODO: less code swell 
        for (int term_var_idx = 0; term_var_idx < vars.size(); term_var_idx++)
        {
            for (int internal_pow = 0; internal_pow < pow[term_var_idx]; internal_pow++)
            {
                resulting_factors.at(outer_idx) = vars[term_var_idx];
                resulting_deriv_ords.at(outer_idx) = deriv_keys[term_var_idx];
                outer_idx++;
            }
        }       
        return std::make_pair(resulting_factors, resulting_deriv_ords);
    }

    void set_pointer_to_series(std::map<char, fourier::CorrectedFourierSeries<std::complex<double>, double>>* pseries)
    {
        this->pseries = pseries;
    }

    std::function<std::complex<double>(double)> value() const // std::map<char, fourier::CorrectedFourierSeries<double>>& series
    {
        COMPLEX_TO_COMPLEX_LAMBDA coeff_full = [ccp = this->coeff_const_part, 
                                              cep = this->coeff_eval_part]
                                              (std::complex<double> arg)
                                              {
                                                  return ccp * cep(arg);
                                              };

        // std::map<char, fourier::CorrectedFourierSeries<double>> series = *pseries;
        return [coeff_full, pseries = this->pseries]
               (std::complex<double> arg)
               {
                    std::complex<double> result = 1.;
                    for (auto const& [key, val] : *pseries)
                    {
                        result *= val(arg);
                    }
                    result *= coeff_full(arg);
                    return result;
                };
    }

    std::complex<double> discr_derivative(basisfunc::Harmonic<std::complex<double>> basis_exponential, 
                                          char deriv_var, int param_idx) const
    {
        if (std::find(vars.begin(), vars.end(), deriv_var) == vars.end())
        {
            return std::complex(0., 0.);
        }

        std::complex<double> deriv_sum(0., 0.);
        // std::vector<COMPLEX_TO_COMPLEX_LAMBDA> res_coeff_funcs(vars.size()+1);

        // COMPLEX_TO_COMPLEX_LAMBDA coeff = basis_exponential.intrinsic_coeff;
        std::complex<double> basis_exp = basis_exponential.exponent;

        for (int var_idx = 0; var_idx < vars.size(); var_idx++)
        {   
            if (vars[var_idx] == deriv_var)
            {
                auto [coeff, exp] = *pseries->at(vars[var_idx]).diff(deriv_keys[vars[var_idx]]);
                exp += basis_exp;
                for (int var_internal_idx = 0; var_internal_idx < vars.size(); var_internal_idx++)
                {
                    if (var_internal_idx == var_idx)
                        continue;
                    auto [cur_coeff, cur_exp] = *pseries->at(vars[var_internal_idx]).diff(deriv_keys[vars[var_internal_idx]]);
                    coeff *= coeff;
                    exp += cur_exp;

                    res_coeff_funcs.push_back();
                }
            }

        }
    }

    // std::complex<double> param_grad(double arg, int param_idx, char var) const 
    // // double arg shall be passed to the return val function or refactor to make it return double valued function. 
    // {
    //     std::complex<double> gradval(0.0, 0.0);
    //     for (int term_idx = 0; term_idx < deriv_keys.size(); term_idx++)
    //     {
    //         // char term_key = ; // implement pseries dereferencing

    //         if (deriv_keys.at(term_idx) >= 1 && var == vars[term_idx]) // Why prev value was 2?
    //         {
    //             std::complex<double> termval(1.0, 0.0); 
    //             for (int factor_idx = 0; factor_idx < deriv_keys.size(); factor_idx++)
    //             {
    //                 if (factor_idx == term_idx)
    //                     continue;
    //                 termval *= pseries->at(deriv_keys.at(term_idx))(arg);
    //             }
    //             termval *= pseries->at(deriv_keys.at(term_idx)).differentiate(arg); // check args: deriv.at(term_idx)?
    //             gradval += termval;
    //         }
    //     }
    //     return gradval;

    std::complex<double> dotprod(basisfunc::Harmonic<double> exp, 
                                //  std::map<char, fourier::CorrectedFourierSeries<double>>& series, 
                                 prod::LegendrePoly<double> polynomial) const
    {
        std::function<std::complex<double>(double)> exp_callable = [exp](double arg){return exp(arg);};
        return prod::gldotprod(exp_callable, this->value(series), polynomial);
    }
};


template <typename T>
class Discrepancy{
    std::function<T(std::map<char, PARAMREF(T)>)> eval_lambda; 
    std::unordered_map<std::pair<char, int>, std::function<T(std::map<char, PARAMREF(T)>)>> grad_lambdas;
    // Discrepancy(Equation input_equation) = 0;

    public:
    T eval(std::map<char, PARAMREF(T)> parameters)
    {
        return this->eval_lambda(parameters);
    }

    T diff(std::map<char, PARAMREF(T)> parameters, std::pair<char, int> param_idx)
    {
        return this->grad_lambdas.at(param_idx)(parameters);
    }
};



template <typename T>
class OperatorDiscrepancy : Discrepancy<T>{
    T precalculated_additive = static_cast <T> (0);
    // Make all parameters, that appear outside of specific functions of input params (i.e. sin(x)),
    // match an element here for multiplication.
    std::vector<T> precalculated_multipliers; 
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMREF(T)>)>> unrewritable_parts;

    // std::vector<std::tuple<char, int, bool, std::function<T(T)>>> precalc_info;
    // UNUSED: FORMAT: variable key - param index - non default eval func - eval function on variable representation
    // variable key '0' represents static value factors, having no dependent variables inside

    public:
    OperatorDiscrepancy(basisfunc::Harmonic& basis_harmonic, Equation input_equation, 
                        std::vector<T> precalculated_multipliers) // , int intermed_vals_num
    // : precalculated_multipliers(precalculated_multipliers)
    {
        // int intermed_vals_num = std::reduce(input_equation.begin(), input_equation.end(), 
                                            // 0, [](int x, Term const y){return x + y.intermed_var_num();});
        int precalculated_multipliers_num = Equation.paramDependentMultiplierCount(); // TODO: more fancy naming

        // this->precalculated_multipliers.reserve(precalculated_multipliers_num);

        this->parameters_keys = Equation.getParametersKeys();

        setEvalLambda();

        int total_params_num = std::accumulate(Equation.parameters, Equation.parameters, 0, // TODO: check eq params selection  
                                               [](const int previous, const std::pair<const char, int>& p)
                                               {return previous + p.second;});

        setGradLambdas(total_params_num);
    }

    void setEvalLambda()
    {
        if (precalculated_multipliers.size() != parameters_keys.size())
            throw std::runtime_error{"Mismatch of param multipliers & their keys."};
        this->eval_lambda = [precalculated_additive, precalculated_multipliers, parameters_keys, unrewritable_parts]
                            (std::map<char, PARAMREF(T)> parameters)
                            {
                                T value = precalculated_additive;
                                for (int precalc_idx = 0)
                                {
                                    T params_vals = static_cast <T> (1.);
                                    for (auto const& [var, param_idx] : parameters_keys)
                                        params_vals *= parameters.at(var).at(param_idx);

                                    value += precalculated_multipliers.at(precalc_idx) * params_vals;
                                }
                                // for (auto const& func : unrewritable_parts) TODO: implement arbitrary funcs on arguments
                                //     value += func(parameters);              TODO: currently just a placeholder
                                return value;
                            }
    }

    void setGradLambdas(int param_num)
    {
        this->grad_lambdas.reserve(param_num);

        for (int deriv_param_idx = 0; deriv_param_idx < param_num; deriv_param_idx++)
        {
            grad_lambdas.push_back(partialDeriv(deriv_param_idx));
        }
    }

    std::function<T(std::map<char, PARAMREF(T)> parameters)> partialDeriv(std::pair<char, int> deriv_param_idx)
    {
        return [precalculated_multipliers, parameters_keys, unrewritable_parts, deriv_param_idx]
               (std::map<char, PARAMREF(T)> parameters)
               {
                    T sum = static_cast <T> (0.);
                    for (int multipl_idx = 0; multipl_idx < parameters_keys.size(); multipl_idx++)
                    {
                        T multipler_based_sum = static_cast <T> (0.);
                        for (int param_idx = 0; param_idx < parameters_keys[multipl_idx]; param_idx++)
                        {
                            if (parameters_keys[multipl_idx][param_idx].first != deriv_param_idx.first ||
                                parameters_keys[multipl_idx][param_idx].second != deriv_param_idx.second)
                                continue;
                            
                            T multiplier_val = precalculated_multipliers[multipl_idx];
                            for (int other_param_idx = 0; other_param_idx < parameters_keys[multipl_idx]; other_param_idx++)
                            {
                                if (other_param_idx == param_idx)
                                    continue;
                                std::pair<char, int> other_param_key = parameters_keys[multipl_idx][other_param_idx];
                                multiplier_val *= parameters.at(other_param_key.first).at(other_param_key.second);
                            }
                            multipler_based_sum += multiplier_val; 
                        }
                        sum += multipler_based_sum;
                    }
                    return sum;
               }
    }
};


template <typename T>
class ConsistencyDiscrepancy : Discrepancy<T>{
    public:
    ConsistencyDiscrepancy(Equation input_equation)
    // TODO: add logic

};


template <typename T>
class HeavisideDiscrepancy : Discrepancy<T>{
    // TODO: add logic
};


class DerivFactor{
    fourier::CorrectedFourierSeries<std::complex<double>, double>* series;
    char var;
    int deriv_key;
    int pow;
    COMPLEX_TO_COMPLEX_LAMBDA func_on_factor;

    public:
    DerivFactor(char var, int deriv_key, int pow, fourier::CorrectedFourierSeries<std::complex<double>, double>* series,
           COMPLEX_TO_COMPLEX_LAMBDA func_on_factor = [](std::complex<double> arg){return arg;})
    : series(series), var(var), deriv_key(deriv_key), pow(pow), func_on_factor(func_on_factor) 
    {
         
    }

    std::tuple<std::vector<std::complex<double>>, std::vector<std::complex<double>>> exp_prod(){
        int num = (*series)->comp_num;
        std::vector<std::complex<double>> coeffs();

        return 
    }
};



}