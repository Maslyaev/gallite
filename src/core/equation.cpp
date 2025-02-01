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

#define complex std::complex<double>
#define COMPLEX_TO_COMPLEX_LAMBDA std::function<complex(complex)>
#define index2d std::tuple<int, int>
#define param_triplet std::tuple<char, int, int>


namespace gallite::equation{

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>  // std::vector<std::reference_wrapper<T>> // was std::complex<T> inside that neccessary
#define PARAMARR(T) array::Array<T>  // std::vector<T>

constexpr complex I1(0., 1.);

template <typename RangeType>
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


// template <typename T>
// class Interface{
//     private:
//     std::map<char, fourier::CorrectedFourierSeries<T, double>> solution;

//     public:
//     Interface(std::vector<char> variables, std::vector<int> orders; std::vector<int> n_comp)
//     // : variables(variables)
//     {
//         // Insert solution declarations
//     }

//     array::Array<T> apply(array::Array<T> domain)
//     {
//         // std::function<T(T)> callable = Solution
//         // return domain.apply()
//     }
// };

// struct Solution{
//     char var;
//     int order;
//     PARAMREF(complex) parameters;
//     fourier::CorrectedFourierSeries<complex, double> series_representation;

//     Solution(char var, int order, PARAMREF(complex) parameters,
//              std::vector<double> discont_loc, std::vector<complex> freq)
//     : parameters(parameters), var(var), order(order)
//     {
//         fourier::CorrectedFourierSeries<complex, double> series_representation(var, order, discont_loc, 
//                                                                                             freq.size(), freq);
//         series_representation.set_coeffref(parameters);
//     }

//     complex operator()(complex arg){
//         return series_representation(arg);
//     }

//     array::Array<complex> operator()(array::Array<complex> arg){
//         return series_representation(arg);
//     }

//     complex diff(double arg, int order){

//     }
// };

template <typename T>
class ParamInitializer
{
    int param_count;
    std::vector<op::BoundaryCond<T, T>> dirichlet_bc;
    std::vector<op::BoundaryCond<T, T>> neumann_bc;

    prod::Domain1D domain;

    PARAMARR(T) parameters;

    public:

    ParamInitializer(int param_count, const prod::Domain1D& domain, const std::vector<op::BoundaryCond<T, T>>& operators)
    : param_count(param_count), domain(domain)
    {
        // Introduce more complicated logic
        for (op::BoundaryCond<T, T> const& bc : operators)
        {
            if (bc.bctype == op::CondType::Dirichlet)
                dirichlet_bc.push_back(bc);
            else if (bc.bctype == op::CondType::Neumann)
                neuman_bc.push_back(bc);
            else
                throw std::runtime_error("Operator & Periodic BC not yet implemented, use Neumann or Dirichlet ones instead.")
        }

        if (neumann_bc.size() == 0)
        {
            if (dirichlet_bc.size() == 1)
                array::Array<complex> param_arr = fourier::fft(full_like(domain.grid, dirichlet_bc.at(0).value));
                param_arr.concat(array::zeros(param_count - domain.grid.size()));

                parameters.concat();
            else if (dirichlet_bc.size() == 2)
            {
                array::Array<complex> interp_vals = array::linspace(0, 1, domain.grid.size());
                for (auto it=interp_vals.begin(); it != interp_vals.end(); ++it)
                {
                    *it = (1 - *it) * dirichlet_bc.at(0).value + *it * dirichlet_bc.at(1).value;
                }
                parameters.concat(fourier::fft(interp_vals));
            }

        }
        else if (neumann_bc.size() == )
    }

    PARAMARR(T)& getParams() const
    {
        return parameters;
    }
};

class Integrate
{
    private:
    std::vector<char> variables;
    std::map<char, fourier::CorrectedFourierSeries<complex, complex>> series;

    PARAMARR(complex) parameters;
    
    prod::Domain1D domain;
    std::vector<Equation> equations;
    std::map<char, int> orders;

    // int n_freq;
    std::vector<basisfunc::Harmonic<complex>> harmonic_basis;

    array::Array<complex> disr_vals;
    std::vector<std::function<complex(PARAMARR(complex))>> discrepancies;

    array::Array<complex> jacobian_vals;
    std::vector<std::vector<std::function<complex(PARAMARR(complex))>>> discrepancies_jac;

    public:

    Integrate(std::vector<Equation> equations, prod::Domain1D domain, std::vector<char> variables, std::vector<int> orders,
              std::vector<op::BoundaryCond<complex, complex>> bconds, int n_freq = 0)
    : variables(variables) //  n_freq(n_freq), 
    {
        std::vector<complex> fourier_basis_freqs(n_freq);
        harmonic_basis.reserve(n_freq);
        for (int idx = 0; idx < n_freq; idx++) // Introduce freqs from negative idxs
        {
            fourier_basis_freqs.at(idx) = static_cast <complex> (1.* idx / domain.right());
            harmonic_basis.push_back(basisfunc::Harmonic<complex>(complex(0.)));
        }
        
        // SETTING FOURIER SERIES OF THE REQUIRED LENGTHS AND COMPOSITION
        for (int var_idx = 0; var_idx < variables.size(); var_idx++)
        {
            series.emplace(variables[var_idx], fourier::CorrectedFourierSeries<complex, complex>(variables[var_idx], 
                                                                                                 orders.at(variables[var_idx]),
                                                                                                 domain,
                                                                                                 harmonic_basis));
        }

        for (char key : variables)
        {   
            int param_count = domain.grid.size() +    // Fourier components
                              orders.at(key) + 1 +    // Polynomial components of the series
                              domain.grid.size() - 2; // Heaviside terms, used to model discontinuities in right part/coeffs
            ParamInitializer<complex> param_init(param_count, domain, bconds);
            parameters.append(param_init.getParams());
        }
        


        // SETTING DISCREPANCIES & THEIR CONTAINMENT ARRAYS
        // SETTING DISCREPANCIES JACOBIAN & THEIR CONTAINMENT ARRAYS
        setDisrepancies(bconds, equations, harmonic_basis);

        
    }

    // void set_domain(array::Array<double> grid, array::Array<double> discontinuities){
    //     if (grid.at(0) > grid.at(grid.size() - 1)){

    //     }
    // }

    // PARAMREF(complex) get_param_references(int include_fourier = 1, int include_poly = 1, int include_discont = 1){
    //     int total_param_num = 0;
    //     for (auto const& [key, solution] : solutions)
    //     {
    //         total_param_num += solution.parameters.at(0).size() * include_fourier +
    //                            solution.parameters.at(1).size() * include_poly +
    //                            solution.parameters.at(2).size() * include_discont;
    //     }

    //     PARAMREF(complex) references(total_param_num);
    //     for (auto& [key, solution] : solutions) // is const here neccessary?
    //     {
    //         for (int param_idx = 0; param_idx < solution.parameters.at(0).size() * include_fourier; param_idx++)
    //             references.push_back(std::ref(solution.parameters.at(0)[param_idx])); // play with references to const/mut variables

    //         for (int param_idx = 0; param_idx < solution.parameters.at(1).size() * include_poly; param_idx++)
    //             references.push_back(std::ref(solution.parameters.at(1)[param_idx])); // play with references to const/mut variables
            
    //         for (int param_idx = 0; param_idx < solution.parameters.at(2).size() * include_discont; param_idx++)
    //             references.push_back(std::ref(solution.parameters.at(2)[param_idx])); // play with references to const/mut variables
    //     }
    //     return references;
    // }


    std::map<char, fourier::CorrectedFourierSeries<complex, complex>> solve(int epochs) // double right, int interp_points = 10, std::vector<op::BoundaryCond<double, double>> bconds 
    {
        // In the further reworks after tests: merge logic with constructor's one and split into multiple methods.
        newton_raphson_solve(epochs); // Run multiple solutions with different initializer params, 
                                      // if the max number of factors in terms not "1"
        return series;
    }

    void setDisrepancies(std::vector<op::BoundaryCond<complex, complex>> bconds, 
                         std::vector<Equation> equations, std::vector<basisfunc::Harmonic<complex>> basis)
    {
        for (int eq_idx = 0; eq_idx < equations.size(); eq_idx++)
        { // Parse cond number, coupled with op, consistency & BC discrepancies, usr basis func and other stuff...
            for (basisfunc::Harmonic<complex> const& harmonic : basis)
            {
                OperatorDiscrepancy<complex> discr_constructor(harmonic, series, equations.at(eq_idx), domain);
                discrepancies.push_back(discr_constructor.eval_lambda);
                discrepancies_jac.push_back(discr_constructor.grad_lambdas);
            }

            ConsistencyDiscrepancy<complex, complex> 
            consistency_discr(series, equations.at(eq_idx), std::make_pair(domain.left(), domain.right()));
            discrepancies.push_back(consistency_discr.eval_lambda);
            discrepancies_jac.push_back(consistency_discr.grad_lambdas);

            for (int discont_idx = 1;discont_idx < domain.grid.size() - 1; discont_idx++)
            {
                double proportion = 1E-5;
                complex EPS = proportion * ((domain.right() - domain.left()) / 
                                                         static_cast<complex> (domain.grid.size() - 1));

                ConsistencyDiscrepancy<complex, complex> 
                consistency_discr(series, equations.at(eq_idx), std::make_pair(domain.grid.at(discont_idx) - EPS, 
                                                                               domain.grid.at(discont_idx) + EPS));
                discrepancies.push_back(consistency_discr.eval_lambda);
                discrepancies_jac.push_back(consistency_discr.grad_lambdas);                
            }

            for (op::BoundaryCond<complex, complex> const& cond : bconds)
            {
                InitialCondDiscrepancy<complex> cond_discr(series, equations.at(eq_idx), cond.var, 
                                                                        cond.diff_axes.size(), cond.loc, cond.value);
                discrepancies.push_back(cond_discr.eval_lambda);
                discrepancies_jac.push_back(cond_discr.grad_lambdas);
            }
        }
    }

    void updateValues(PARAMARR(complex) params)
    {
        for (int comp_idx = 0; comp_idx < discrepancies.size(); comp_idx++)
        {
            disr_vals.at(comp_idx) = discrepancies[comp_idx](params);
        }
    }

    void updateJacobian(PARAMARR(complex) params)
    {
        for (int var_idx = 0; var_idx < discrepancies.size(); var_idx++)
        {
            for (int discr_idx = 0; discr_idx < discrepancies.size(); discr_idx++)
            {
                jacobian_vals.at({discr_idx, var_idx}) = discrepancies_jac.at(discr_idx).at(var_idx)(params);
            }
        } 
    }


    // array::Array<complex> values(prod::LegendrePoly<double> interp_polynomial, 
    //                                           int include_fourier, int include_poly, int include_discont){
    //     array::Array<complex> values_output(0); 
    //     if (include_fourier)
    //     {
    //         // std::vector<int> f_discr_size = {static_cast <int> (n_freq * solutions.size()),};
    //         array::Array<complex> 
    //         discr_fourier = array::zeros<complex>({static_cast <int> (n_freq * solutions.size()),});

    //         // Check if all equations have to be scalarly-produced by all basis functions
    //         // for (int idx = 0; idx < n_freq * solution_params.size(); idx += solution_params.size())
        
    //         for (int idx = 0; idx < n_freq; idx++)
    //         {
    //             for (auto const& eq : equations)
    //             {
    //                 basisfunc::Harmonic<complex> exponential_basis(fourier_basis_freqs[idx]);
    //                 discr_fourier.at(idx) = eq.dotprod(exponential_basis, interp_polynomial);
    //             }
    //         }
    //         values_output.append(discr_fourier);
    //     }

    //     if (include_poly)
    //     {
    //         array::Array<complex> discr_poly(0); // = array::zeros<complex>(p_discr_size);
    //         for (int var_idx = 0; var_idx < variables.size(); var_idx++)// (int const& order : orders)
    //         {
    //             array::Array<complex> discr_poly_var{orders[var_idx] + 1};

    //             for (int poly_idx = orders[var_idx] + 1; poly_idx >= 0; poly_idx--)
    //             {
    //                 complex higher_ord_term_sum(0, 0);
    //                 for (int higher_ord_idx = poly_idx; higher_ord_idx < orders[var_idx] + 1; higher_ord_idx++)
    //                     higher_ord_term_sum += discr_poly_var.at(higher_ord_idx) *
    //                                            std::pow(domain.right() - domain.right(), higher_ord_idx - poly_idx) /
    //                                            static_cast<complex> (fourier::factorial_straight(higher_ord_idx -
    //                                                                                                           poly_idx + 1));

    //                 discr_poly_var.at(poly_idx) = // get parameter index
    //                                               ((solutions[variables[var_idx]].diff(domain.right(), poly_idx-1) -
    //                                                 solutions[variables[var_idx]].diff(domain.left(), poly_idx-1)) /
    //                                                (domain.right() - domain.left()) - higher_ord_term_sum);
    //             }
    //             discr_poly.append(discr_poly_var);
    //         }
    //         values_output.append(discr_poly);
    //     }

    //     if (include_discont)
    //     {
    //         double EPS = 1E-6;
    //         array::Array<complex> discr_discontinuities(domain.discontinuities.size() * equations.size());
    //         for (int equation_idx = 0; equation_idx < equations.size(); equation_idx++)
    //         {
    //             for (int discont_idx = 0; discont_idx < domain.discontinuities.size(); discont_idx++)
    //             {
    //                 double disc_loc = domain.discontinuities.at(discont_idx);
    //                 int discr_pos = equation_idx * equations.size() + discont_idx;
    //                 discr_discontinuities.at(discr_pos) = equations[equation_idx](disc_loc + EPS) - 
    //                                                       equations[equation_idx](disc_loc - EPS);
    //             }
    //         }
    //         values_output.append(discr_discontinuities);
    //     }
    //     return values_output;
    // }    

    // array::Array<complex> jacobian(int include_fourier = 1, int include_poly = 1, int include_discont = 1){
    // int fourier_idx_num = include_fourier * n_freq * solutions.size();
    // int poly_idx_num    = include_poly * std::reduce(orders.begin(), orders.end()) + orders.size();
    // int discont_idx_num = include_discont * domain.discontinuities.size();
    // int dim = fourier_idx_num + poly_idx_num + discont_idx_num;

    // // Declare span indexes
    // std::vector<int> shape = {dim, dim};
    // array::Array<complex> jacobian_res(shape); 
    // for (int fparam_idx = 0; fparam_idx < fourier_idx_num; fparam_idx++)
    // {
    //     for (int fdiscr_idx = 0; fdiscr_idx < fourier_idx_num; fdiscr_idx++)
    //     {            
    //         // index2d fparam_idx(fparam_idx, fdiscr_idx);
    //         int eq_idx = static_cast <int> (fparam_idx/n_freq); 
    //         int harmonic_idx = fparam_idx % n_freq;

    //         basisfunc::Harmonic<complex> exponential_basis_func(fourier_basis_freqs[harmonic_idx]);
    //         complex component_value(0., 0.);
    //         if (include_fourier)
    //         {
    //             for (Term const& term : equations[eq_idx].terms)
    //             {
    //                 component_value += term.get_diff();
    //             }

    //         }
    //         jacobian_res.at({fparam_idx, fdiscr_idx}) = equations[eq_idx].()
            
    //     }
    // }

    // }

    void newton_raphson_solve(double eps, int epochs_max = 1E5, 
                              int include_fourier = 1, int include_poly = 1, int include_discont = 1){        
        PARAMARR(complex) param_references;//= get_param_references(include_fourier, include_poly, include_discont);
        for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
        {
            updateValues(param_references);
            updateJacobian(param_references);

            array::Array<complex> param_step = linalg::solve(jacobian_vals, disr_vals);

            std::transform(param_references.begin(), param_references.end(),
                           param_step.begin(), param_references.begin(),
                           std::plus<complex>());
            if (std::all_of(param_step.begin(), param_step.end(), [eps](complex p){return std::abs(p) < eps;}))
            {
                break;
            }

        }
    }

    std::vector<std::function<double(std::vector<complex>)>> get_funcs(){
        // Obtain vector of algebraic equations to solve instead of original DE
        std::vector<std::function<double(std::vector<complex>)>> funcs;
        
        int poly_params_num = 0;
        for (int& ord : orders)
            poly_params_num += ord + 1;

        funcs.reserve((n_freq + domain.discontinuities.size()) * solution_params.size() + poly_params_num);
        
        for (Equation const&  equation : equations)
        // int eq_idx = 0; eq_idx < this->solution_params.size(); eq_idx++
        {
            std::function<double(std::vector<complex>)> 
            callable = [equation](std::vector<complex> arg){
                equation.construct_discrepancy();
            };
            funcs.pop_back(callable)
        }
    }

    // std::vector<std::function<double(std::vector<complex>)>> get_jacobian()

};

class Equation
{
    std::map<char, fourier::CorrectedFourierSeries<complex, complex>> solution_series;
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

    int getParamCount()
    {
        int accum_vals = 0;
        for (auto const& [key, spec_series] : solution_series)
        {
            accum_vals += spec_series.getParamCount();
        }
        return accum_vals;
    }

    int paramDependentMultiplierCount()
    {
        return params_occurence.size();
    }

    std::vector<std::vector<std::pair<char, int>>> getParametersKeys(int param_num)
    {
        if (params_occurence.size() == 0)
            throw std::runtime_error("Vector of parameter occurence in equation has not been constructed yet.");
        std::vector<std::vector<std::pair<char, int>>> keys;
        for (std::vector<char> const& vec : params_occurence)
        {
            std::vector<std::vector<std::pair<char, int>>> param_keys;
            for (char var : vec)
            {
                std::vector<std::pair<char, int>> var_param_keys;
                for (int idx_coef = 0; idx_coef < param_num; idx_coef++)
                {
                    std::pair<char, int> pair = std::make_pair(var, idx_coef);

                    var_param_keys.push_back(pair);
                }
                param_keys.push_back(var_param_keys);
            }
            param_keys = cartesian_product(param_keys);

            keys.insert(keys.end(), param_keys.begin(), param_keys.end());
        }
        return keys;
    }

    std::vector<complex> getODParamMultipliers(const basisfunc::Harmonic<complex>& basis_exp,
                                                            std::map<char, 
                                                                     fourier::CorrectedFourierSeries<complex,
                                                                                                     complex>>& series,
                                                            std::vector<std::vector<std::pair<char, int>>>& keys,
                                                            prod::Domain1D& domain
                                                            ) const
    {
        std::vector<complex> output(keys.size(), static_cast <complex> (0.));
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
            mentioned_terms = cartesian_product(mentioned_terms);

            for (auto const& term_repr_for_parsing : mentioned_terms)
            {
                std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs = {};
                complex exponential = basis_exp.exponent;
                int power = 0;

                for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
                {
                    std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, complex, int> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));

                    intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                    exponential += std::get<1>(factor_eval_parts);
                    power += std::get<2>(factor_eval_parts);
                }

                COMPLEX_TO_COMPLEX_LAMBDA eval_fun = fourier::constructEvalFunc(intrinsic_coeffs, exponential, power); 
                 
                int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();
                output[multiplier_idx] += domain.integrate(eval_fun); 
            }
        }
        return output;
    }

   std::vector<complex> getCParamMultipliers(std::map<char, 
                                                                   fourier::CorrectedFourierSeries<complex,
                                                                                                   complex>>& series,
                                                          std::vector<std::vector<std::pair<char, int>>>& keys,
                                                          complex left, complex right
                                                          ) const
    {
        // This method differs from the getODParamMultipliers only by the lack on Fourier domain integration
        std::vector<complex> output(keys.size(), static_cast <complex> (0.));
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
            mentioned_terms = cartesian_product(mentioned_terms);

            for (auto const& term_repr_for_parsing : mentioned_terms)
            {
                std::vector<COMPLEX_TO_COMPLEX_LAMBDA> intrinsic_coeffs = {};
                complex exponential(0.);
                int power = 0;

                for (int factor_idx = 0; factor_idx < term_repr_for_parsing.size(); factor_idx++)
                {
                    std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, complex, int> factor_eval_parts = 
                    series.at(term_repr_for_parsing[factor_idx].first).getFactor(term_repr_for_parsing[factor_idx].second,
                                                                                 term_info.second.at(factor_idx));

                    intrinsic_coeffs.push_back(std::get<0>(factor_eval_parts));
                    exponential += std::get<1>(factor_eval_parts);
                    power += std::get<2>(factor_eval_parts);
                }

                COMPLEX_TO_COMPLEX_LAMBDA eval_fun = fourier::constructEvalFunc(intrinsic_coeffs, exponential, power); 
                 
                int multiplier_idx = std::find(keys.begin(), keys.end(), term_repr_for_parsing) - keys.begin();
                output[multiplier_idx] += (eval_fun(right) - eval_fun(left)); 
            }
        }
        return output;
    }

};


struct Term
{
    complex coeff_const_part;
    COMPLEX_TO_COMPLEX_LAMBDA coeff_eval_part; 
    std::map<char, fourier::CorrectedFourierSeries<complex, complex>>* pseries;

    std::vector<char> vars;
    std::vector<int> deriv_keys; // Diff for ODE only
    std::vector<int> pow;
    std::vector<std::tuple<std::function<double(double)>, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives

    // public:
    Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow, 
         std::tuple<complex, COMPLEX_TO_COMPLEX_LAMBDA>
         coeff = {static_cast <complex> (1.), [=](complex arg){return 1.;}})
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

    void set_pointer_to_series(std::map<char, fourier::CorrectedFourierSeries<complex, complex>>* pseries)
    {
        this->pseries = pseries;
    }

    std::function<complex(double)> value() const // std::map<char, fourier::CorrectedFourierSeries<double>>& series
    {
        COMPLEX_TO_COMPLEX_LAMBDA coeff_full = [ccp = this->coeff_const_part, 
                                              cep = this->coeff_eval_part]
                                              (complex arg)
                                              {
                                                  return ccp * cep(arg);
                                              };

        // std::map<char, fourier::CorrectedFourierSeries<double>> series = *pseries;
        return [coeff_full, pseries = this->pseries]
               (complex arg)
               {
                    complex result = 1.;
                    for (auto const& [key, val] : *pseries)
                    {
                        result *= val(arg);
                    }
                    result *= coeff_full(arg);
                    return result;
                };
    }

    complex discr_derivative(basisfunc::Harmonic<complex> basis_exponential, 
                                          char deriv_var, int param_idx) const
    {
        if (std::find(vars.begin(), vars.end(), deriv_var) == vars.end())
        {
            return std::complex(0., 0.);
        }

        complex deriv_sum(0., 0.);
        // std::vector<COMPLEX_TO_COMPLEX_LAMBDA> res_coeff_funcs(vars.size()+1);

        // COMPLEX_TO_COMPLEX_LAMBDA coeff = basis_exponential.intrinsic_coeff;
        complex basis_exp = basis_exponential.exponent;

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

    // complex param_grad(double arg, int param_idx, char var) const 
    // // double arg shall be passed to the return val function or refactor to make it return double valued function. 
    // {
    //     complex gradval(0.0, 0.0);
    //     for (int term_idx = 0; term_idx < deriv_keys.size(); term_idx++)
    //     {
    //         // char term_key = ; // implement pseries dereferencing

    //         if (deriv_keys.at(term_idx) >= 1 && var == vars[term_idx]) // Why prev value was 2?
    //         {
    //             complex termval(1.0, 0.0); 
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

    complex dotprod(basisfunc::Harmonic<double> exp, 
                                //  std::map<char, fourier::CorrectedFourierSeries<double>>& series, 
                                 prod::LegendrePoly<double> polynomial) const
    {
        std::function<complex(double)> exp_callable = [exp](double arg){return exp(arg);};
        return prod::gldotprod(exp_callable, this->value(series), polynomial); // TODO: rewrite
    }
};


template <typename T>
class Discrepancy{
    private:
    std::vector<T> precalculated_multipliers;
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    protected:
    T precalculated_additive = static_cast <T> (0);
    std::map<std::pair<char, int>, int> param_idxs;
    // Make all parameters, that appear outside of specific functions of input params (i.e. sin(x)),
    // match an element here for multiplication.

    // std::function<T(std::map<char, PARAMREF(T)>)> eval_lambda;
    // std::unordered_map<std::pair<char, int>, std::function<T(std::map<char, PARAMREF(T)>)>> grad_lambdas;

    public:

    std::function<T(PARAMARR(T))> eval_lambda;
    std::vector<std::function<T(PARAMARR(T))>> grad_lambdas;

    Discrepancy(){}

    void setGradLambdas() // int param_num
    {
        this->grad_lambdas.reserve(param_idxs.size());

        for (int deriv_param_idx = 0; deriv_param_idx < param_idxs; deriv_param_idx++)
        {
            grad_lambdas.push_back(partialDeriv(deriv_param_idx));
        }
    }

    void setEvalLambda()
    {
        if (precalculated_multipliers.size() != parameters_keys.size())
            throw std::runtime_error{"Mismatch of param multipliers & their keys."};
        this->eval_lambda = [precalculated_additive, precalculated_multipliers, parameters_keys, unrewritable_parts, param_idxs]
                            (array::Array<std::reference_wrapper<T>> parameters)
                            {
                                T value = precalculated_additive;
                                for (int precalc_idx = 0)
                                {
                                    T params_vals = static_cast <T> (1.);
                                    for (auto const& param_pair : parameters_keys)
                                        params_vals *= parameters.at(param_idxs.at(param_pair)); // ).at(

                                    value += precalculated_multipliers.at(precalc_idx) * params_vals;
                                }
                                // for (auto const& func : unrewritable_parts) TODO: implement arbitrary funcs on arguments
                                //     value += func(parameters);              TODO: currently just a placeholder
                                return value;
                            }
    }

    std::function<T(array::Array<std::reference_wrapper<T>> parameters)> partialDeriv(int deriv_param_idx) // std::pair<char, int> deriv_param_idx
    {
        return [precalculated_multipliers, parameters_keys, unrewritable_parts, param_idxs, deriv_param_idx]
               (std::map<char, PARAMARR(T)> parameters)
               {
                    T sum = static_cast <T> (0.);
                    for (int multipl_idx = 0; multipl_idx < parameters_keys.size(); multipl_idx++)
                    {
                        T multipler_based_sum = static_cast <T> (0.);
                        for (int param_idx = 0; param_idx < parameters_keys[multipl_idx]; param_idx++)
                        {
                            std::map<char, int> param_pair_idx = param_idxs.at(distance(param_idxs.begin(), 
                                                                               param_idxs.find(deriv_param_idx)));
                            if (parameters_keys[multipl_idx][param_idx].first != param_pair_idx.first || // 
                                parameters_keys[multipl_idx][param_idx].second != param_pair_idx.second)
                                continue;
                            
                            T multiplier_val = precalculated_multipliers[multipl_idx];
                            for (int other_param_idx = 0; other_param_idx < parameters_keys[multipl_idx]; other_param_idx++)
                            {
                                if (other_param_idx == param_idx)
                                    continue;
                                std::pair<char, int> other_param_key = parameters_keys[multipl_idx][other_param_idx];
                                multiplier_val *= parameters.at(parameters_keys.at(other_param_key));//.first).at(other_param_key.second);
                            }
                            multipler_based_sum += multiplier_val; 
                        }
                        sum += multipler_based_sum;
                    }
                    return sum;
               }
    }

    // T eval(std::map<char, PARAMREF(T)> parameters)
    // {
    //     return this->eval_lambda(parameters);
    // }

    T eval(array::Array<std::reference_wrapper<T>> parameters)
    {
        return this->eval_lambda(parameters);
    }

    // T eval(PARAMREF(T) parameters) // std::map<char, > 
    // {
        
    //     return this->eval_lambda(parameters);
    // }

    T diff(array::Array<std::reference_wrapper<T>> parameters, int param_idx)
    {
        return this->grad_lambdas.at(param_idx)(parameters);
    }
};


template <typename T>
class OperatorDiscrepancy : public Discrepancy<T>{
    // std::vector<std::tuple<char, int, bool, std::function<T(T)>>> precalc_info;
    // UNUSED: FORMAT: variable key - param index - non default eval func - eval function on variable representation
    // variable key '0' represents static value factors, having no dependent variables inside
    private:
    std::vector<T> precalculated_multipliers; 
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    // protected:
    // T precalculated_additive = static_cast <T> (0);
    // Make all parameters, that appear outside of specific functions of input params (i.e. sin(x)),
    // match an element here for multiplication.

    // std::function<T(std::map<char, PARAMREF(T)>)> eval_lambda; 
    // std::unordered_map<std::pair<char, int>, std::function<T(std::map<char, PARAMREF(T)>)>> grad_lambdas;

    public:
    OperatorDiscrepancy(const basisfunc::Harmonic<T>& basis_exp,
                        const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                        const Equation& input_equation,
                        const prod::Domain1D& domain) // prod::LegendrePoly<T>& integration_poly
    {
        int precalculated_multipliers_num = Equation.paramDependentMultiplierCount();

        int param_count_idx = 0;
        for (auto const& [key, var_series] : series)
        {
            int param_num = var_series.getParamCount();
            for (int series_param_idx == 0; series_param_idx < param_num; series_param_idx++)
                param_idxs.emplace(std::make_pair(key, series_param_idx), param_count_idx);
        }
                 
        parameters_keys = Equation.getParametersKeys();
        precalculated_multipliers = Equation.getODParamMultipliers(basis_exp,
                                                                   series,
                                                                   parameters_keys,
                                                                   domain);

        setEvalLambda();

        setGradLambdas();
    }
};


template <typename T, typename G>
class ConsistencyDiscrepancy : public Discrepancy<T>{
    std::vector<T> precalculated_multipliers; 
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    std::pair<G, G> loc;

    public:
    ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                           const Equation& input_equation,
                           std::pair<G, G> loc)
    {
        int precalculated_multipliers_num = Equation.paramDependentMultiplierCount();

        int param_count_idx = 0;
        for (auto const& [key, var_series] : series)
        {
            int param_num = var_series.getParamCount();
            for (int series_param_idx == 0; series_param_idx < param_num; series_param_idx++)
                param_idxs.emplace(std::make_pair(key, series_param_idx), param_count_idx);
        }

        parameters_keys = Equation.getParametersKeys();
        precalculated_multipliers = Equation.getCParamMultipliers(series,
                                                                  parameters_keys,
                                                                  loc.first, loc.second);

        setEvalLambda();

        int total_params_num = Equation.getParamCount();

        setGradLambdas(total_params_num);
    }
};


template <typename T>
class InitialCondDiscrepancy : public Discrepancy<T>{
    std::vector<T> precalculated_multipliers; 
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;

    public:
    InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                           const Equation& input_equation, char var, int ord, T loc, T val
                           ) // TODO: implement arbitrary operator form
    {
        // int total_params_count = Equation.getParamCount();
        // int single_series_params_count = total_params_count/series.size(); // We assert, that number of parameters is equal along the board
        // precalculated_multipliers.reserve(total_params_count);

        // auto series_iter = series.begin();
        // for (int series_idx = 0; series_idx < series.size(); series_idx++)
        // {
        //     // int f_param_count = series_iter.second.
        //     for (int param_idx = 0; param_idx < single_series_params_count; param_idx++)
        //     {
        //         std::tuple<std::function<T(T)>, T, int> factor_comp = series_iter.second.getFactor();
        //         T series_term_val;
        //         if (std::get<2>(factor_comp) == 0)
        //             series_term_val = std::get<0>(factor_comp)(loc) * std::exp(std::get<1>(factor_comp)*loc);
        //         else
        //             series_term_val = std::get<0>(factor_comp)(loc) * std::pow(loc, std::get<2>(factor_comp));
        //         precalculated_multipliers.at(param_idx + series_idx*single_series_params_count) = series_term_val;
        //     }
        //     series_iter.advance();
        // }
        int condition_param_count = series.at(var).getParamCount();

        int param_count_idx = 0;
        for (auto const& [key, var_series] : series)
        {
            int param_num = var_series.getParamCount();
            for (int series_param_idx == 0; series_param_idx < param_num; series_param_idx++)
                param_idxs.emplace(std::make_pair(key, series_param_idx), param_count_idx);
        }

        precalculated_multipliers.reserve(condition_param_count);
        parameters_keys.reserve(condition_param_count);

        for (int param_idx = 0; param_idx < series.at(condition_param_count); param_idx++)
        {
            std::tuple<std::function<T(T)>, T, int> factor_comp = series.at(condition_param_count).getFactor();

            if (std::get<2>(factor_comp) == 0)
                precalculated_multipliers[param_idx] = std::get<0>(factor_comp)(loc) * std::exp(std::get<1>(factor_comp)*loc);
            else
                precalculated_multipliers[param_idx] = std::get<0>(factor_comp)(loc) * std::pow(loc, std::get<2>(factor_comp));

            parameters_keys[param_idx] = std::make_pair(var, param_idx);
        }
    }



    // TODO: add logic
};


// class DerivFactor{
//     fourier::CorrectedFourierSeries<complex, double>* series;
//     char var;
//     int deriv_key;
//     int pow;
//     COMPLEX_TO_COMPLEX_LAMBDA func_on_factor;

//     public:
//     DerivFactor(char var, int deriv_key, int pow, fourier::CorrectedFourierSeries<complex, double>* series,
//            COMPLEX_TO_COMPLEX_LAMBDA func_on_factor = [](complex arg){return arg;})
//     : series(series), var(var), deriv_key(deriv_key), pow(pow), func_on_factor(func_on_factor) 
//     {
         
//     }

//     std::tuple<std::vector<complex>, std::vector<complex>> exp_prod(){
//         int num = (*series)->comp_num;
//         std::vector<complex> coeffs();

//         return 
//     }
// };



}