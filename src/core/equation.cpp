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

    PARAMARR(T) parameters = PARAMARR(T)(0);

    public:

    ParamInitializer(int param_count, const prod::Domain1D& domain, const std::vector<op::BoundaryCond<T, T>>& operators)
    : param_count(param_count), domain(domain)
    {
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
            {
                parameters.concat(fourier::fft(array::full_like(domain.grid, dirichlet_bc.at(0).value)));
                parameters.concat(array::zeros(param_count - domain.grid.size()));
            }

            else if (dirichlet_bc.size() == 2)
            {
                array::Array<complex> interp_vals = array::linspace(0, 1, domain.grid.size());
                for (auto it=interp_vals.begin(); it != interp_vals.end(); ++it)
                {
                    *it = (1 - *it) * dirichlet_bc.at(0).value + *it * dirichlet_bc.at(1).value;
                }
                parameters.concat(fourier::fft(interp_vals));
                parameters.concat(array::zeros(param_count - domain.grid.size()));

            }
            else
            {
                throw std::runtime_error("Selected BC is not yet implemented.");
            }
        }
        else if (neumann_bc.size() == 1)
        {
            if (dirichlet_bc.size() == 1)
            {
                array::Array<complex> interp_vals = domain.grid;
                interp_vals.apply([b = dirichlet_bc.at(0).value, k = neumann_bc.at(0).value](complex arg)
                                  {return arg * k + b});
                parameters.concat(fourier::fft(interp_vals));
                array::Array<complex> param_poly = array::zeros(param_count - domain.grid.size());
                param_poly.at(0) = neumann_bc.at(0).value;
                parameters.concat();
            }
        }
        else
        {
            throw std::runtime_error("Selected BC is not yet implemented.");
        }        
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
        for (char var : variables)
        {
            series.emplace(var, fourier::CorrectedFourierSeries<complex, complex>(var, 
                                                                                  orders.at(var),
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


    void newton_raphson_solve(double eps, int epochs_max = 1E5, 
                              int include_fourier = 1, int include_poly = 1, int include_discont = 1){        
        // PARAMARR(complex) param_values;     //= get_param_references(include_fourier, include_poly, include_discont);
        for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
        {
            updateValues(parameters);
            updateJacobian(parameters);

            array::Array<complex> param_increment = linalg::solve(jacobian_vals, disr_vals);

            parameters += param_increment;

            if (std::all_of(param_increment.begin(), param_increment.end(), [eps](complex p){return std::abs(p) < eps;}))
            {
                break;
            }

        }
    }
};

class Equation
{
    std::map<char, fourier::CorrectedFourierSeries<complex, complex>> solution_series;
    std::vector<Term> terms;
    
    // COMPLEX_TO_COMPLEX_LAMBDA deriv_less_part;
    EquationIndepPart indep_part;
    std::vector<std::vector<char>> params_occurence;

    public:

    using iterator = Term*;
    iterator begin() {return terms.data();}
    iterator end() {return terms.data() + terms.size();}

    using const_iterator = Term const*;
    const_iterator begin() const {return terms.data();}
    const_iterator end() const {return terms.data() + terms.size();}

    Equation(std::vector<Term> terms, prod::Domain1D domain)
    : terms(terms)
    {
        std::vector<Term> indep_func_terms;
        indep_func_terms.reserve(terms.size());
        params_occurence.reserve(terms.size()); // Detect parameter occurence in equation

        for (Term const& term : terms)
        {
            std::pair<std::vector<char>, std::vector<int>> term_vec = term.getFactorKeys();

            std::sort(term_vec.first.begin(), term_vec.first.end(),
                      [](unsigned char c1, unsigned char c2){ return std::tolower(c1) < std::tolower(c2);});            
            if (std::find(params_occurence.begin(), params_occurence.end(), term_vec.first) == params_occurence.end())
                params_occurence.push_back(term_vec.first);
            if (term.no_derivs)
                indep_func_terms.push_back(term);
        }
        params_occurence.shrink_to_fit();
        indep_func_terms.shrink_to_fit();
    
        indep_part = EquationIndepPart(indep_func_terms, domain);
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

    std::pair<complex, std::vector<complex>> getODParamMultipliers(const basisfunc::Harmonic<complex>& basis_exp, int exp_idx,
                                                                   std::map<char, 
                                                                            fourier::CorrectedFourierSeries<complex,
                                                                                                            complex>>& series,
                                                                   std::vector<std::vector<std::pair<char, int>>>& keys,
                                                                   prod::Domain1D& domain
                                                                   ) const
    {
        std::vector<complex> multipliers(keys.size(), static_cast <complex> (0.));
        complex additive_val = indep_part.getFourier(exp_idx, basis_exp.freq.real());
        
        for (Term const& term : terms)
        {
            if (term.no_derivs)
                continue;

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
                multipliers[multiplier_idx] += domain.integrate(eval_fun); 
            }
        }
        return std::make_pair(additive_val, multipliers);
    }

    std::pair<complex, std::vector<complex>> getCParamMultipliers(std::map<char, 
                                                                           fourier::CorrectedFourierSeries<complex,
                                                                                                           complex>>& series,
                                                                  std::vector<std::vector<std::pair<char, int>>>& keys,
                                                                  complex left, complex right
                                                                  ) const
    {
        // This method differs from the getODParamMultipliers only by the lack on Fourier domain integration
        std::vector<complex> multipliers(keys.size(), static_cast <complex> (0.));
        complex additive_val = indep_part.getCallable()(right);

        for (Term const& term : terms)
        {
            if (term.no_derivs)
                continue;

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
                multipliers[multiplier_idx] += (eval_fun(right) - eval_fun(left)); 
            }
        }
        return std::make_pair(additive_val, multipliers);
    }
};


class EquationIndepPart
{
    array::Array<complex> fourier_repr;
    array::Array<double> fftfreq; 

    std::vector<COMPLEX_TO_COMPLEX_LAMBDA> elementary_callables;

    public:

    EquationIndepPart(){}

    EquationIndepPart(std::vector<Term> terms, prod::Domain1D& domain)
    {
        std::transform(terms.begin(), terms.end(), elementary_callables.begin(), 
                       [=](Term& term){return [const_part = term.coeff_const_part, func_part = term.coeff_eval_part]
                                              (complex arg){return const_part * func_part(arg);};});

        array::Array<complex> values = domain.grid;

        values.apply(this->getCallable());
        fourier_repr = fourier::fft(values);
    }

    COMPLEX_TO_COMPLEX_LAMBDA getCallable() const
    {
        return [this](complex arg){return std::accumulate(this->elementary_callables.begin(), this->elementary_callables.end(),
                                                          complex(0.), [arg](complex prev_vals, 
                                                                             COMPLEX_TO_COMPLEX_LAMBDA cur_callable)
                                                                       {return prev_vals + cur_callable(arg);});};
    }

    complex operator()(complex arg) const
    {
        return this->getCallable()(arg);
    }

    complex getFourier(int comp_idx, double freq) const
    {
        if (this->fftfreq.at(comp_idx) != freq)
            throw std::runtime_error("Frequecies of decomposition does not match Fourier basis freq");
        return fourier_repr.at(comp_idx);
    }
};


struct Term
{
    bool no_derivs;
    complex coeff_const_part;
    COMPLEX_TO_COMPLEX_LAMBDA coeff_eval_part;

    std::vector<char> vars;
    std::vector<int> deriv_keys; // Diff for ODE only
    std::vector<int> pow;
    std::vector<std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives

    Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow,
         std::tuple<COMPLEX_TO_COMPLEX_LAMBDA> funcs_on_factors, // Maybe, create custom object for better differentiation 
         std::tuple<complex, COMPLEX_TO_COMPLEX_LAMBDA>
         coeff = {complex(1.), [=](complex arg){return complex(1.);}})
    : vars(vars), deriv_keys(deriv_keys), pow(pow)
    {
        coeff_const_part = std::get<0>(coeff);
        coeff_eval_part = std::get<1>(coeff);

        no_derivs = std::all_of(pow.begin(), pow.end(), std::bind(std::equal_to<>(), std::placeholders::_1, 0));
    }

    std::pair<std::vector<char>, std::vector<int>> getFactorKeys() const // output as variable - deriv order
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


};


// struct OldTerm
// {
//     complex coeff_const_part;
//     COMPLEX_TO_COMPLEX_LAMBDA coeff_eval_part; 
//     std::map<char, fourier::CorrectedFourierSeries<complex, complex>>* pseries;

//     std::vector<char> vars;
//     std::vector<int> deriv_keys; // Diff for ODE only
//     std::vector<int> pow;
//     std::vector<std::tuple<std::function<double(double)>, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives

//     OldTerm(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow, 
//          std::tuple<complex, COMPLEX_TO_COMPLEX_LAMBDA>
//          coeff = {static_cast <complex> (1.), [=](complex arg){return 1.;}})
//     : vars(vars), deriv_keys(deriv_keys), pow(pow)
//     {
//         coeff_const_part = std::get<0>(coeff);
//         coeff_eval_part = std::get<1>(coeff);
//     }

//     std::pair<std::vector<char>, std::vector<int>>  getFactorKeys() const // output as variable - deriv order 
//     {
//         std::vector<char> resulting_factors(std::reduce(pow.begin(), pow.end()));
//         std::vector<int>  resulting_deriv_ords(std::reduce(pow.begin(), pow.end()));
//         int outer_idx = 0; // A workaround, TODO: less code swell 
//         for (int term_var_idx = 0; term_var_idx < vars.size(); term_var_idx++)
//         {
//             for (int internal_pow = 0; internal_pow < pow[term_var_idx]; internal_pow++)
//             {
//                 resulting_factors.at(outer_idx) = vars[term_var_idx];
//                 resulting_deriv_ords.at(outer_idx) = deriv_keys[term_var_idx];
//                 outer_idx++;
//             }
//         }       
//         return std::make_pair(resulting_factors, resulting_deriv_ords);
//     }

//     void set_pointer_to_series(std::map<char, fourier::CorrectedFourierSeries<complex, complex>>* pseries)
//     {
//         this->pseries = pseries;
//     }

//     std::function<complex(double)> value() const // std::map<char, fourier::CorrectedFourierSeries<double>>& series
//     {
//         COMPLEX_TO_COMPLEX_LAMBDA coeff_full = [ccp = this->coeff_const_part, 
//                                               cep = this->coeff_eval_part]
//                                               (complex arg)
//                                               {
//                                                   return ccp * cep(arg);
//                                               };
//         return [coeff_full, pseries = this->pseries]
//                (complex arg)
//                {
//                     complex result = 1.;
//                     for (auto const& [key, val] : *pseries)
//                     {
//                         result *= val(arg);
//                     }
//                     result *= coeff_full(arg);
//                     return result;
//                 };
//     }

//     complex discr_derivative(basisfunc::Harmonic<complex> basis_exponential, 
//                                           char deriv_var, int param_idx) const
//     {
//         if (std::find(vars.begin(), vars.end(), deriv_var) == vars.end())
//         {
//             return complex(0., 0.);
//         }

//         complex deriv_sum(0., 0.);

//         complex basis_exp = basis_exponential.exponent;

//         for (int var_idx = 0; var_idx < vars.size(); var_idx++)
//         {   
//             if (vars[var_idx] == deriv_var)
//             {
//                 auto [coeff, exp] = *pseries->at(vars[var_idx]).diff(deriv_keys[vars[var_idx]]);
//                 exp += basis_exp;
//                 for (int var_internal_idx = 0; var_internal_idx < vars.size(); var_internal_idx++)
//                 {
//                     if (var_internal_idx == var_idx)
//                         continue;
//                     auto [cur_coeff, cur_exp] = *pseries->at(vars[var_internal_idx]).diff(deriv_keys[vars[var_internal_idx]]);
//                     coeff *= coeff;
//                     exp += cur_exp;

//                     res_coeff_funcs.push_back();
//                 }
//             }

//         }
//     }

//     complex dotprod(basisfunc::Harmonic<double> exp, 
//                                 //  std::map<char, fourier::CorrectedFourierSeries<double>>& series, 
//                                  prod::LegendrePoly<double> polynomial) const
//     {
//         std::function<complex(double)> exp_callable = [exp](double arg){return exp(arg);};
//         return prod::gldotprod(exp_callable, this->value(series), polynomial); // TODO: rewrite
//     }
// };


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

    T eval(array::Array<std::reference_wrapper<T>> parameters)
    {
        return this->eval_lambda(parameters);
    }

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
};

}