#pragma once

#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <complex>

#include "array/array.hpp"
#include "array/linalg.hpp"

#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"
#include "core/operator.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef COMPLEX_TO_COMPLEX_LAMBDA
#define COMPLEX_TO_COMPLEX_LAMBDA std::function<complexd(complexd)>
#endif

// #define COMPLEX_TO_COMPLEX_LAMBDA std::function<complex(complex)>

#ifndef index2d
#define index2d std::tuple<int, int>
#endif

namespace gallite::equation{

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

#define PARAMREF(T) std::vector<std::reference_wrapper<T>>


constexpr complexd I1(0., 1.);

template <typename RangeType>
std::vector<RangeType> cartprod_by_elem(std::vector<RangeType> const &r1, RangeType const &r2);

template <typename RangeType>
std::vector<RangeType> cartesian_product(std::vector<RangeType> const &args);

struct Term
{
    bool no_derivs;
    complexd coeff_const_part;
    COMPLEX_TO_COMPLEX_LAMBDA coeff_eval_part;

    std::vector<char> vars;
    std::vector<int> deriv_keys; // Diff for ODE only
    std::vector<int> pow;
    std::vector<std::tuple<COMPLEX_TO_COMPLEX_LAMBDA, std::function<double(double)>>> functions_on_factors; // Functions, assosiated with their derivatives

    Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow,
         std::tuple<COMPLEX_TO_COMPLEX_LAMBDA> funcs_on_factors, // Maybe, create custom object for better differentiation 
         std::tuple<complexd, COMPLEX_TO_COMPLEX_LAMBDA>
         coeff = {complexd(1.), [](complexd arg){return complexd(1.);}});

    std::pair<std::vector<char>, std::vector<int>> getFactorKeys() const;
};

template <typename T>
class ParamInitializer
{
    int param_count;
    std::vector<operators::BoundaryCond<T, T>> dirichlet_bc;
    std::vector<operators::BoundaryCond<T, T>> neumann_bc;

    prod::Domain1D domain;

    PARAMARR(T) parameters = PARAMARR(T)(0);

    public:

    ParamInitializer(int param_count, const prod::Domain1D& domain, const std::vector<operators::BoundaryCond<T, T>>& operators);

    PARAMARR(T)& getParams();

    PARAMREF(T)& getReferences() const;
};

class EquationIndepPart
{
    array::Array<complexd> fourier_repr;
    array::Array<double> fftfreq; 

    std::vector<COMPLEX_TO_COMPLEX_LAMBDA> elementary_callables;

    public:

    EquationIndepPart();

    EquationIndepPart(std::vector<Term> terms, prod::Domain1D& domain);

    COMPLEX_TO_COMPLEX_LAMBDA getCallable() const;

    complexd operator()(complexd arg) const;

    complexd getFourier(int comp_idx, double freq) const;
};

class Equation
{
    std::vector<Term> terms;
    
    EquationIndepPart indep_part;
    std::vector<std::vector<char>> params_occurence;

    public:
    std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>>* solution_series;

    using iterator = Term*;
    iterator begin() {return terms.data();}
    iterator end() {return terms.data() + terms.size();}

    using const_iterator = Term const*;
    const_iterator begin() const {return terms.data();}
    const_iterator end() const {return terms.data() + terms.size();}

    Equation(std::vector<Term> terms, prod::Domain1D domain);

    int getParamCount();

    std::vector<std::vector<std::pair<char, int>>> getParametersKeys() const; // int param_num

    std::pair<complexd, std::vector<complexd>> getODParamMultipliers(const basisfunc::Harmonic<complexd>& basis_exp, int exp_idx,
                                                                     const std::map<char, 
                                                                                    fourier::CorrectedFourierSeries<complexd,
                                                                                                                    complexd>>& series,
                                                                     const std::vector<std::vector<std::pair<char, int>>>& keys,
                                                                     const prod::Domain1D& domain
                                                                     ) const;

    std::pair<complexd, std::vector<complexd>> getCParamMultipliers(const std::map<char, 
                                                                                   fourier::CorrectedFourierSeries<complexd,
                                                                                                                   complexd>>& series,
                                                                    const std::vector<std::vector<std::pair<char, int>>>& keys,
                                                                    complexd left, complexd right
                                                                    ) const;
};

template <typename T>
class Discrepancy{
    private:
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    protected:
    std::vector<T> precalculated_multipliers;     
    T precalculated_additive = static_cast <T> (0);
    std::map<std::pair<char, int>, int> param_idxs;

    public:

    std::function<T(PARAMARR(T))> eval_lambda;
    std::vector<std::function<T(PARAMARR(T))>> grad_lambdas;

    Discrepancy();

    void setGradLambdas();

    void setEvalLambda();

    void constructParamIdxs(const Equation& input_equation);

    std::function<T(PARAMARR(T) parameters)> partialDeriv(int deriv_param_idx);

    T eval(PARAMARR(T) parameters);

    T diff(PARAMARR(T) parameters, int param_idx);
};


template <typename T>
class OperatorDiscrepancy : public Discrepancy<T>{
    private:
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    public:
    OperatorDiscrepancy(const basisfunc::Harmonic<T>& basis_exp, int harmonic_idx,
                        const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                        const Equation& input_equation,
                        const prod::Domain1D& domain);
};


template <typename T, typename G>
class ConsistencyDiscrepancy : public Discrepancy<T>{
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    std::pair<G, G> loc;

    public:
    ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                           const Equation& input_equation,
                           std::pair<G, G> loc);
};


template <typename T>
class InitialCondDiscrepancy : public Discrepancy<T>{
    std::vector<std::vector<std::pair<char, int>>> parameters_keys;

    public:
    InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, T>>& series,
                           const Equation& input_equation, char var, int ord, T loc, T val
                           );
};

class Integrate
{
    private:
    std::vector<char> variables;
    std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>> series;

    PARAMARR(complexd) parameters;
    
    prod::Domain1D domain;
    std::vector<Equation> equations;
    std::map<char, int> orders;

    std::vector<basisfunc::Harmonic<complexd>> harmonic_basis;

    array::Array<complexd> disr_vals;
    std::vector<std::function<complexd(PARAMARR(complexd))>> discrepancies;

    array::Array<complexd> jacobian_vals;
    std::vector<std::vector<std::function<complexd(PARAMARR(complexd))>>> discrepancies_jac;

    public:

    Integrate(std::vector<Equation> equations, prod::Domain1D domain, std::vector<char> variables, std::vector<int> orders,
              std::vector<operators::BoundaryCond<complexd, complexd>> bconds, int n_freq = 0);

    std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>> solve(int epochs);

    void setDisrepancies(std::vector<operators::BoundaryCond<complexd, complexd>> bconds, 
                         std::vector<Equation> equations, std::vector<basisfunc::Harmonic<complexd>> basis);

    // void updateValues(PARAMARR(complexd) params);

    // void updateJacobian(PARAMARR(complexd) params);

    void newton_raphson_solve(double eps, int epochs_max = 1E5); // , int include_fourier = 1, int include_poly = 1, int include_discont = 1)

    PARAMARR(complexd)& getParams();

    std::map<char, fourier::CorrectedFourierSeries<complexd, complexd>>& getSeries(); 
};

} // namespace gallite::equation