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

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

#ifndef DEFFUNC
#define DEFFUNC(T) std::function<T(T)>
#endif

#ifndef index2d
#define index2d std::tuple<int, int>
#endif

namespace gallite::equation{

#ifndef PARAMARR
#define PARAMARR(T) array::Array<T>
#endif

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

template <typename RangeType>
std::vector<RangeType> cartprod_by_elem(std::vector<RangeType> const &r1, RangeType const &r2);

template <typename RangeType>
std::vector<RangeType> cartesian_product(std::vector<RangeType> const &args);

template <typename T, typename G>
struct Term
{
    bool no_derivs;
    T coeff_const_part;
    std::function<T(G)> coeff_eval_part;

    std::vector<char> vars;
    std::vector<int> deriv_keys; // Diff for ODE only
    std::vector<int> pow;
    std::vector<DEFFUNC(T)> functions_on_factors; // TODO: rework logic Functions, assosiated with their derivatives

    Term(std::vector<char> vars, std::vector<int> deriv_keys, std::vector<int> pow,
         std::vector<DEFFUNC(T)> funcs_on_factors, // Maybe, create custom object for better differentiation 
         std::tuple<T, std::function<T(G)>>
         coeff = std::make_tuple(T(1.), [](T arg){return T(1.);}));

    std::pair<std::vector<char>, std::vector<int>> getFactorKeys() const;
};

template <typename T, typename G>
class ParamInitializer
{
    int param_count;
    std::vector<operators::BoundaryCond<G, T>> dirichlet_bc;
    std::vector<operators::BoundaryCond<G, T>> neumann_bc;

    prod::Domain1D<G> domain;

    PARAMARR(T) parameters = PARAMARR(T)(0);

    public:

    ParamInitializer(int param_count, const prod::Domain1D<G>& domain, 
                     const std::vector<operators::BoundaryCond<G, T>>& operators, int n_freq = 0);

    PARAMARR(T)& getParams();

    // PARAMREF(T)& getReferences() const;
};

template <typename T, typename G> 
std::function<T(G)> getElementaryCallable(Term<T, G>& term);

template <typename T, typename G>
class EquationIndepPart
{
    array::Array<T> fourier_repr;
    array::Array<G> fftfreq; 

    std::vector<std::function<T(G)>> elementary_callables;

    public:

    EquationIndepPart();

    EquationIndepPart(std::vector<Term<T, G>> terms, prod::Domain1D<G>& domain);

    std::function<T(G)> getCallable() const;

    T operator()(G arg) const;

    T getFourier(int comp_idx, G freq) const;
};

template <typename T, typename G>
class Equation
{
    public:    
    std::vector<Term<T, G>> terms;
    
    EquationIndepPart<T, G> indep_part;
    std::vector<std::vector<char>> params_occurence;


    std::map<char, fourier::CorrectedFourierSeries<T, G>> *solution_series;

    using iterator = Term<T, G>*;
    iterator begin() {return terms.data();}
    iterator end() {return terms.data() + terms.size();}

    using const_iterator = Term<T, G> const*;
    const_iterator begin() const {return terms.data();}
    const_iterator end() const {return terms.data() + terms.size();}

    Equation(std::vector<Term<T, G>> terms, prod::Domain1D<G> domain);

    void setSeries(std::map<char, fourier::CorrectedFourierSeries<T, G>> *solution_series);

    int getParamCount();

    std::vector<std::vector<std::pair<char, int>>> getParametersKeys() const; // int param_num

    std::pair<T, std::vector<T>> getODParamMultipliers(const basisfunc::Harmonic<T, G>& basis_exp, int exp_idx,
                                                       const std::map<char, 
                                                                      fourier::CorrectedFourierSeries<T,
                                                                                                      G>>& series,
                                                       const std::vector<std::vector<std::pair<char, int>>>& keys,
                                                       const prod::Domain1D<G>& domain
                                                       ) const;

    std::pair<T, std::vector<T>> getCParamMultipliers(const std::map<char, 
                                                                     fourier::CorrectedFourierSeries<T,
                                                                                                     G>>& series,
                                                      const std::vector<std::vector<std::pair<char, int>>>& keys,
                                                      G left, G right
                                                      ) const;
};

template <typename T, typename G>
class Discrepancy{
    protected:
    std::vector<T> precalculated_multipliers;     
    T precalculated_additive = static_cast <T> (0);
    std::map<std::pair<char, int>, int> param_idxs;

    std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    public:

    std::function<T(PARAMARR(T))> eval_lambda;
    std::vector<std::function<T(PARAMARR(T))>> grad_lambdas;

    Discrepancy();

    void setGradLambdas();

    void setEvalLambda();

    void constructParamIdxs(const Equation<T, G>& input_equation);

    std::function<T(PARAMARR(T) parameters)> partialDeriv(int deriv_param_idx);

    T eval(PARAMARR(T) parameters);

    T diff(PARAMARR(T) parameters, int param_idx);
};


template <typename T, typename G>
class OperatorDiscrepancy : public Discrepancy<T, G>{
    private:
    // std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    // std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    public:
    OperatorDiscrepancy(const basisfunc::Harmonic<T, G>& basis_exp, int harmonic_idx,
                        const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                        const Equation<T, G>& input_equation,
                        const prod::Domain1D<G>& domain);
};


template <typename T, typename G>
class ConsistencyDiscrepancy : public Discrepancy<T, G>{
    // std::vector<std::vector<std::pair<char, int>>> parameters_keys;
    // std::vector<std::function<T(std::map<char, PARAMARR(T)>)>> unrewritable_parts;

    std::pair<G, G> loc;

    public:
    ConsistencyDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                           const Equation<T, G>& input_equation,
                           std::pair<G, G> loc);
};


template <typename T, typename G>
class InitialCondDiscrepancy : public Discrepancy<T, G>{
    // std::vector<std::vector<std::pair<char, int>>> parameters_keys;

    public:
    InitialCondDiscrepancy(const std::map<char, fourier::CorrectedFourierSeries<T, G>>& series,
                           const Equation<T, G>& input_equation, char var, int ord, G loc, T val
                           );
};

template <typename T, typename G>
class Integrate
{
    private:
    std::vector<char> variables;
    std::map<char, fourier::CorrectedFourierSeries<T, G>> series;

    PARAMARR(T) parameters = PARAMARR(T)(0);
    
    prod::Domain1D<G> domain;
    std::vector<Equation<T, G>> equations;
    std::map<char, int> orders;

    std::vector<basisfunc::Harmonic<T, G>> harmonic_basis;


    public:

    array::Array<T> disr_vals;
    std::vector<std::function<T(PARAMARR(T))>> discrepancies;

    array::Array<T> jacobian_vals;
    std::vector<std::vector<std::function<T(PARAMARR(T))>>> discrepancies_jac;


    Integrate(std::vector<Equation<T, G>> equations, prod::Domain1D<G> domain, std::vector<char> variables, std::vector<int> orders,
              std::vector<operators::BoundaryCond<G, T>> bconds, int n_freq = 0, bool include_heaviside = true); // , int n_freq = 0

    std::map<char, fourier::CorrectedFourierSeries<T, G>> solve(int epochs);

    void setDisrepancies(std::vector<operators::BoundaryCond<G, T>> bconds, 
                         std::vector<Equation<T, G>> equations, 
                         std::vector<basisfunc::Harmonic<T, G>> basis,
                         bool include_heaviside = true);

    void newton_raphson_solve(double eps, int epochs_max = 1E5); // , int include_fourier = 1, int include_poly = 1, int include_discont = 1)

    PARAMARR(T)& getParams();

    std::map<char, fourier::CorrectedFourierSeries<T, G>>& getSeries(); 
};

} // namespace gallite::equation