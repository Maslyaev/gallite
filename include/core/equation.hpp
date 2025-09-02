#pragma once

#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <complex>
#include <memory>

#include "array/array.hpp"
#include "array/linalg.hpp"
// #include "array/optimize.hpp"

#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"

#include "core/operator.hpp"
#include "core/onfunc.hpp"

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

template <typename T>
constexpr std::function<T(T)> map_ufuncs_callable(const char * name); // static 

template <typename T>
constexpr std::function<T(T)> map_ufuncs_derivs(const char * name); // static 

template <typename T>
T getPI();

#ifndef PARAMARR
#define PARAMARR(T) gallite::array::Array<T>
#endif

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

template <typename RangeType>
std::vector<RangeType> cartprod_by_elem(std::vector<RangeType> const &r1, RangeType const &r2);

template <typename RangeType>
std::vector<RangeType> cartesian_product(std::vector<RangeType> const &args);

std::pair<std::set<int>, std::map<int, int>> 
    generic_aggregate_var_info(const std::vector<std::pair<std::set<int>, std::map<int, int>>> args);

template <typename T, typename G>
struct Factor 
{
    bool nonhomogeneous;

    const std::vector<int> vars;
    const std::vector<int> deriv_orders; // Diff for ODE only
    int pow;
    
    onfunc::AbstractFuncOnFunc<T>* func_on_factor; // const  std::unique_ptr<

    Factor();

    Factor(std::vector<int> vars, std::vector<int> deriv_orders, int pow, 
           onfunc::AbstractFuncOnFunc<T> *func_on_factor);

    // ~Factor();

    std::pair<std::set<int>, std::map<int, int>> aggregate_var_info() const;

    void checkSize() const;

    int size() const;

    int combPower() const;
    
    bool allIdentity() const;

    bool checkVarPresence(int d_var) const;

    std::vector<T> createFuncArgs(G arg, std::map<int, fourier::CorrectedFourierSeries<T, G>> *series) const;

    T operator()(G arg, std::map<int, fourier::CorrectedFourierSeries<T, G>> *series,
                 int d_ord = 0, int param_idx = 0, int var = 0) const;
};


template <typename T, typename G>
struct Term
{
    const std::vector<Factor<T, G>> factors;

    bool nonhomogeneity;
    T coeff_const_part;

    // std::pair<G, G> indep_func_recalc = std::pair<G, G>(G(1.), G(0.));
    onfunc::AbstractCoeff<G>* coeff_eval_part; // std::unique_ptr< >const or add const_cast
    // bool nondefault_cep = false;

    Term();

    Term(std::vector<Factor<T, G>> &factors, T coeff_const_part, 
         onfunc::AbstractCoeff<G> *&coeff_eval_part);

    // ~Term();

    std::pair<std::set<int>, std::map<int, int>> aggregate_var_info() const;

    void setIndepFuncRecalcParams(G a, G b);

    std::pair<std::vector<int>, std::vector<int>> getFactorKeys() const;

    T operator()(G arg, std::map<int, fourier::CorrectedFourierSeries<T, G>> *series,
                 int d_ord = 0, int param_idx = 0, int var = 0) const;

    int size() const;

    bool allIdentityOnFunc() const;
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

    ParamInitializer(int param_count, int var_name, const prod::Domain1D<G>& domain, 
                     const std::vector<operators::BoundaryCond<G, T>>& operators, int n_freq = 0);

    PARAMARR(T)& getParams();

    // PARAMREF(T)& getReferences() const;
};

template <typename T, typename G> 
std::function<T(G)> getElementaryCallable(const Term<T, G>& term);

template <typename T, typename G>
class EquationIndepPart
{
    array::Array<T> fourier_repr = PARAMARR(T)(0);
    array::Array<G> fftfreq = array::Array<G>(0); 

    std::vector<std::function<T(G)>> elementary_callables;

    public:

    EquationIndepPart();

    EquationIndepPart(std::vector<Term<T, G>*> terms, const prod::Domain1D<G>& domain, int n_freq = 0);

    std::function<T(G)> getCallable() const;

    T operator()(G arg) const;

    T getFourier(int comp_idx) const; // , const prod::Domain1D<G>& domain
};

// class UpdatableObj{
//     public:
//     UpdatableObj();

//     void update();
// };


template <typename T, typename G>
class UnreducedPartEval
{
    int d_ord; // const
    int p_idx; // const
    int key; // const

    std::vector<Term<T, G>*> terms;

    public:

    std::map<int, fourier::CorrectedFourierSeries<T, G>>* series;

    UnreducedPartEval();

    UnreducedPartEval(std::vector<Term<T, G>*> terms, std::map<int, fourier::CorrectedFourierSeries<T, G>>* series, 
                      int d_ord = 0, int p_idx = 0, int key = 0);

    T operator()(G arg) const; // volatile std::map<int, fourier::CorrectedFourierSeries<T, G>>* cur_series, 

    array::Array<T> apply(array::Array<G> arg) const; // volatile
};

template <typename T, typename G>
class UnreducedPart // : UpdatableObj // : public optimize::UpdatableObj //<T, G>
{
    bool empty = true;
    prod::Domain1D<G> domain;

    std::vector<Term<T, G>> terms;

    UnreducedPartEval<T, G> eval_func;
    std::vector<UnreducedPartEval<T, G>> grad_funcs;

    array::Array<T> fft_comp;
    std::vector<array::Array<T>> grad_fft_comp;

    public:

    std::map<int, fourier::CorrectedFourierSeries<T, G>> *series;

    UnreducedPart();

    UnreducedPart(std::vector<Term<T, G>> terms, std::map<int, fourier::CorrectedFourierSeries<T, G>> *series,
                  const prod::Domain1D<G> &domain, int n_freq = 0);

    void setEvalFunc();

    // void setSeries();

    void update();

    int nFreq() const;

    T compute(const G arg) const; // Introduced for consistency-based discrepancies

    T computeDeriv(const G arg, int param_idx) const;

    T getFourier(int comp_idx) const; // , const prod::Domain1D<G>& domain

    T getDerivFourier(int comp_idx, int param_idx) const;    
};

template <typename T, typename G>
class Equation
{
    std::vector<Term<T, G>*> indep_func_terms;
    std::vector<Term<T, G>> unreduced_part_terms;

    public:
    std::vector<Term<T, G>> terms;
    
    EquationIndepPart<T, G> indep_part;
    UnreducedPart<T, G> unreduced_part;
    std::vector<std::vector<int>> params_occurence;

    std::map<int, fourier::CorrectedFourierSeries<T, G>> *solution_series;

    using iterator = Term<T, G>*;
    iterator begin() {return terms.data();}
    iterator end() {return terms.data() + terms.size();}

    using const_iterator = Term<T, G> const*;
    const_iterator begin() const {return terms.data();}
    const_iterator end() const {return terms.data() + terms.size();}

    Equation();

    Equation(std::vector<Term<T, G>> &terms);

    std::pair<std::set<int>, std::map<int, int>> aggregate_var_info() const;

    void setSeries(std::map<int, fourier::CorrectedFourierSeries<T, G>> *solution_series, 
                    int n_freq, const prod::Domain1D<G>& domain, bool include_heaviside, G heaviside_eps);

    std::vector<int> orders();

    std::vector<int> variables();

    int getParamCount();

    std::vector<std::vector<std::pair<int, int>>> getParametersKeys() const; // int param_num

    std::pair<T, std::vector<T>> getODParamMultipliers(const basisfunc::Harmonic<T, G>& basis_exp, int exp_idx, // Any benefit in returning references? 
                                                       const std::map<int, 
                                                                      fourier::CorrectedFourierSeries<T,
                                                                                                      G>>& series,
                                                       const std::vector<std::vector<std::pair<int, int>>>& keys,
                                                       const prod::Domain1D<G>& domain
                                                       ) const;

    std::pair<T, std::vector<T>> getCParamMultipliers(const std::map<int, 
                                                                     fourier::CorrectedFourierSeries<T,
                                                                                                     G>>& series,
                                                      const std::vector<std::vector<std::pair<int, int>>>& keys,
                                                      G left, G right
                                                      ) const;
}; // , bool total_consistency = false

template <typename T, typename G>
std::pair<std::vector<int>, std::vector<int>> aggregate_system_var_info(const std::vector<Equation<T, G>>& equations); 

} // namespace gallite::equation