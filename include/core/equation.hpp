#pragma once

#include <functional>
#include <vector>
#include <map>
#include <set>
#include <tuple>
#include <complex>
#include <memory>

#include "types.hpp"

#include "array/array.hpp"
#include "array/linalg.hpp"
// #include "array/optimize.hpp"

#include "basisfunc/prod.hpp"
#include "basisfunc/basis.hpp"
#include "basisfunc/fourier.hpp"

#include "core/operator.hpp"
#include "core/onfunc.hpp"


namespace gallite::equation{

using namespace gallite::types;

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

std::pair<std::set<uint>, std::map<uint, uint>> 
    aggregateSystemVarInfo(const std::vector<std::pair<std::set<uint>, std::map<uint, uint>>> args); // R E F A C T O R !!!

template <typename T, typename G>
struct Factor 
{
    bool nonhomogeneous;

    const std::vector<uint> vars;
    const std::vector<uint> deriv_orders; // Diff for ODE only
    uint pow;
    
    onfunc::AbstractFuncOnFunc<T>* func_on_factor; // const  std::unique_ptr<

    Factor();

    Factor(std::vector<uint> vars, std::vector<uint> deriv_orders, uint pow, 
           onfunc::AbstractFuncOnFunc<T> *func_on_factor);

    std::pair<std::set<uint>, std::map<uint, uint>> aggregate_var_info() const;

    void checkSize() const;

    uint size() const;

    uint combPower() const;
    
    bool allIdentity() const;

    bool checkVarPresence(uint d_var) const;

    std::vector<T> createFuncArgs(G arg, std::map<uint, fourier::CorrectedFourierSeries<T, G>> *series) const;

    T operator()(G arg, std::map<uint, fourier::CorrectedFourierSeries<T, G>> *series,
                 uint d_ord = 0, luint param_idx = 0, uint var = 0) const;
};


template <typename T, typename G>
struct Term
{
    T coeff_const_part;
    onfunc::AbstractCoeff<G>* coeff_eval_part;
    
    const std::vector<Factor<T, G>> factors;
    bool nonhomogeneity;

    Term();

    Term(std::vector<Factor<T, G>> &factors, T coeff_const_part, 
         onfunc::AbstractCoeff<G> *&coeff_eval_part);

    std::pair<std::set<uint>, std::map<uint, uint>> aggregate_var_info() const;

    void setIndepFuncRecalcParams(G a, G b);

    std::pair<std::vector<uint>, std::vector<uint>> getFactorKeys() const;

    T operator()(G arg, std::map<uint, fourier::CorrectedFourierSeries<T, G>> *series,
                 uint d_ord = 0, luint param_idx = 0, uint var = 0) const;

    uint size() const;

    bool allIdentityOnFunc() const;
};

template <typename T, typename G>
class ParamInitializer
{
    luint param_count;
    std::vector<operators::BoundaryCond<G, T>> dirichlet_bc;
    std::vector<operators::BoundaryCond<G, T>> neumann_bc;

    prod::Domain1D<G> domain;

    PARAMARR(T) parameters = PARAMARR(T)(0);

    public:

    ParamInitializer(luint param_count, uint var_name, const prod::Domain1D<G>& domain, 
                     const std::vector<operators::BoundaryCond<G, T>>& operators, luint n_freq = 0);

    PARAMARR(T)& getParams();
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

    EquationIndepPart(std::vector<Term<T, G>*> terms, const prod::Domain1D<G>& domain, luint n_freq = 0);

    std::function<T(G)> getCallable() const;

    T operator()(G arg) const;

    T getFourier(luint comp_idx) const; // , const prod::Domain1D<G>& domain
};


template <typename T, typename G>
class UnreducedPartEval
{
    uint d_ord; // const
    luint p_idx; // const
    uint key; // const

    std::vector<Term<T, G>*> terms;

    public:

    std::map<uint, fourier::CorrectedFourierSeries<T, G>>* series;

    UnreducedPartEval();

    UnreducedPartEval(std::vector<Term<T, G>*> terms, std::map<uint, fourier::CorrectedFourierSeries<T, G>>* series, 
                      uint d_ord = 0, luint p_idx = 0, uint key = 0);

    T operator()(G arg) const; // volatile std::map<int, fourier::CorrectedFourierSeries<T, G>>* cur_series, 

    array::Array<T> apply(array::Array<G> arg) const; // volatile
};

template <typename T, typename G>
class UnreducedPart // : UpdatableObj // : public optimize::UpdatableObj //<T, G>
{
    prod::Domain1D<G> domain;
    std::vector<Term<T, G>> terms;
    bool empty = true;

    UnreducedPartEval<T, G> eval_func;
    std::vector<UnreducedPartEval<T, G>> grad_funcs;

    array::Array<T> fft_comp;
    std::vector<array::Array<T>> grad_fft_comp;

    public:

    std::map<uint, fourier::CorrectedFourierSeries<T, G>> *series;

    UnreducedPart();

    UnreducedPart(std::vector<Term<T, G>> terms, std::map<uint, fourier::CorrectedFourierSeries<T, G>> *series,
                  const prod::Domain1D<G> &domain, luint n_freq = 0);

    void setEvalFunc();

    void update();

    luint nFreq() const;

    T compute(const G arg) const; // Introduced for consistency-based discrepancies

    T computeDeriv(const G arg, luint param_idx) const;

    T getFourier(luint comp_idx) const; // , const prod::Domain1D<G>& domain

    T getDerivFourier(luint comp_idx, luint param_idx) const;    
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
    std::vector<std::vector<uint>> params_occurence;

    std::map<uint, fourier::CorrectedFourierSeries<T, G>> *solution_series;

    using iterator = Term<T, G>*;
    iterator begin() {return terms.data();}
    iterator end() {return terms.data() + terms.size();}

    using const_iterator = Term<T, G> const*;
    const_iterator begin() const {return terms.data();}
    const_iterator end() const {return terms.data() + terms.size();}

    Equation();

    Equation(std::vector<Term<T, G>> &terms);

    std::pair<std::set<uint>, std::map<uint, uint>> aggregate_var_info() const;

    void setSeries(std::map<uint, fourier::CorrectedFourierSeries<T, G>> *solution_series, 
                   luint n_freq, const prod::Domain1D<G>& domain, bool include_heaviside, G heaviside_eps);

    // std::vector<int> orders();

    // std::vector<int> variables();

    luint getParamCount();

    std::vector<std::vector<std::pair<uint, luint>>> getParametersKeys() const;

    std::pair<T, std::vector<T>> getODParamMultipliers(const basisfunc::Harmonic<T, G>& basis_exp, luint exp_idx, 
                                                       const std::map<uint, fourier::CorrectedFourierSeries<T, G>>& series,
                                                       const std::vector<std::vector<std::pair<uint, luint>>>& keys,
                                                       const prod::Domain1D<G>& domain) const;

    std::pair<T, std::vector<T>> getCParamMultipliers(const std::map<uint, 
                                                                     fourier::CorrectedFourierSeries<T, G>>& series,
                                                      const std::vector<std::vector<std::pair<uint, luint>>>& keys,
                                                      G left, G right, 
                                                      const prod::Domain1D<G>& domain) const;
};

template <typename T, typename G>
std::pair<std::vector<uint>, std::vector<uint>> aggregateSystemVarInfo(const std::vector<Equation<T, G>>& equations); 

} // namespace gallite::equation