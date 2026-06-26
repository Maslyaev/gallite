#pragma once 

// #include <basisfunc/basis.hpp>

#include <complex>
#include <functional>

#include "array/array.hpp"
#include "basisfunc/basis.hpp"

typedef unsigned int uint;
typedef long unsigned int luint;

namespace gallite::prod{

template <typename T>
bool closeToInt(T value, T eps);

template <typename T>
bool floatCloseToInt(T value, T eps);

template <typename T>
bool complexCloseToInt(T value, T eps);

uint factorial_stirling(uint n);

uint factorialStraight(uint n);

uint combnum(uint n, uint k);

template <typename T>
class LegendrePoly {
    bool default_domain = true; // Remove declaration

    array::Array<T> alpha; // Coefficients of the polynomials (undivided by 2^{-n})
    array::Array<T> beta; // Coefficients of the polynomials of reduced order to calc derivs (undivided by 2^{-n})

    std::function<T(T)> callable; // Callable polynomial
    std::function<T(T)> deriv_callable; // Callable derivative of the polynomial

    array::Array<T> roots;
    array::Array<T> quadrature_coeff;

    public:
    uint order;

    LegendrePoly();

    LegendrePoly(uint order);

    array::Array<T> operator()(array::Array<T> inp);

    array::Array<T> calculateRoots() const;

    array::Array<T> calculateQuadratureCoeff() const;

    array::Array<T> getRoots() const;

    array::Array<T> getQuadratureCoeff() const;
};


template <typename T, typename G>
T quad_integrate(const std::function<T(G)>& func, const LegendrePoly<G>& poly, G left, G right);

template <typename T>
array::Array<T> arrayFromGridFunc(std::function<T(std::tuple<luint, luint>)> grid_func, 
                                  luint subdomain_idx, luint domain_size);

template <typename T, typename G>
T quad_integrate(const std::vector<basisfunc::TermExpEvalPart<T, G>>& func,
                 const std::vector<std::pair<T, std::function<G(std::tuple<luint, luint>)>>>& grid_eval_part,
                 const LegendrePoly<G>& poly,
                 luint interval_idx, G left, G right);

template <typename G>
struct Domain1D{
    array::Array<G> grid;
    array::Array<G> freqs;
    LegendrePoly<G> interp_polynomial;

    Domain1D();

    Domain1D(G left, G right,
             array::Array<G>& discontinuities,
             uint legendre_poly_order = 5);

    Domain1D(array::Array<G>& grid, // Implement optional integration method?
             uint legendre_poly_order = 5, bool preserve_grid = false);
    
    void setFreqs(array::Array<G>& freqs);

    array::Array<G>& getFreqs();

    luint size(bool for_fft = false) const;

    G left() const;

    G right(const bool for_fft = false) const;

    G at(lint idx) const;

    array::Array<G> discontinuities() const;

    array::Array<G> getGrid(const bool for_fft = false) const;

    G getStep() const;

    std::tuple<array::Array<G>, array::Array<G>, array::Array<G>>
        valsFromFunc(std::function<G(G)> func, bool include_discont, G eps, bool for_fft = false) const;
};


template <typename T, typename G>
T integrate(const std::function<T(G)>& func, const Domain1D<G>& domain);

template <typename T, typename G>
T integrate_GQ(const std::function<T(G)>& func, const Domain1D<G>& domain);

template <typename T, typename G>
T integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<T, G>>& func,
               const std::vector<std::pair<T, std::function<G(std::tuple<luint, luint>)>>>& grid_eval_part,
               const Domain1D<G>& domain);

} // namespace gallite::basisfun