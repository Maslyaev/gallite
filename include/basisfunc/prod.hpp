#pragma once 

// #include <basisfunc/basis.hpp>

#include <complex>
#include <functional>

#include "array/array.hpp"

namespace gallite::prod{

// template <typename T>
// T getPI();

template <typename T>
bool closeToInt(T value, T eps);

template <typename T>
bool floatCloseToInt(T value, T eps);

template <typename T>
bool complexCloseToInt(T value, T eps);

int factorial_stirling(int n);

int factorial_straight(int n);

int combnum(int n, int k);

template <typename T>
class LegendrePoly {
    bool default_domain = true; // Remove declaration
    int order;
    array::Array<T> alpha; // Coefficients of the polynomials (undivided by 2^{-n})
    array::Array<T> beta; // Coefficients of the polynomials of reduced order to calc derivs (undivided by 2^{-n})

    std::function<T(T)> callable; // Callable polynomial
    std::function<T(T)> deriv_callable; // Callable derivative of the polynomial

    public:
    array::Array<T> roots;
    array::Array<T> quadrature_coeff;

    LegendrePoly();

    LegendrePoly(int order);

    array::Array<T> operator()(array::Array<T> inp);

    array::Array<T> getRoots() const;

    array::Array<T> getQuadratureCoeff() const;
};


template <typename T, typename G>
T quad_integrate(const std::function<T(G)>& func, const LegendrePoly<G>& poly, G left, G right);

template <typename T, typename G>
T quad_integrate(const std::function<T(G)>& func,
                 const std::function<T(std::tuple<int, int>)>& grid_eval_part,
                 const LegendrePoly<G>& poly,
                 int interval_idx, G left, G right);

template <typename G>
struct Domain1D{
    array::Array<G> grid;
    array::Array<G> freqs;
    LegendrePoly<G> interp_polynomial;

    Domain1D();

    Domain1D(G left, G right, 
             array::Array<G>& discontinuities,
             int legendre_poly_order = 5); 

    Domain1D(array::Array<G>& grid, // Implement optional integration method?
             int legendre_poly_order = 5);              
    
    void setFreqs(array::Array<G>& freqs);

    array::Array<G>& getFreqs();

    int size() const;

    G left();

    G right();

    array::Array<G> discontinuities() const;

    std::tuple<array::Array<G>, array::Array<G>, array::Array<G>>
        valsFromFunc(std::function<G(G)> func, bool include_discont, G eps) const;
};


template <typename T, typename G>
T integrate(const std::function<T(G)>& func, const Domain1D<G>& domain);

template <typename T, typename G>
T integrate_GQ(const std::function<T(G)>& func, const Domain1D<G>& domain);

template <typename T, typename G>
T integrate_GQ(const std::function<T(G)>& func,
               const std::function<T(std::tuple<int, int>)>& grid_eval_part,
               const Domain1D<G>& domain);

} // namespace gallite::basisfun