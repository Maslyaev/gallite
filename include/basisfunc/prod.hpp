#pragma once 

// #include <basisfunc/basis.hpp>

#include <complex>
#include <functional>

#include "array/array.hpp"

namespace gallite::prod{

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

   T integrate(const std::function<T(T)>& func, T left = static_cast <T> (-1.), T right = static_cast <T> (1.)) const;
};


struct Domain1D{
    array::Array<std::complex<double>> grid;
    LegendrePoly<std::complex<double>> interp_polynomial;

    Domain1D();

    Domain1D(std::complex<double> left, std::complex<double> right, 
             array::Array<std::complex<double>>& discontinuities,
             int legendre_poly_order = 5); 
    
    int size() const; 

    std::complex<double> integrate(const std::function<std::complex<double>(std::complex<double>)>& func) const;

    std::complex<double> left();

    std::complex<double> right();

    array::Array<std::complex<double>*> discontinuities();   // std::vector<std::complex<double>*>
};

} // namespace gallite::basisfun