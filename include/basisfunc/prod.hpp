// #include <basisfunc/basis.hpp>
#include <complex>
#include <functional>

namespace gallite::prod{

// template <typename T>
// float dotprod(BasisFunction a, BasisFunction b);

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

    public:

    LegendrePoly(){}

    LegendrePoly(int order);

    array::Array<T> operator()(array::Array<T> inp);

    array::Array<T> getRoots();

    array::Array<T> getQuadratureCoeff();

    // array::Array<T> shiftRoots(T left, T right);

   T integrate(std::function<T(T)>& func, T left = static_cast <T> (-1.), T right = static_cast <T> (1.));    
};



// template <typename T>
// T gldotprod(std::function<T(T)> a, std::function<T(T)> b, LegendrePoly<T> polynomial);

// template <typename T>
// T gldotprod(std::function<std::complex<T>(T)> a, std::function<std::complex<T>(T)> b, LegendrePoly<T> polynomial);

struct Domain1D{
    // std::vector<int> size;
    array::Array<std::complex<double>> grid;
    LegendrePoly<std::complex<double>> interp_polynomial;

    Domain1D(std::complex<double> left, std::complex<double> right, 
             array::Array<std::complex<double>>& discontinuities,
             int legendre_poly_order = 5); 
    
    std::complex<double> integrate(std::function<std::complex<double>(std::complex<double>)>& func);
};

} // namespace gallite::basisfun