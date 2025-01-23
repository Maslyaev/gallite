// #include <basisfunc/basis.hpp>
#include <complex>
#include <functional>

namespace gallite::prod{

template <typename T>
float dotprod(BasisFunction a, BasisFunction b);

template <typename T>
class LegendrePoly {
    public:

    LegendrePoly(int order);

    array::Array<T> operator()(array::Array<T> inp);

    array::Array<T> getRoots();

    array::Array<T> getQuadratureCoeff();

    array::Array<T> shiftRoots(T left, T right);
};

int factorial_stirling(int n);

int factorial_straight(int n);

int combnum(int n, int k);

// template <typename T>
// T gldotprod(std::function<T(T)> a, std::function<T(T)> b, LegendrePoly<T> polynomial);

// template <typename T>
// T gldotprod(std::function<std::complex<T>(T)> a, std::function<std::complex<T>(T)> b, LegendrePoly<T> polynomial);

template <typename T>
T integrate(std::function<T(T)> func, LegendrePoly<T> polynomial);

template <typename T>
T glDotProd(std::function<T(T)> a, std::function<T(T)> b, LegendrePoly<T> polynomial);

} // namespace gallite::basisfun