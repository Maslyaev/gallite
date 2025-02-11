#include <cstdlib>

#include <cmath>
#include <stdexcept>
#include <functional>
#include <complex>
#include <numeric>

#include <basisfunc/prod.hpp>

#include <array/array.hpp>
#include <array/linalg.hpp>
#include <basisfunc/basis.hpp>


namespace gallite::prod{

constexpr double PI = 3.14159265358979323846;
constexpr double E = 2.71828182845904523536;


int factorial_stirling(int n)
{
    // just for fun, too costly for low-n factorials 
    double res = std::sqrt(2.0*n*PI) * std::pow(1.0*n / E, n) * (1 + 1.0/(12.0*n) + 1.0/(288*std::pow(n, 2)));
    //Check nessesity of mult.
    return static_cast <int> (std::round(res));
}


int factorial_straight(int n)
{
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    int res = 1;
    for (int i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}


int combnum(int n, int k)
{
    double combs = 1.0 * factorial_straight(n) /
                   (factorial_straight(k) * factorial_straight(n-k));
    return  static_cast <int> (std::round(combs));
}


template <typename T>
LegendrePoly<T>::LegendrePoly(){}

template <typename T>
LegendrePoly<T>::LegendrePoly(int order)
: order(order)
{
    // default_domain = true;
    int poly_terms_num = (int) std::floor(1.0 * order / 2.0); 
    alpha = array::Array<T>{poly_terms_num};

    int deriv_terms_num = (int) std::floor(1.0 * (order - 1) / 2.0);
    this->beta = array::Array<T>{deriv_terms_num};

    double c = alpha[0];
    for(int cur_ord = 0; cur_ord < poly_terms_num; cur_ord++)
    {
        alpha.push_back((std::pow(-1, cur_ord) * combnum(order, cur_ord) * combnum(2*order - 2*cur_ord, order)));
        if (cur_ord < deriv_terms_num)
            beta.push_back((std::pow(-1, cur_ord) * combnum(order-1, cur_ord) *
                            combnum(2*(order-1) - 2*cur_ord, order-1)));
    }

    callable = [this](T x){T sum{0};
                            for (int cur_ord = 0; cur_ord < this->alpha.size(); cur_ord++)
                            {
                                sum += std::pow(-1, cur_ord) * this->alpha[cur_ord] *
                                    std::pow(x, (this->order - 2*cur_ord));
                            }
                            return 1./std::pow(2., this->order) * sum;
                            };

    deriv_callable = [this](T x){T full_ord_poly = - x * this->callable(x);
                                    T red_ord_poly = 0;
                                    for (int cur_ord = 0; cur_ord < this->beta.size(); cur_ord++)
                                    {
                                        red_ord_poly += std::pow(-1, cur_ord) * this->beta[cur_ord] *
                                                        std::pow(x, (this->order - 2*cur_ord));
                                    }
                                    red_ord_poly = 1./std::pow(2., this->order) * red_ord_poly;
                                    return this->order / (1 - std::pow(x, 2)) * (red_ord_poly - full_ord_poly);
                                    };
    this->roots = getRoots();
    this->quadrature_coeff = getQuadratureCoeff();
}

template <typename T>
array::Array<T> LegendrePoly<T>::operator()(array::Array<T> inp)
{
    // Introduce call in Arrs of according types, applied to each element of the array 
    return inp.apply(callable);
}

template <typename T>
array::Array<T> LegendrePoly<T>::getRoots() const
{
    array::Array<T> _roots;
    std::vector<T> res;
    _roots.reserve(order);

    for (int root_idx = 1; root_idx <= order; root_idx++)
        _roots.push_back((callable, deriv_callable, order, root_idx));
    
    return _roots;
}

template <typename T>
array::Array<T> LegendrePoly<T>::getQuadratureCoeff() const
{
    return 2./((1 - this->roots.power(2)) * this->roots.apply(deriv_callable).power(2));
}

template <typename T>
T LegendrePoly<T>::integrate(const std::function<T(T)>& func, T left = static_cast <T> (-1.), 
                             T right = static_cast <T> (1.)) const
{
    array::Array<T> integr_points = (right - left)/2. * this->roots + (right + left)/2.;
    return (right - left)/2. * (integr_points.apply(func) * polynomial.quadrature_coeff).sum();
}


Domain1D::Domain1D(){}

Domain1D::Domain1D(std::complex<double> left, std::complex<double> right, 
                   array::Array<std::complex<double>>& discontinuities,
                   int legendre_poly_order = 5)
{
    grid = array::Array<std::complex<double>>(discontinuities.size() + 2);
    grid.at(0) = left; 
    grid.at(grid.size() - 1) = right;
    for (int discont_idx = 0; discont_idx < discontinuities.size(); discont_idx++)
        grid.at(discont_idx + 1) = discontinuities.at(discont_idx);

    interp_polynomial = LegendrePoly<std::complex<double>>(legendre_poly_order);
}
    
int Domain1D::size() const
{
    return grid.size();
}

std::complex<double> Domain1D::integrate(const std::function<std::complex<double>(std::complex<double>)>& func) const
{
    std::complex<double> integral_value(0.);
    for (int subdomain_idx = 0; subdomain_idx < grid.size() - 1; subdomain_idx++)
        integral_value += interp_polynomial.integrate(func, grid.at(subdomain_idx), grid.at(subdomain_idx + 1));
    return integral_value;
}

std::complex<double> Domain1D::left()
{
    return grid.at(0);
}

std::complex<double> Domain1D::right()
{
    return grid.at(grid.size()-1);
}

array::Array<std::complex<double>*> Domain1D::discontinuities()
{
    std::vector<std::complex<double>*> reference_vector;
    reference_vector.reserve(grid.size() - 2);
    for (int elem_idx = 1; elem_idx < grid.size() - 1; elem_idx++)
    {
        reference_vector.push_back( &(grid.at(elem_idx)));
    }

    array::Array<std::complex<double>*> discont_loc(grid.size() - 2);
    discont_loc.from_vector(reference_vector);
    return discont_loc;
}

} // namespace gallite::basisfun