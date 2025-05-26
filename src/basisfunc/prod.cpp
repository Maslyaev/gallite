#include <cstdlib>
#include <iostream>

#include <cmath>
#include <stdexcept>
#include <functional>
#include <complex>
#include <numeric>
#include <Python.h>

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "array/optimize.hpp"
#include "basisfunc/basis.hpp"

#include "basisfunc/prod.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite::prod{

constexpr float E = 2.7182818;

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

template <typename T>
bool closeToInt(T value, T eps)
{
    if constexpr (std::is_same<T, complexf>::value || std::is_same<T, complexd>::value ||
                  std::is_same<T, complexdd>::value)
    {
        return complexCloseToInt<T>(value, eps);
    }
    else if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value ||
                       std::is_same<T, long double>::value)
    {
        return floatCloseToInt<T>(value, eps);
    }
}

template <typename T>
bool floatCloseToInt(T value, T eps)
{
    return std::abs(value - std::round(value)) < eps;
}

template <typename T>
bool complexCloseToInt(T value, T eps)
{
    return (floatCloseToInt(value.real(), std::abs(eps)) && floatCloseToInt(value.imag(), std::abs(eps)));
}

int factorial_stirling(int n)
{
    // just for fun, too costly for low-n factorials 
    float res = std::sqrt(2.0*n*getPI<float>()) * std::pow(1.0*n / E, n) * (1 + 1.0/(12.0*n) + 1.0/(288*std::pow(n, 2)));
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
    int res = static_cast <int> (std::round(combs));
    return res;
}


template <typename G>
LegendrePoly<G>::LegendrePoly(){}

template <typename G>
LegendrePoly<G>::LegendrePoly(int order)
: order(order)
{
    // default_domain = true;
    int poly_terms_num = (int) std::floor(1.0 * order / 2.0) + 1; 
    alpha = array::Array<G>{poly_terms_num};

    int deriv_terms_num = (int) std::floor(1.0 * (order - 1) / 2.0) + 1;
    this->beta = array::Array<G>{deriv_terms_num};

    // G c = alpha.at(0);
    for(int cur_ord = 0; cur_ord < poly_terms_num; cur_ord++)
    {
        alpha.at(cur_ord) = G(std::pow(-1, cur_ord) * combnum(order, cur_ord) * combnum(2*order - 2*cur_ord, order));
        if (cur_ord < deriv_terms_num)
            beta.at(cur_ord) = G(std::pow(-1, cur_ord) * combnum(order-1, cur_ord) *
                                 combnum(2*(order-1) - 2*cur_ord, order-1));
    }

    callable = std::function<G(G)>([this](G x)
                                   {G sum = static_cast<G> (0.);
                                    for (int cur_ord = 0; cur_ord < this->alpha.size(); cur_ord++)
                                    {
                                        sum +=  this->alpha.at(cur_ord) * // static_cast<G>(std::pow(-1, cur_ord)) *
                                                std::pow(x, (this->order - 2*cur_ord));
                                    }
                                    return static_cast <G> (1./std::pow(2., this->order)) * sum;
                                    });

    deriv_callable = std::function<G(G)>([this](G x){
                                          G full_ord_poly = this->callable(x) * (- x);
                                          G red_ord_poly = static_cast<G> (0);
                                          for (int cur_ord = 0; cur_ord < this->beta.size(); cur_ord++)
                                          {

                                              red_ord_poly += this->beta.at(cur_ord) * // G(std::pow(-1, cur_ord)) * 
                                                              std::pow(x, (this->order - 1 - 2*cur_ord));
                                          }
                                          red_ord_poly = G(1./std::pow(2., this->order - 1)) * red_ord_poly;
                                          return static_cast<G> (this->order) / 
                                                 (static_cast<G> (1.) - std::pow(x, 2)) * (red_ord_poly - full_ord_poly);
                                        });
    this->roots = getRoots();
    this->quadrature_coeff = getQuadratureCoeff();
}

template <typename G>
array::Array<G> LegendrePoly<G>::operator()(array::Array<G> inp)
{
    // Introduce call in Arrs of according types, applied to each element of the array 
    return inp.apply(callable);
}

template <typename G>
array::Array<G> LegendrePoly<G>::getRoots() const
{
    array::Array<G> _roots(order);
    optimize::LegendrePolyInitPos<G> initial_pos_generator;

    for (int root_idx = 1; root_idx <= order; root_idx++)
    {
        G position = initial_pos_generator(root_idx, order);

        _roots.at(root_idx - 1) = optimize::newton_opt<G>(callable, deriv_callable, position);
    }
    
    // std::cout << "Legendre poly of ord " << order << ": roots ";    
    // for (auto const& root : _roots)
    //     std::cout << root << ", ";
    // std::cout << '\n';    

    return _roots;
}

template <typename G>
array::Array<G> LegendrePoly<G>::getQuadratureCoeff() const
{
    array::Array<G> quad_coeff_temp = this->roots;
    array::Array<G> quad_squared = quad_coeff_temp.power(2);
    quad_coeff_temp = quad_coeff_temp.apply(deriv_callable).power(2); // Ugly code to avoid operator errors with r- and lvalues; TODO: refactor
    quad_coeff_temp = (static_cast<G> (1.) - quad_squared) * quad_coeff_temp;


    array::Array<G> res = static_cast<G> (2.)/quad_coeff_temp;
    // std::cout << "Legendre poly of ord " << order << ": weights ";
    // for (auto const& weight : res)
    //     std::cout << weight << ", ";
    // std::cout << '\n';

    return res;
}


template <typename T, typename G>
T quad_integrate(const std::function<T(G)>& func, const LegendrePoly<G>& poly, G left, G right) // Better optimize, possibly introduce storing roots points as T
{
    array::Array<G> integr_points = poly.roots;
    integr_points = (right - left)/G(2.) * integr_points + (right + left)/G(2.);
    array::Array<T> temp = array::matchTypes<T, G>(poly.quadrature_coeff);
    temp = array::apply<T, G>(integr_points, func) * temp;
    return T(right - left) / T(2.) * (temp).sum();
}

template <typename T>
array::Array<T> arrayFromGridFunc(std::function<T(std::tuple<int, int>)> grid_func, 
                                  int subdomain_idx, int domain_size)
{
    array::Array<T> res(domain_size);
    for (unsigned int idx = 0; idx < domain_size; idx++)
    {
        res.at(idx) = grid_func(std::make_tuple(subdomain_idx, idx));
    }
    return res;
}

template <typename T, typename G>
T quad_integrate(const std::function<T(G)>& func,
                 const std::function<G(std::tuple<int, int>)>& grid_eval_part,
                 const LegendrePoly<G>& poly,
                 int interval_idx, G left, G right)
{
    array::Array<G> integr_points = poly.roots;
    integr_points = (right - left)/G(2.) * integr_points + (right + left)/G(2.);
    array::Array<G> grid_funcs = arrayFromGridFunc<G>(grid_eval_part, interval_idx, poly.order) * poly.quadrature_coeff;

    array::Array<T> temp = array::matchTypes<T, G>(grid_funcs);
    temp = array::apply<T, G>(integr_points, func) * temp;
    
    return T(right - left) / T(2.) * (temp).sum();
}


template <typename G>
Domain1D<G>::Domain1D(){}

template <typename G>
Domain1D<G>::Domain1D(G left, G right, 
                      array::Array<G>& discontinuities,
                      int legendre_poly_order) //  = 5
{
    grid = array::Array<G>(discontinuities.size() + 2);
    grid.at(0) = left; 
    grid.at(grid.size() - 1) = right;
    for (int discont_idx = 0; discont_idx < discontinuities.size(); discont_idx++)
        grid.at(discont_idx + 1) = discontinuities.at(discont_idx);

    interp_polynomial = LegendrePoly<G>(legendre_poly_order);
}

template <typename G>
Domain1D<G>::Domain1D(array::Array<G>& grid,
                      int legendre_poly_order) //  = 5
: grid(grid)
{
    interp_polynomial = LegendrePoly<G>(legendre_poly_order);
}

template <typename G>
void Domain1D<G>::setFreqs(array::Array<G>& freqs)
{
    this->freqs = freqs;
}

template <typename G>
array::Array<G>& Domain1D<G>::getFreqs()
{
    return this->freqs;
}
    
template <typename G>
int Domain1D<G>::size() const
{
    return grid.size();
}

template <typename G>
G Domain1D<G>::left()
{
    G leftval = grid.at(0);
    return leftval;
}

template <typename G>
G Domain1D<G>::right()
{
    G rightval = grid.at(grid.size()-1);
    return rightval;
}

template <typename G>
array::Array<G> Domain1D<G>::discontinuities() const
{
    std::vector<G> dicont_loc_vector;
    dicont_loc_vector.reserve(grid.size() - 2);
    int gs = grid.size() - 1;
    for (int elem_idx = 1; elem_idx < gs; elem_idx++)
    {
        dicont_loc_vector.push_back( grid.at(elem_idx));
    }

    array::Array<G> discont_loc(grid.size() - 2);
    discont_loc.from_vector(dicont_loc_vector);
    return discont_loc;
}

template <typename G>
std::tuple<array::Array<G>, array::Array<G>, array::Array<G>> 
    Domain1D<G>::valsFromFunc(const std::function<G(G)> func, bool include_discont, G eps) const
{

    if (include_discont && (eps > (this->grid(1) - this->grid(0))/G(2.)))
        throw std::runtime_error("EPS exceeds grid step, calculations terminated due to high expected error.");

    array::Array<G> coeff_vals_legendre = array::zeros({this->size() - 1, this->interp_polynomial.order});
    array::Array<G> point_based_diffs;

    array::Array<G> init_end_val(2);
    init_end_val.at(0) = func(this->left());
    init_end_val.at(1) = func(this->right());
    
    // TODO: consider implementing vectorized calls via PyObject_Vectorcall(...)
    for (int subdomain_idx = 0; subdomain_idx < this->size() - 1; subdomain_idx++)
    {
        G v_plus((this->grid.at(subdomain_idx+1) + this->grid.at(subdomain_idx))/G(2.));
        G v_minus((this->grid.at(subdomain_idx+1) - this->grid.at(subdomain_idx))/G(2.));
        
        for (int root_idx = 0; root_idx < this->interp_polynomial.order, root_idx++)
            coeff_vals_legendre[std::make_tuple<int, int>(subdomain_idx, root_idx)] = 
                func(v_minus*this->interp_polynomial.roots + v_plus);
    }

    if (include_discont)
    {
        point_based_diffs = array::zeros<G>({this->size() - 2, 2});
        for (int discont_loc_idx = 0; discont_loc_idx < this->size() - 2; discont_loc_idx++)
        {
            point_based_diffs[std::make_tuple<int, int>(discont_loc_idx, 0)] = func(this->grid.at(discont_loc_idx + 1) - eps);
            point_based_diffs[std::make_tuple<int, int>(discont_loc_idx, 1)] = func(this->grid.at(discont_loc_idx + 1) + eps);
        }
    }
    else
    {
        point_based_diffs = array::Array<G>(0);
    }

    return std::make_tuple(coeff_vals_legendre, init_end_val, point_based_diffs);
}

// template <typename G>
// array::Array<G*> Domain1D<G>::discontinuities()
// {
//     std::vector<G*> reference_vector;
//     reference_vector.reserve(grid.size() - 2);
//     for (int elem_idx = 1; elem_idx < grid.size() - 1; elem_idx++)
//     {
//         reference_vector.push_back( &(grid.at(elem_idx)));
//     }

//     array::Array<G*> discont_loc(grid.size() - 2);
//     discont_loc.from_vector(reference_vector);
//     return discont_loc;
// }

template <typename T, typename G>
T integrate(const std::function<T(G)>& func, const Domain1D<G>& domain)
{
    T step(domain.grid.at(1) - domain.grid.at(0)); // We shall assume uniform steps
    int subdomain_idx;
    int gs = domain.grid.size();
    array::Array<T> temp_val(gs-1);

    // #pragma omp parallel for shared(domain, func, step, temp_val, gs) private(subdomain_idx)
    for (int subdomain_idx = 0; subdomain_idx < gs - 1; subdomain_idx++)
    {
        temp_val.at(subdomain_idx) = (func(domain.grid.at(subdomain_idx+1)) + func(domain.grid.at(subdomain_idx))) * step;
    }
    
    T integral_value = static_cast<T>(0.5) * temp_val.sum();
    
    return integral_value;
}

template <typename T, typename G>
T integrate_GQ(const std::function<T(G)>& func, const Domain1D<G>& domain)
{
    int subdomain_idx;    
    int gs = domain.grid.size();
    array::Array<T> temp_val(gs-1);
    
    for (int subdomain_idx = 0; subdomain_idx < gs - 1; subdomain_idx++)
    {
        temp_val.at(subdomain_idx) = quad_integrate<T, G>(func, domain.interp_polynomial,
                                                          domain.grid.at(subdomain_idx),
                                                          domain.grid.at(subdomain_idx + 1));
    }
    T integral_value = temp_val.sum();
    return integral_value;
}

template <typename T, typename G>
T integrate_GQ(const std::function<T(G)>& func,
               const std::function<T(std::tuple<int, int>)>& grid_eval_part,
               const Domain1D<G>& domain)
{
    int subdomain_idx;    
    int gs = domain.grid.size();
    array::Array<T> temp_val(gs-1);
    
    for (int subdomain_idx = 0; subdomain_idx < gs - 1; subdomain_idx++)
    {
        temp_val.at(subdomain_idx) = quad_integrate<T, G>(func, 
                                                          grid_eval_part, 
                                                          domain.interp_polynomial,
                                                          subdomain_idx,
                                                          domain.grid.at(subdomain_idx),
                                                          domain.grid.at(subdomain_idx + 1));
    }
    T integral_value = temp_val.sum();
    return integral_value;
}


// Explicit instantiation

// closeToInt

template bool closeToInt<float>(float value, float eps);
template bool floatCloseToInt<float>(float value, float eps);

template bool closeToInt<double>(double value, double eps);
template bool floatCloseToInt<double>(double value, double eps);

template bool closeToInt<long double>(long double value, long double eps);
template bool floatCloseToInt<long double>(long double value, long double eps);

template bool closeToInt<complexf>(complexf value, complexf eps);
template bool complexCloseToInt<complexf>(complexf value, complexf eps);

template bool closeToInt<complexd>(complexd value, complexd eps);
template bool complexCloseToInt<complexd>(complexd value, complexd eps);

template bool closeToInt<complexdd>(complexdd value, complexdd eps);
template bool complexCloseToInt<complexdd>(complexdd value, complexdd eps);

// LegendrePoly

template class LegendrePoly<float>;

template class LegendrePoly<double>;

template class LegendrePoly<long double>;

template class LegendrePoly<complexf>;

template class LegendrePoly<complexd>;

template class LegendrePoly<complexdd>;

// quad_integrate templates

template float quad_integrate<float, float>(const std::function<float(float)>& func, 
                                            const LegendrePoly<float>& poly,
                                            float left, float right);

template complexf quad_integrate<complexf, float>(const std::function<complexf(float)>& func,
                                                  const LegendrePoly<float>& poly,
                                                  float left, float right);

template complexf quad_integrate<complexf, complexf>(const std::function<complexf(complexf)>& func,
                                                     const LegendrePoly<complexf>& poly,
                                                     complexf left, complexf right);


template double quad_integrate<double, double>(const std::function<double(double)>& func, 
                                               const LegendrePoly<double>& poly,
                                               double left, double right);

template complexd quad_integrate<complexd, double>(const std::function<complexd(double)>& func,
                                                   const LegendrePoly<double>& poly,
                                                   double left, double right);

template complexd quad_integrate<complexd, complexd>(const std::function<complexd(complexd)>& func,
                                                     const LegendrePoly<complexd>& poly,
                                                     complexd left, complexd right);


template long double quad_integrate<long double, long double>(const std::function<long double(long double)>& func,
                                                              const LegendrePoly<long double>& poly,
                                                              long double left, long double right);

template complexdd quad_integrate<complexdd, long double>(const std::function<complexdd(long double)>& func,
                                                          const LegendrePoly<long double>& poly,
                                                          long double left, long double right);

template complexdd quad_integrate<complexdd, complexdd>(const std::function<complexdd(complexdd)>& func,
                                                        const LegendrePoly<complexdd>& poly,
                                                        complexdd left, complexdd right);

// Rework to make domain accept templated parameter:

template class Domain1D<float>;

template class Domain1D<double>;

template class Domain1D<long double>;

template class Domain1D<complexf>;

template class Domain1D<complexd>;

template class Domain1D<complexdd>;

// integrate templates

template float integrate(const std::function<float(float)>& func, const Domain1D<float>& domain);

template complexf integrate(const std::function<complexf(float)>& func, const Domain1D<float>& domain);

template complexf integrate(const std::function<complexf(complexf)>& func, const Domain1D<complexf>& domain);

template double integrate(const std::function<double(double)>& func, const Domain1D<double>& domain);

template complexd integrate(const std::function<complexd(double)>& func, const Domain1D<double>& domain);

template complexd integrate(const std::function<complexd(complexd)>& func, const Domain1D<complexd>& domain);

template long double integrate(const std::function<long double(long double)>& func, const Domain1D<long double>& domain);

template complexdd integrate(const std::function<complexdd(long double)>& func, const Domain1D<long double>& domain);

template complexdd integrate(const std::function<complexdd(complexdd)>& func, const Domain1D<complexdd>& domain);

// Integrate with gaussian quadratures:

template float integrate_GQ(const std::function<float(float)>& func, const Domain1D<float>& domain);

template complexf integrate_GQ(const std::function<complexf(float)>& func, const Domain1D<float>& domain);

template complexf integrate_GQ(const std::function<complexf(complexf)>& func, const Domain1D<complexf>& domain);

template double integrate_GQ(const std::function<double(double)>& func, const Domain1D<double>& domain);

template complexd integrate_GQ(const std::function<complexd(double)>& func, const Domain1D<double>& domain);

template complexd integrate_GQ(const std::function<complexd(complexd)>& func, const Domain1D<complexd>& domain);

template long double integrate_GQ(const std::function<long double(long double)>& func, const Domain1D<long double>& domain);

template complexdd integrate_GQ(const std::function<complexdd(long double)>& func, const Domain1D<long double>& domain);

template complexdd integrate_GQ(const std::function<complexdd(complexdd)>& func, const Domain1D<complexdd>& domain);

} // namespace gallite::basisfun