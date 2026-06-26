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

typedef unsigned int uint;
typedef long unsigned int luint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;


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


uint factorial_stirling(uint n)
{
    // just for fun, too costly for low-n factorials 
    long double res = std::sqrt(2.0*n*getPI<long double>()) * std::pow(1.0*n / E, static_cast<long double>(n)) *
                      (1 + 1.0/(12.0*n) + 1.0/(288*std::pow(n, static_cast<long double>(2))));
    //Check nessesity of mult.
    return static_cast <uint> (std::round(res));
}


uint factorialStraight(uint n)
{
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    uint res = 1;
    for (uint i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}


uint combnum(uint n, uint k)
{
    double combs = 1.0 * factorialStraight(n) /
                   (factorialStraight(k) * factorialStraight(n-k));
    uint res = static_cast <uint> (std::round(combs));
    return res;
}


template <typename G>
LegendrePoly<G>::LegendrePoly(){}

template <typename G>
LegendrePoly<G>::LegendrePoly(uint order)
: order(order)
{
    luint poly_terms_num = static_cast<luint>(std::floor(1.0 * order / 2.0) + 1); 
    alpha = array::Array<G>{poly_terms_num};

    luint deriv_terms_num = static_cast<luint>(std::floor(1.0 * (order - 1) / 2.0) + 1);
    beta = array::Array<G>{deriv_terms_num};

    for(luint cur_ord = 0; cur_ord < poly_terms_num; cur_ord++)
    {
        alpha.at(cur_ord) = G(std::pow(-1, cur_ord) * combnum(order, cur_ord) * combnum(2*order - 2*cur_ord, order));
        if (cur_ord < deriv_terms_num)
            beta.at(cur_ord) = G(std::pow(-1, cur_ord) * combnum(order-1, cur_ord) *
                                 combnum(2*(order-1) - 2*cur_ord, order-1));
    }

    callable = std::function<G(G)>([this](G x)
                                   {G sum = static_cast<G> (0.);
                                    for (luint cur_ord = 0; cur_ord < this->alpha.size(); cur_ord++)
                                    {
                                        sum +=  this->alpha.at(cur_ord) * std::pow(x, G(this->order - 2*cur_ord));
                                    }
                                    return G(1.)/std::pow(G(2.), G(this->order)) * sum; // static_cast <G> ( )
                                    });

    deriv_callable = std::function<G(G)>([this](G x){
                                          G full_ord_poly = this->callable(x) * (- x);
                                          G red_ord_poly = static_cast<G> (0);
                                          for (luint cur_ord = 0; cur_ord < this->beta.size(); cur_ord++)
                                          {

                                              red_ord_poly += this->beta.at(cur_ord) * std::pow(x, G(this->order-1-2*cur_ord));
                                          }
                                          red_ord_poly = G(1.)/std::pow(G(2.), G(this->order - 1)) * red_ord_poly;
                                          return static_cast<G> (this->order) / 
                                                 (static_cast<G> (1.) - std::pow(x, G(2))) * (red_ord_poly - full_ord_poly);
                                        });
    this->roots = calculateRoots();
    this->quadrature_coeff = calculateQuadratureCoeff();
}

template <typename G>
array::Array<G> LegendrePoly<G>::operator()(array::Array<G> inp)
{
    // Introduce call in Arrs of according types, applied to each element of the array 
    return inp.apply(callable);
}

template <typename G>
array::Array<G> LegendrePoly<G>::calculateRoots() const
{
    luint order = static_cast<luint>(this->order);
    array::Array<G> roots_(order);
    optimize::LegendrePolyInitPos<G> initial_pos_generator;

    for (luint root_idx = 1; root_idx <= order; root_idx++)
    {
        G position = initial_pos_generator(root_idx, order);

        roots_.at(root_idx - 1) = optimize::newton_opt<G>(callable, deriv_callable, position);
    }
    
    return roots_;
}

template <typename G>
array::Array<G> LegendrePoly<G>::getRoots() const
{
    return this->roots;
}

template <typename G>
array::Array<G> LegendrePoly<G>::calculateQuadratureCoeff() const
{
    array::Array<G> quad_coeff_temp = this->getRoots();
    array::Array<G> quad_squared = quad_coeff_temp.power(2);
    quad_coeff_temp = quad_coeff_temp.apply(deriv_callable).power(2);
    quad_coeff_temp = (static_cast<G> (1.) - quad_squared) * quad_coeff_temp;


    array::Array<G> res = static_cast<G> (2.)/quad_coeff_temp;
    return res;
}

template <typename G>
array::Array<G> LegendrePoly<G>::getQuadratureCoeff() const
{
    return this->quadrature_coeff;
}


template <typename T, typename G>
T quad_integrate(const std::function<T(G)>& func, const LegendrePoly<G>& poly, G left, G right)
{
    array::Array<G> integr_points = poly.getRoots();
    integr_points = (right - left)/G(2.) * integr_points + (right + left)/G(2.);
    array::Array<T> temp = array::matchTypes<T, G>(poly.getQuadratureCoeff());
    temp = array::apply<T, G>(integr_points, func) * temp;
    return T(right - left) / T(2.) * (temp).sum();
}

template <typename T>
array::Array<T> arrayFromGridFunc(std::function<T(std::tuple<luint, luint>)> grid_func, 
                                  luint subdomain_idx, luint domain_size)
{
    array::Array<T> res = array::zeros<T>(domain_size);
    for (luint idx = 0; idx < domain_size; idx++)
    {
        res.at(idx) = grid_func(std::make_tuple(subdomain_idx, idx));
    }
    return res;
}

template <typename T, typename G>
T quad_integrate(const std::vector<basisfunc::TermExpEvalPart<T, G>>& func,
                 const std::vector<std::pair<T, std::function<G(std::tuple<luint, luint>)>>>& grid_eval_part,
                 const LegendrePoly<G>& poly,
                 luint interval_idx, G left, G right)
{
    array::Array<G> integr_points(poly.getRoots()), grid_funcs;
    array::Array<T> temp;

    integr_points = (right - left)/G(2.) * integr_points + (right + left)/G(2.);

    T integral_val(0.);

    // std::cout << "func.size() " << func.size() << '\n';
    for (luint term_idx = 0; term_idx < func.size(); term_idx++)
    {
        grid_funcs = poly.getQuadratureCoeff();
        grid_funcs = arrayFromGridFunc<G>(grid_eval_part.at(term_idx).second, interval_idx, poly.order) *
                     grid_funcs;

        temp = array::matchTypes<T, G>(grid_funcs);
        
        temp = array::apply<T, G>(integr_points, func.at(term_idx)) * temp;    
        
        // std::cout << term_idx << "-th term, value:"<< temp.sum() * grid_eval_part.at(term_idx).first << '\n';
        integral_val += temp.sum() * grid_eval_part.at(term_idx).first;
    }
    
    return T(right - left) / T(2.) * integral_val;
}


template <typename G>
Domain1D<G>::Domain1D(){}

template <typename G>
Domain1D<G>::Domain1D(G left, G right, 
                      array::Array<G>& discontinuities,
                      uint legendre_poly_order) //  = 5
{
    grid = array::Array<G>(discontinuities.size() + 2);

    // G grid_step = discontinuities.at(1) - discontinuities.at(0); 
    // implement grid regularity check

    grid.at(0) = left; 
    grid.at(grid.size() - 1) = right;
    for (luint discont_idx = 0; discont_idx < discontinuities.size(); discont_idx++)
        grid.at(discont_idx + 1) = discontinuities.at(discont_idx);

    interp_polynomial = LegendrePoly<G>(legendre_poly_order);
}

template <typename G>
Domain1D<G>::Domain1D(array::Array<G>& grid,
                      uint legendre_poly_order, bool preserve_grid) //  = 5
: grid(grid)
{
    if (!preserve_grid)
    {
        G step = grid.at(1) - grid.at(0);
        array::Array<G> final_node(1);
        final_node.at(0) = grid.at(-1) + step;
        
        this->grid.append(final_node);
    }
    std::cout << "Initialized domain with size: " << this->grid.size() << " and right point " << this->grid.at(-1) << '\n';
    interp_polynomial = LegendrePoly<G>(legendre_poly_order);
}

template <typename G>
void Domain1D<G>::setFreqs(array::Array<G>& freqs)
{
    if (freqs.size() != this->size(true))
        throw std::runtime_error("Mismatching number of fourier frequencies and nodes.");

    this->freqs = freqs;
}

template <typename G>
array::Array<G>& Domain1D<G>::getFreqs()
{
    return this->freqs;
}
    
template <typename G>
luint Domain1D<G>::size(bool for_fft) const
{
    if (for_fft)
        return grid.size() - 1;
    else
        return grid.size();
}

template <typename G>
G Domain1D<G>::left() const
{
    return grid.at(0);
}

template <typename G>
G Domain1D<G>::right(const bool for_fft) const
{
    if (for_fft)
        return grid.at(grid.size()-2);
    else
        return grid.at(grid.size()-1);
}

template <typename G>
G Domain1D<G>::at(lint idx) const
{
    return grid.at(idx);
}

template <typename G>
array::Array<G> Domain1D<G>::getGrid(const bool for_fft) const
{
    if (for_fft)
        return grid.get_slice(std::make_tuple(0, -2, 1)); // WEAK SPOT grid.size()
    else
        return grid;
}

template <typename G>
G Domain1D<G>::getStep() const
{
    // If necessary, add checks on domain regularity, but it is assumed
    // In spare time: check opportunities to replace occasional domain.grid.at(1) - domain.grid.at(0)  
    return grid.at(1) - grid.at(0);
}

template <typename G>
array::Array<G> Domain1D<G>::discontinuities() const
{
    std::vector<G> dicont_loc_vector;
    dicont_loc_vector.reserve(grid.size() - 2);
    luint gs = grid.size() - 1;
    for (luint elem_idx = 1; elem_idx < gs; elem_idx++)
    {
        dicont_loc_vector.push_back( grid.at(elem_idx));
    }

    array::Array<G> discont_loc(grid.size() - 2);
    discont_loc.from_vector(dicont_loc_vector);
    return discont_loc;
}

template <typename G>
std::tuple<array::Array<G>, array::Array<G>, array::Array<G>> 
    Domain1D<G>::valsFromFunc(const std::function<G(G)> func, bool include_discont,
                              G eps, bool for_fft) const
{
    if (include_discont && (std::abs(eps) > std::abs((this->grid.at(1) - this->grid.at(0))/G(2.))))
        throw std::runtime_error("EPS exceeds grid step, calculations terminated due to high expected error.");

    std::vector<luint> shape = {this->size() - 1 - (1 * int(for_fft)), this->interp_polynomial.order};
    array::Array<G> coeff_vals_legendre = array::zeros<G>(shape);
    array::Array<G> point_based_diffs;

    shape = {this->size() - (1 * int(for_fft)), 1};
    array::Array<G> grid_points_val = array::zeros<G>(shape);
    
    for (luint loc_idx = 0; loc_idx < this->size(); loc_idx++)
    {
        if (for_fft && (this->size() - 1 == loc_idx))
            break;

        grid_points_val.at(std::make_tuple(loc_idx, 0)) = func(this->grid.at(loc_idx));
    }

    // TODO: consider implementing vectorized calls via PyObject_Vectorcall(...)
    for (luint subdomain_idx = 0; subdomain_idx < this->size() - 1; subdomain_idx++)
    {
        if (for_fft && (this->size() - 2 == subdomain_idx))
            break;

        G v_plus((this->grid.at(subdomain_idx+1) + this->grid.at(subdomain_idx))/G(2.));
        G v_minus((this->grid.at(subdomain_idx+1) - this->grid.at(subdomain_idx))/G(2.));
        
        array::Array<G> roots = this->interp_polynomial.getRoots();
        for (luint root_idx = 0; root_idx < this->interp_polynomial.order; root_idx++)
        {
            coeff_vals_legendre.at(std::make_tuple(subdomain_idx, root_idx)) =
                func(v_minus * roots.at(root_idx) + v_plus);
        }
    }

    if (include_discont)
    {
        shape = {this->size() - 2  - (1 * int(for_fft)), 2};
        point_based_diffs = array::zeros<G>(shape);
        for (luint discont_loc_idx = 0; discont_loc_idx < this->size() - 2; discont_loc_idx++)
        {
            if (for_fft && (discont_loc_idx == this->size() - 3))
                break;

            point_based_diffs.at(std::make_tuple(discont_loc_idx, 0)) = func(this->grid.at(discont_loc_idx + 1) - eps);
            point_based_diffs.at(std::make_tuple(discont_loc_idx, 1)) = func(this->grid.at(discont_loc_idx + 1) + eps);
        }
    }
    else
    {
        point_based_diffs = array::Array<G>(0);
    }

    return std::make_tuple(coeff_vals_legendre, grid_points_val, point_based_diffs);
}


template <typename T, typename G>
T integrate(const std::function<T(G)>& func, const Domain1D<G>& domain)
{
    // Implement logic for integration on [0, 2*pi], not [0, 2*pi - delta]
    luint subdomain_idx;
    luint gs = domain.grid.size();
    array::Array<T> temp_val(gs-1);
    G step = domain.getStep();

    // #pragma omp parallel for shared(domain, func, step, temp_val, gs) private(subdomain_idx)
    for (subdomain_idx = 0; subdomain_idx < gs - 1; subdomain_idx++)
    {
        temp_val.at(subdomain_idx) = (func(domain.grid.at(subdomain_idx+1)) + func(domain.grid.at(subdomain_idx))) * T(step);
    }
    

    T integral_value = static_cast<T>(0.5) * temp_val.sum();
    
    return integral_value;
}

template <typename T, typename G>
T integrate_GQ(const std::function<T(G)>& func, const Domain1D<G>& domain)
{
    luint subdomain_idx;    
    luint gs = domain.grid.size();
    array::Array<T> temp_val(gs-1);
    
    for (subdomain_idx = 0; subdomain_idx < gs - 1; subdomain_idx++)
    {
        temp_val.at(subdomain_idx) = quad_integrate<T, G>(func, domain.interp_polynomial,
                                                          domain.grid.at(subdomain_idx),
                                                          domain.grid.at(subdomain_idx + 1));
    }

    T integral_value = temp_val.sum();
    
    return integral_value;
}

template <typename T, typename G>
T integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<T, G>>& func,
               const std::vector<std::pair<T, std::function<G(std::tuple<luint, luint>)>>>& grid_eval_part,
               const Domain1D<G>& domain)
{
    luint subdomain_idx;    
    luint gs = domain.grid.size();
    array::Array<T> temp_val(gs-1);
    
    for (subdomain_idx = 0; subdomain_idx < gs - 1; subdomain_idx++)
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

// arrayFromGridFunc

template array::Array<float> arrayFromGridFunc(std::function<float(std::tuple<luint, luint>)> grid_func,
                                               luint subdomain_idx, luint domain_size);

template array::Array<complexf> arrayFromGridFunc(std::function<complexf(std::tuple<luint, luint>)> grid_func,
                                                  luint subdomain_idx, luint domain_size);

template array::Array<double> arrayFromGridFunc(std::function<double(std::tuple<luint, luint>)> grid_func,
                                                luint subdomain_idx, luint domain_size);

template array::Array<complexd> arrayFromGridFunc(std::function<complexd(std::tuple<luint, luint>)> grid_func,
                                                  luint subdomain_idx, luint domain_size);

template array::Array<long double> arrayFromGridFunc(std::function<long double(std::tuple<luint, luint>)> grid_func,
                                                     luint subdomain_idx, luint domain_size);

template array::Array<complexdd> arrayFromGridFunc(std::function<complexdd(std::tuple<luint, luint>)> grid_func,
                                                   luint subdomain_idx, luint domain_size);

// quad_integrate with grid eval funcs

template float quad_integrate<float, float>(const std::vector<basisfunc::TermExpEvalPart<float, float>>& func,
                                            const std::vector<std::pair<float, 
                                                                        std::function<float(std::tuple<luint, luint>)>>>&
                                                grid_eval_part,
                                            const LegendrePoly<float>& poly,
                                            luint interval_idx, float left, float right);

template complexf quad_integrate<complexf, float>(const std::vector<basisfunc::TermExpEvalPart<complexf, float>>& func,
                                                  const std::vector<std::pair<complexf, 
                                                                              std::function<float(std::tuple<luint, luint>)>>>&
                                                      grid_eval_part,
                                                  const LegendrePoly<float>& poly,
                                                  luint interval_idx, float left, float right);

template complexf quad_integrate<complexf, complexf>(const std::vector<basisfunc::TermExpEvalPart<complexf, complexf>>& func,
                                                     const std::vector<std::pair<complexf, 
                                                                                 std::function<complexf(std::tuple<luint, luint>)>>>&
                                                         grid_eval_part,
                                                     const LegendrePoly<complexf>& poly,
                                                     luint interval_idx, complexf left, complexf right);

template double quad_integrate<double, double>(const std::vector<basisfunc::TermExpEvalPart<double, double>>& func,
                                               const std::vector<std::pair<double,
                                                                           std::function<double(std::tuple<luint, luint>)>>>&
                                                   grid_eval_part,
                                               const LegendrePoly<double>& poly,
                                               luint interval_idx, double left, double right);

template complexd quad_integrate<complexd, double>(const std::vector<basisfunc::TermExpEvalPart<complexd, double>>& func,
                                                   const std::vector<std::pair<complexd, 
                                                                               std::function<double(std::tuple<luint, luint>)>>>&
                                                       grid_eval_part,
                                                   const LegendrePoly<double>& poly,
                                                   luint interval_idx, double left, double right);

template complexd quad_integrate<complexd, complexd>(const std::vector<basisfunc::TermExpEvalPart<complexd, complexd>>& func,
                                                     const std::vector<std::pair<complexd, 
                                                                                 std::function<complexd(std::tuple<luint, luint>)>>>&
                                                         grid_eval_part,
                                                     const LegendrePoly<complexd>& poly,
                                                     luint interval_idx, complexd left, complexd right);

template long double 
    quad_integrate<long double, long double>(const std::vector<basisfunc::TermExpEvalPart<long double, long double>>& func,
                                             const std::vector<std::pair<long double,
                                                                         std::function<long double(std::tuple<luint, luint>)>>>&
                                                 grid_eval_part,
                                             const LegendrePoly<long double>& poly,
                                             luint interval_idx, long double left, long double right);

template complexdd 
    quad_integrate<complexdd, long double>(const std::vector<basisfunc::TermExpEvalPart<complexdd, long double>>& func,
                                           const std::vector<std::pair<complexdd, 
                                                                       std::function<long double(std::tuple<luint, luint>)>>>&
                                              grid_eval_part,
                                           const LegendrePoly<long double>& poly,
                                           luint interval_idx, long double left, long double right);

template complexdd 
    quad_integrate<complexdd, complexdd>(const std::vector<basisfunc::TermExpEvalPart<complexdd, complexdd>>& func,
                                         const std::vector<std::pair<complexdd, 
                                                                     std::function<complexdd(std::tuple<luint, luint>)>>>&
                                             grid_eval_part,
                                         const LegendrePoly<complexdd>& poly,
                                         luint interval_idx, complexdd left, complexdd right);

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

// Integrate with gaussian quadratures with functions, that are evaluated on a grid:

template float integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<float, float>>& func,
                            const std::vector<std::pair<float, std::function<float(std::tuple<luint, luint>)>>>& grid_eval_part,
                            const Domain1D<float>& domain);

template complexf 
    integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<complexf, float>>& func,
                 const std::vector<std::pair<complexf, std::function<float(std::tuple<luint, luint>)>>>& grid_eval_part,
                 const Domain1D<float>& domain);

template complexf
     integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<complexf, complexf>>& func,
                  const std::vector<std::pair<complexf, std::function<complexf(std::tuple<luint, luint>)>>>& grid_eval_part,
                  const Domain1D<complexf>& domain);

template double integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<double, double>>& func,
                             const std::vector<std::pair<double, std::function<double(std::tuple<luint, luint>)>>>& grid_eval_part,
                             const Domain1D<double>& domain);

template complexd
    integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<complexd, double>>& func,
                 const std::vector<std::pair<complexd, std::function<double(std::tuple<luint, luint>)>>>& grid_eval_part,
                 const Domain1D<double>& domain);

template complexd
     integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<complexd, complexd>>& func,
                  const std::vector<std::pair<complexd, std::function<complexd(std::tuple<luint, luint>)>>>& grid_eval_part,
                  const Domain1D<complexd>& domain);

template long double
    integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<long double, long double>>& func,
                 const std::vector<std::pair<long double, std::function<long double(std::tuple<luint, luint>)>>>& grid_eval_part,
                 const Domain1D<long double>& domain);

template complexdd 
    integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<complexdd, long double>>& func,
                 const std::vector<std::pair<complexdd, std::function<long double(std::tuple<luint, luint>)>>>& grid_eval_part,
                 const Domain1D<long double>& domain);

template complexdd
     integrate_GQ(const std::vector<basisfunc::TermExpEvalPart<complexdd, complexdd>>& func,
                  const std::vector<std::pair<complexdd, std::function<complexdd(std::tuple<luint, luint>)>>>& grid_eval_part,
                  const Domain1D<complexdd>& domain);

} // namespace gallite::basisfun