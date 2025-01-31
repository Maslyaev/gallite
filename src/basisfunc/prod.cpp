#include <cstdlib>

#include <cmath>
#include <stdexcept>
#include <functional>
#include <complex>
#include <numeric>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>
#include <array/linalg.hpp>

namespace gallite::prod{

// implement aliases
constexpr double PI = 3.14159265358979323846;
constexpr double E = 2.71828182845904523536;


int factorial_stirling(int n){
    // just for fun, too costly for low-n factorials 
    double res = std::sqrt(2.0*n*PI) * std::pow(1.0*n / E, n) * (1 + 1.0/(12.0*n) + 1.0/(288*std::pow(n, 2)));
    //Check nessesity of mult.
    return static_cast <int> (std::round(res));
}


int factorial_straight(int n){
    // to-go method for low n (and factorials with high n are nonsensical anyways)
    int res = 1;
    for (int i = n; i > 0; i--){
        res = res*i;
    }
    return res;
}

int combnum(int n, int k){
    double combs = 1.0 * factorial_straight(n) /
                   (factorial_straight(k) * factorial_straight(n-k));
    return  static_cast <int> (std::round(combs));
}


template <typename T>
class LegendrePoly {
    bool default_domain = true;
    int order;
    array::Array<T> alpha; // Coefficients of the polynomials (undivided by 2^{-n})
    array::Array<T> beta; // Coefficients of the polynomials of reduced order to calc derivs (undivided by 2^{-n})

    std::function<T(T)> callable; // Callable polynomial
    std::function<T(T)> deriv_callable; // Callable derivative of the polynomial

    public:
    array::Array<T> roots; // std::vector<T>
    // array::Array<T> quadrature_coeff; // std::vector<T>

    //add combnum table?: a bit more memory consumption for acceleration

    LegendrePoly(){}

    LegendrePoly(int order)
    : order(order)
    {
        // default_domain = true;
        int poly_terms_num = (int) std::floor(1.0 * order / 2.0); 
        array::Array alpha{poly_terms_num};

        int deriv_terms_num = (int) std::floor(1.0 * (order - 1) / 2.0);
        array::Array alpha{deriv_terms_num};        

        double c = alpha[0];
        for(int cur_ord = 0; cur_ord < poly_terms_num; cur_ord++){
            alpha.push_back((std::pow(-1, cur_ord) * combnum(order, cur_ord) * combnum(2*order - 2*cur_ord, order)));
            if (cur_ord < deriv_terms_num) beta.push_back((std::pow(-1, cur_ord) * combnum(order-1, cur_ord) *
                                                           combnum(2*(order-1) - 2*cur_ord, order-1)));
        }

        // std::function<double(double)> 
        callable = [this](T x){T sum{0};
                               for (int cur_ord = 0; cur_ord < this->alpha.size(); cur_ord++)
                               {
                                   sum += std::pow(-1, cur_ord) * this->alpha[cur_ord] *
                                       std::pow(x, (this->order - 2*cur_ord));
                               }
                               return 1./std::pow(2., this->order) * sum;
                               };

        // std::function<double(double)> 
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

        roots = getRoots();
    }

    array::Array<T> operator()(array::Array<T> inp){
        // Introduce call in Arrs of according types, applied to each element of the array 
        return inp.apply(callable);
    }

    array::Array<T> getRoots(){ // std::vector<T>
        array::Array<T> _roots;
        std::vector<T> res;
        _roots.reserve(order);

        for (int root_idx = 1; root_idx <= order; root_idx++)
            _roots.push_back(newton_opt(callable, deriv_callable, order, root_idx));
        
        return _roots;
    }
    

    array::Array<T> getQuadratureCoeff()
    {
        return 2./((1 - this->roots.power(2)) * this->roots.apply(deriv_callable).power(2));
    }
    //     if (default_domain)//(roots.back() > static_cast <T> (1.) || roots.front() > static_cast <T> (1.))
    //     {
    //         return 2./((1 - this->roots.power(2)) * this->roots.apply(deriv_callable).power(2));
    //     }
    //     else
    //     {
    //         array::Array local_roots = this->getRoots();
    //         return 2./((1 - local_roots.power(2)) * local_roots.apply(deriv_callable).power(2));
    //     }
    // }

    T integrate(std::function<T(T)>& func, T left = static_cast <T> (-1.), T right = static_cast <T> (1.))
    { // , LegendrePoly<T> polynomial
        array::Array<T> integr_points = (right - left)/2. * this->roots + (right + left)/2.;
        return (right - left)/2. * (integr_points.apply(func) * polynomial.quadratureCoeff).sum();
    }

    // array::Array<T> shiftRoots(T left, T right){
    //     default_domain = false;
    //     return (right - left) / (this->roots.back() - this->back.front()) * (- this->roots.front() + left + this->roots);
    // }
};


// template <typename T>
// T glquad(std::function<T(T)> func, array::Array<T> interval, LegendrePoly<T> polynomial){
//     // insert procedure of calculating quad coeffs by the interval
//     return (polynomial.roots.apply(func) * polynomial.quadrature_coeff).sum();
// }


// template <typename T>
// T glDotProd(std::function<T(T)> a, std::function<T(T)> b, LegendrePoly<T> polynomial){
//     std::function<T(T)> comp = [a, b](T arg){a(arg) * b(arg);};
//     return integrate(comp, polynomial); //(polynomial.roots.apply(comp) * polynomial.quadrature_coeff).sum();
// }

// // #define complexdouble std::complex<double> 

// complexdouble partwiseIntegration(std::function<complexdouble(complexdouble)> coeff, complexdouble exponential, int power,
//                                 LegendrePoly<complexdouble> polynomial)
// {
//     std::function<complexdouble(complexdouble)> evalfun = [coeff, exponential, power](complexdouble arg)
//                                                     {return coeff(arg)* std::exp(exponential*arg) * std::pow(arg, power);};
//     return integrate(evalfun, polynomial);
// }

// complexdouble partwiseIntegration(std::vector<std::function<complexdouble(complexdouble)>> coeff, complexdouble exponential, int power,
//                                 LegendrePoly<complexdouble> polynomial)
// {
//     std::function<complexdouble(complexdouble)> 
//     evalfun = [coeff, exponential, power](complexdouble arg)
//               {   
//                 //   complexdouble coeff_val(1.);
//                 //   for 
//                   complexdouble  
//                   std::reduce(coeff.begin(), coeff.end(), complexdouble(1.0),
//                               [arg](complexdouble v1, std::function<complexdouble(complexdouble)> v2)
//                               {return v1 * v2(arg);})
//                   return coeff_val(arg)*std::exp(exponential*arg)*std::pow(arg, power);
//                };
//     return integrate(evalfun, polynomial);
// }

// template <typename T>
// T gldotprod(basisfunc::Harmonic<T> a, basisfunc::Harmonic<T> b, LegendrePoly<T> polynomial){
//     return (polynomial.roots.apply(a) * polynomial.roots.apply(b) * polynomial.quadrature_coeff).sum();
// }

// template <typename T>
// double dotprod(BasisFunction a, BasisFunction b){
//     std::function<double(double)> comb_callable = 
// }

struct Domain1D{
    // std::complex<double> left, right;
    // std::vector<int> size;
    // std::vector<array::Array<std::complex<double>>> grids;
    array::Array<std::complex<double>> grid;
    LegendrePoly<std::complex<double>> interp_polynomial;

    Domain1D(){}

    Domain1D(std::complex<double> left, std::complex<double> right, 
             array::Array<std::complex<double>>& discontinuities,
             int legendre_poly_order = 5)
    {
        array::Array<std::complex<double>> grid(discontinuities.size() + 2);
        grid.at(0) = left; 
        grid.at(grid.size() - 1) = right;
        for (int discont_idx = 0; discont_idx < discontinuities.size(); discont_idx++)
            grid.at(discont_idx + 1) = discontinuities.at(discont_idx);

        interp_polynomial = LegendrePoly<std::complex<double>>(legendre_poly_order);
    }
    
    std::complex<double> integrate(std::function<std::complex<double>(std::complex<double>)>& func)
    {
        std::complex<double> integral_value(0.);
        for (int subdomain_idx = 0; subdomain_idx < grid.size() - 1; subdomain_idx++)
            integral_value += interp_polynomial.integrate(func, grid.at(subdomain_idx), grid.at(subdomain_idx + 1));
        return integral_value;
    }

    std::complex<double> left()
    {
        return grid.at(0);
    }

    std::complex<double> right()
    {
        return grid.at(grid.size()-1);
    }

    array::Array<std::complex<double>*> discontinuities()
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

};

} // namespace gallite::basisfun