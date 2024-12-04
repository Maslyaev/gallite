#include <cstdlib>

#include <cmath>
#include <stdexcept>
#include <functional>
#include <complex>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>

namespace gallite::basisfun{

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


double newton_opt(std::function<double(double)> func, 
                  std::function<double(double)> deriv,
                  int order, int root_ord, double eps = 1E-5){ // 10^(-5)
    double pos = std::cos(PI * (4*root_ord - 1) / (4*order + 2));
    double prev_pos = pos + 10000 * eps;
    while(std::abs(prev_pos - pos) > eps){
        prev_pos = pos;
        pos = pos - func(pos)/deriv(pos);
    }
    return pos;
}

template <typename T>
array::Array<T> newton_opt(std::function<array::Array<T>(array::Array<T>)> func, 
                           std::function<array::Array<T>(array::Array<T>)> deriv, // Deriv shall be introduced as the vectorial
                           int order, int root_ord, T eps = 1E-5){ // 10^(-5)
    // double pos = std::cos(PI * (4*root_ord - 1) / (4*order + 2));
    array::Array<T> pos;
    array::Array<T> prev_pos = pos + static_cast<T>(10000 * eps);
    while(std::abs(prev_pos - pos) > eps){
        prev_pos = pos;
        pos = pos - func(pos)/deriv(pos);
    }
    return pos;
}
 
double newton_opt(std::function<array::Array<double>(array::Array<double>)> func, 
                  std::function<array::Array<double>(array::Array<double>)> deriv, // Deriv shall be introduced as the vectorial
                  int order, int root_ord, double eps = 1E-5){ // 10^(-5)
    // double pos = std::cos(PI * (4*root_ord - 1) / (4*order + 2));
    array::Array<double> pos;
    array::Array<double> prev_pos = pos + pos;//10000*eps;
    while(std::abs(prev_pos - pos) > eps){
        prev_pos = pos;
        pos = pos - func(pos)/deriv(pos);
    }
    return pos;
}


int combnum(int n, int k){
    double combs = 1.0 * factorial_straight(n) /
                   (factorial_straight(k) * factorial_straight(n-k));
    return  static_cast <int> (std::round(combs));
}


template <typename T>
class LegendrePoly {
    int order;
    std::vector<T> alpha; // Coefficients of the polynomials (undivided by 2^{-n})
    std::vector<T> beta; // Coefficients of the polynomials of reduced order to calc derivs (undivided by 2^{-n})

    std::function<T(T)> callable; // Callable polynomial
    std::function<T(T)> deriv_callable; // Callable derivative of the polynomial

    public:
    std::vector<T> roots;
    //add combnum table?: a bit more memory consumption for acceleration

    LegendrePoly(int order)
    : order{order}
    {     
        int poly_terms_num = (int) std::floor(1.0 * order / 2.0); 
        alpha.reserve(poly_terms_num);

        int deriv_terms_num = (int) std::floor(1.0 * (order - 1) / 2.0); 
        beta.reserve(deriv_terms_num);

        double c = alpha[0];
        for(int cur_ord = 0; cur_ord < poly_terms_num; cur_ord++){
            alpha.push_back((std::pow(-1, cur_ord) * combnum(order, cur_ord) * combnum(2*order - 2*cur_ord, order)));
            if (cur_ord < deriv_terms_num) beta.push_back((std::pow(-1, cur_ord) * combnum(order-1, cur_ord) *
                                                           combnum(2*(order-1) - 2*cur_ord, order-1)));
        }

        // std::function<double(double)> 
        callable = [this](double x){double sum{0};
                                    for (int cur_ord = 0; cur_ord < this->alpha.size(); cur_ord++)
                                    {
                                        sum += std::pow(-1, cur_ord) * this->alpha[cur_ord] *
                                            std::pow(x, (this->order - 2*cur_ord));
                                    }
                                    return 1./std::pow(2., this->order) * sum;
                                    };

        // std::function<double(double)> 
        deriv_callable = [this](double x){double full_ord_poly = - x * this->callable(x);
                                          double red_ord_poly = 0;
                                          for (int cur_ord = 0; cur_ord < this->beta.size(); cur_ord++)
                                          {
                                              red_ord_poly += std::pow(-1, cur_ord) * this->beta[cur_ord] *
                                                              std::pow(x, (this->order - 2*cur_ord));
                                          }
                                          red_ord_poly = 1./std::pow(2., this->order) * red_ord_poly;
                                          return this->order / (1 - std::pow(x, 2)) * (red_ord_poly - full_ord_poly);
                                          };

        roots = get_roots();
    }

    array::Array<double> call(array::Array<double> inp){
        // Introduce call in Arrs of according types, applied to each element of the array 
        return inp.apply(callable);
    }

    std::vector<double> get_roots(){
        std::vector<double> _roots;
        _roots.reserve(order);

        for (int root_idx = 1; root_idx <= order; root_idx++){
            _roots.push_back(newton_opt(callable, deriv_callable, order, root_idx));
        }
        return _roots;
    }
};

// array::Array<double> quad_points(std::vector<double> interval ){
//     // implement Legendre polynomials ?
//     return ;
// }

// array::Array<double> quad_points(array::Array<double> interval ){
//     // implement Legendre polynomials ?
//     return ;
// }

// double quad_int(){
//     result = 0;
// }

template <typename T>
double integrate(std::function<T(T)> func, array::Array<T> interval){
    array::Array<T> quadrature_coeffs{}; // insert procedure of calculating quad coeffs by the interval
    
    return interval.apply(func) * quadrature_coeffs;
}

// template <typename T>
// double dotprod(BasisFunction a, BasisFunction b){
//     std::function<double(double)> comb_callable = 
// }

} // namespace gallite::basisfun