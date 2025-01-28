#include <vector>
#include <map>


#include <functional>
#include <array/array.hpp>
#include <math.h>

namespace gallite::optimize{

constexpr double PI = 3.14159265358979323846;

// Add here virtual class and some case-specific children
template <typename T>
struct InitPosGenerator{
    int dim = 0;

    T call(int root_ord, int order)
    {
        return static_cast <T> (0.0);
    };
};


struct LegendrePolyInitPos : InitPosGenerator<double>{
    // using output_type = double;
    int dim = 1;

    double call(int root_ord, int order){
        return static_cast <double> (std::cos(PI * (4*root_ord - 1) / (4*order + 2)));
    }
};


double newton_opt(std::function<double(double)> func,
                  std::function<double(double)> deriv,
                  InitPosGenerator<double> initial_pos,
                  int order, int root_ord, 
                  double eps = 1E-5, int argdim = 1){
    double pos = initial_pos.call(root_ord, order);
    double prev_pos = pos + 10000 * eps;

    while(std::abs(prev_pos - pos) > eps){
        prev_pos = pos;
        pos = pos - func(pos)/deriv(pos);
    }

    return pos;
}


template <typename T>
double newton_opt(std::function<array::Array<T>(array::Array<T>)> func, 
                  std::function<array::Array<T>(array::Array<T>)> deriv, // Deriv shall be introduced as the vectorial
                  InitPosGenerator<T> initial_pos, int order, int root_ord,
                  T eps = 1E-5, int arg_dim = 1){ // 10^(-5)
    // rework as intended
    // double pos = std::cos(PI * (4*root_ord - 1) / (4*order + 2));
    array::Array<T> pos{arg_dim};
    

    array::Array<T> prev_pos = (1 + eps) * pos;
    while(std::abs(prev_pos - pos) > eps){
        prev_pos = pos;
        array::Array<T> J = deriv(prev_pos);
        array::Array<T> F = func(prev_pos);

        pos = prev_pos + linalg::solve(J, F); // possibly, solve inplace to reduce mem consumption
    }
    return pos;
}

} // namespace gallite::optimize