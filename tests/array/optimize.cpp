#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include "array/array.hpp"
#include "array/optimize.hpp"

#include "../tester.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

using namespace gallite::array;
using namespace gallite::optimize;


// template <typename T>
// T getEps()
// {
//     return static_cast<>
// }

template <typename T>
void runOptimizeTest()
{
    // Testing initital position generation 

    T eps = static_cast<T> (1E-6); 

    int legendre_poly_ord = 5;
    Array<T> legendre_positions(legendre_poly_ord);
    LegendrePolyInitPos<T> init_pos_generator;
    for (int init_idx = 0; init_idx < legendre_poly_ord; init_idx++)
        legendre_positions.at(init_idx) = init_pos_generator(init_idx, legendre_poly_ord);
    
    // polynomain parameters:
    T a = static_cast <T> (1.);
    T b = static_cast <T> (2.);
    T c = static_cast <T> (-5.);  
    std::function<T(T)> square_func = std::function<T(T)>([a, b, c](T arg)
                                                          {return a * std::pow(arg, 2) + b * arg + c;});

    std::function<T(T)> square_func_deriv = std::function<T(T)>([a, b, c](T arg)
                                                                {return T(2) * a * arg + b;});

    std::vector<T> init_pos_sq = {static_cast <T> (-5.) + (-b - std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                                  (static_cast <T> (2.)*a),
                                  static_cast <T> (5.) + (- b + std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                                  (static_cast <T> (2.)*a)};

    std::vector<T> roots;
    roots.reserve(2);

    for (int pos_idx = 0; pos_idx < init_pos_sq.size(); pos_idx++)
    {
        T pos_guess = init_pos_sq[pos_idx];        
        if constexpr (std::is_same<T, complexf>::value || std::is_same<T, complexd>::value ||
                      std::is_same<T, complexdd>::value)
        {
            roots.push_back(newton_opt(square_func, square_func_deriv, pos_guess, std::abs(eps), 100000));
        }
        else if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value ||
                           std::is_same<T, long double>::value)
        {
            roots.push_back(newton_opt(square_func, square_func_deriv, pos_guess, eps, 100000));
        }
    }

    if constexpr (std::is_same<T, complexf>::value || std::is_same<T, complexd>::value || std::is_same<T, complexdd>::value)
    {
        TEST_ASSERT((std::abs(roots[0] - (- b - std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < std::abs(eps) &&
                    std::abs(roots[1] - (- b + std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < std::abs(eps))   ||
                    (std::abs(roots[1] - (- b - std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < std::abs(eps) && 
                    std::abs(roots[0] - (- b + std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < std::abs(eps)));
    }
    else if constexpr (std::is_same<T, float>::value || std::is_same<T, double>::value || std::is_same<T, long double>::value)
    {
        TEST_ASSERT((std::abs(roots[0] - (- b - std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < eps &&
                    std::abs(roots[1] - (- b + std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < eps)   ||
                    (std::abs(roots[1] - (- b - std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < eps && 
                    std::abs(roots[0] - (- b + std::sqrt(std::pow(b, 2) - static_cast <T> (4.)*a*c))/
                    (static_cast <T> (2.)*a)) < eps));
    }
}

int main()
{
    runOptimizeTest<float>();
    runOptimizeTest<double>();
    runOptimizeTest<long double>();

    runOptimizeTest<complexf>();
    runOptimizeTest<complexd>();
    runOptimizeTest<complexdd>();                
    return 0;
}