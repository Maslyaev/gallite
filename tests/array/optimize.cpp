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
                                  (static_cast <T> (2.)*a)}; // TODO: refine conversions

    std::vector<T> roots;
    roots.reserve(2);

    for (int pos_idx = 0; pos_idx < init_pos_sq.size(); pos_idx++)
    {
        T pos_guess = init_pos_sq[pos_idx];        
        if constexpr (std::is_same<T, complexf>::value || std::is_same<T, complexd>::value ||
                      std::is_same<T, complexdd>::value)
        {
            // Separate eval for complex value is made redundant 
            roots.push_back(newton_opt(square_func, square_func_deriv, pos_guess, eps, 100000));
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

template <typename T, typename G>
void runVectOptTest()
{
    G eps = static_cast<G> (1E-6);

    std::function<T(Array<T>)> f1([](Array<T> params){return params.at(0) + params.at(1) - static_cast<T>(1.);});
    std::function<T(Array<T>)> f2([](Array<T> params){return params.at(1) - std::pow(params.at(0), 2) + static_cast<T>(5.);});

    std::function<T(Array<T>)> f1_1([](Array<T> params){return static_cast<T>(1.);});
    std::function<T(Array<T>)> f1_2([](Array<T> params){return static_cast<T>(1.);});
    std::vector<std::function<T(Array<T>)>> grad1{f1_1, f1_2};

    std::function<T(Array<T>)> f2_1([](Array<T> params){return static_cast<T>(-2.) * params.at(0);});
    std::function<T(Array<T>)> f2_2([](Array<T> params){return static_cast<T>(1.);});
    std::vector<std::function<T(Array<T>)>> grad2{f2_1, f2_2};

    std::vector<std::function<T(Array<T>)>> funcs{f1, f2};

    std::vector<std::vector<std::function<T(Array<T>)>>> jacobian{grad1, grad2};
    Array<T> pos = zeros<T>(2);

    std::vector<T> ref_vec1{static_cast<T>(2.), static_cast<T>(-1.)};
    Array<T> ref_sol1(2); ref_sol1.from_vector(ref_vec1);

    std::vector<T> ref_vec2{static_cast<T>(-3.), static_cast<T>(4.)};
    Array<T> ref_sol2(2); ref_sol2.from_vector(ref_vec2);

    // pos = newton_opt<T>(funcs, jacobian, pos, eps, 10000);
    // std::cout << "Nonlinear eq solution:" << pos.at(0) << " | " << pos.at(1) << '\n';  
    // TEST_ASSERT(is_close(pos, ref_sol1) || is_close(pos, ref_sol2));
}

int main()
{
    runOptimizeTest<float>();
    runOptimizeTest<double>();
    runOptimizeTest<long double>();

    runOptimizeTest<complexf>();
    runOptimizeTest<complexd>();
    runOptimizeTest<complexdd>();

    runVectOptTest<float, float>();
    runVectOptTest<complexf, float>();

    runVectOptTest<double, double>();
    runVectOptTest<complexd, double>();

    runVectOptTest<long double, long double>();
    runVectOptTest<complexdd, long double>();

    return 0;
}