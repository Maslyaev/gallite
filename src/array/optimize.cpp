#include <vector>
#include <map>
#include <iostream>

#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"
#include "array/linalg.hpp"

#include "array/optimize.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif


namespace gallite::optimize{

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

// Add here virtual class and some case-specific children
template <typename T>
T InitPosGenerator<T>::operator()(int root_ord, int order)
{
    return static_cast <T> (0.);
}


template <typename T>
T LegendrePolyInitPos<T>::operator()(int root_ord, int order)
{
    return static_cast <T> (std::cos(getPI<T>() * static_cast<T> ((4.*root_ord - 1.) / (4.*order + 2.))));
}


template <typename T, typename G>
T newton_opt(std::function<T(T)> func,
             std::function<T(T)> deriv,
             T position, 
             G eps, int epochs_max)             
{
    T next_pos;

    for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        if (std::abs(position) < std::abs(eps))
        {
            break;
        }

        position = position - func(position)/deriv(position);
        //  = next_pos;
    }
    return position;
}


template <typename T>
array::Array<T> recalcValues(array::Array<T> prev_vals, array::Array<T> params,
                             std::vector<std::function<T(array::Array<T>)>> discrep_func)
{
    if (prev_vals.ndim != 1 || params.ndim != 1)
        throw std::runtime_error("Discrepancies and params must be passed as a 1D array::Array.");

    if (prev_vals.size() != discrep_func.size())
        throw std::out_of_range("Length of passed discrepancies vals and their evaluation functions \
                                 do not match.");

    int p_size = prev_vals.size();
    int comp_idx;
    #pragma omp parallel for shared(prev_vals, discrep_func, params, p_size) private(comp_idx)    
    for (comp_idx = 0; comp_idx < p_size; comp_idx++)
    {  
        prev_vals.at(comp_idx) = discrep_func.at(comp_idx)(params);
    }
    return prev_vals;
}


template <typename T>
array::Array<T> recalcJacobian(array::Array<T> prev_vals, array::Array<T> params,
                               std::vector<std::vector<std::function<T(array::Array<T>)>>> jacob_func)
{
    if (prev_vals.ndim != 2 || params.ndim != 1)
        throw std::runtime_error("Jacobian of discrepances has to be passed as 2d array::Array object \
                                  and params must be passed as a 1D array::Array.");

    if (prev_vals.size() != std::accumulate(jacob_func.begin(), jacob_func.end(),
                                            0, [](int prev, std::vector<std::function<T(array::Array<T>)>> next)
                                               {return prev + next.size();}))
        throw std::out_of_range("Size of previously calculated jacobian and the passed eval functions mismathc.");

    // std::cout << "In recalcJacobian.\n";

    int discr_idx;
    int j_size = jacob_func.size();
    for (int var_idx = 0; var_idx < j_size; var_idx++)
    {
        #pragma omp parallel for shared(prev_vals, var_idx, jacob_func, params, j_size) private(discr_idx)
        for (discr_idx = 0; discr_idx < j_size; discr_idx++)
        {
            prev_vals.at({discr_idx, var_idx}) = jacob_func.at(discr_idx).at(var_idx)(params);
        }
    } 
    return prev_vals;
}

template <typename T, typename G>
array::Array<T> newton_opt(std::vector<std::function<T(array::Array<T>)>> func,
                           std::vector<std::vector<std::function<T(array::Array<T>)>>> deriv, // Deriv shall be introduced as the vector
                           array::Array<T> position,
                           G eps, int epochs_max)
{
    if (deriv.size() != deriv.at(0).size())
        throw std::runtime_error("Jacobian for implemented method has to be a square matrix.");

    array::Array<T> discrepancies(func.size());
    array::Array<T> jacobian({deriv.size(), deriv.size()});

    std::cout << " Running solution.\n"; 

    discrepancies = recalcValues(discrepancies, position, func);

    for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        std::cout << " Epoch " << epoch_idx << '\n';
        jacobian = recalcJacobian(jacobian, position, deriv);

        array::Array<T> param_increment = linalg::solve(jacobian, -discrepancies);
        position += param_increment;

        discrepancies = recalcValues(discrepancies, position, func);
        if (std::all_of(discrepancies.begin(), discrepancies.end(), 
                        [eps](T p){return std::abs(p) < std::abs(eps);}))
        {
            break;
        }
    }
    return position;
}

// Explicit instantiation for classes

// Initial guess (position) generator for Newton-Rapson method

template struct InitPosGenerator<float>;

template struct InitPosGenerator<double>;

template struct InitPosGenerator<long double>;

template struct InitPosGenerator<complexf>;

template struct InitPosGenerator<complexd>;

template struct InitPosGenerator<complexdd>;

// Legendre polynomial initial guess generator

template struct LegendrePolyInitPos<float>;

template struct LegendrePolyInitPos<double>;

template struct LegendrePolyInitPos<long double>;

template struct LegendrePolyInitPos<complexf>;

template struct LegendrePolyInitPos<complexd>;

template struct LegendrePolyInitPos<complexdd>;

// templated functions

// getPI

template float getPI();

template double getPI();

template long double getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

// Newton-Rapson method for solving non-linear equations: implementation for R^{1} -> R^{1}

template float newton_opt<float, float>(std::function<float(float)> func,
                                        std::function<float(float)> deriv,
                                        float position, float eps, int epochs_max);


template float newton_opt<float, double>(std::function<float(float)> func,
                                        std::function<float(float)> deriv,
                                        float position, double eps, int epochs_max);

template double newton_opt<double, double>(std::function<double(double)> func,
                                     std::function<double(double)> deriv,
                                     double position, double eps, int epochs_max);

template long double newton_opt<long double, long double>(std::function<long double(long double)> func,
                                                          std::function<long double(long double)> deriv,
                                                          long double position, long double eps, int epochs_max);

template long double newton_opt<long double, double>(std::function<long double(long double)> func,
                                                          std::function<long double(long double)> deriv,
                                                          long double position, double eps, int epochs_max);

template complexf 
    newton_opt<complexf, float>(std::function<complexf(complexf)> func,
                                std::function<complexf(complexf)> deriv,
                                complexf position, float eps, int epochs_max);

template complexf 
    newton_opt<complexf, double>(std::function<complexf(complexf)> func,
                                std::function<complexf(complexf)> deriv,
                                complexf position, double eps, int epochs_max);

template complexd 
    newton_opt<complexd, double>(std::function<complexd(complexd)> func,
                                 std::function<complexd(complexd)> deriv,
                                 complexd position, double eps, int epochs_max);

template complexdd 
    newton_opt<complexdd, long double>(std::function<complexdd(complexdd)> func,
                                       std::function<complexdd(complexdd)> deriv,
                                       complexdd position, long double eps, int epochs_max);                                             

template complexdd 
    newton_opt<complexdd, double>(std::function<complexdd(complexdd)> func,
                                       std::function<complexdd(complexdd)> deriv,
                                       complexdd position, double eps, int epochs_max);                 

// recalcValues templates

template array::Array<float>
    recalcValues<float>(array::Array<float> prev_vals, array::Array<float> params,
                        std::vector<std::function<float(array::Array<float>)>> discrep_func);

template array::Array<double>
    recalcValues<double>(array::Array<double> prev_vals, array::Array<double> params,
                         std::vector<std::function<double(array::Array<double>)>> discrep_func);

template array::Array<long double>
    recalcValues<long double>(array::Array<long double> prev_vals, array::Array<long double> params,
                              std::vector<std::function<long double(array::Array<long double>)>> discrep_func);

template array::Array<complexf>
    recalcValues<complexf>(array::Array<complexf> prev_vals, array::Array<complexf> params,
                           std::vector<std::function<complexf(array::Array<complexf>)>> discrep_func);

template array::Array<complexd>
    recalcValues<complexd>(array::Array<complexd> prev_vals, array::Array<complexd> params,
                           std::vector<std::function<complexd(array::Array<complexd>)>> discrep_func);

template array::Array<complexdd>
    recalcValues<complexdd>(array::Array<complexdd> prev_vals, 
                            array::Array<complexdd> params,
                            std::vector<std::function<complexdd(array::Array<complexdd>)>> discrep_func);

// recalcJacobian templates

template array::Array<float>
    recalcJacobian<float>(array::Array<float> prev_vals, array::Array<float> params,
                          std::vector<std::vector<std::function<float(array::Array<float>)>>> jacob_func);

template array::Array<double>
    recalcJacobian<double>(array::Array<double> prev_vals, array::Array<double> params,
                           std::vector<std::vector<std::function<double(array::Array<double>)>>> jacob_func);

template array::Array<long double>
    recalcJacobian<long double>(array::Array<long double> prev_vals, array::Array<long double> params,
                                std::vector<std::vector<std::function<long double(array::Array<long double>)>>> jacob_func);

template array::Array<complexf>
    recalcJacobian<complexf>(array::Array<complexf> prev_vals, array::Array<complexf> params,
                             std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>> jacob_func);

template array::Array<complexd>
    recalcJacobian<complexd>(array::Array<complexd> prev_vals, array::Array<complexd> params,
                             std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>> jacob_func);

template array::Array<complexdd>
    recalcJacobian<complexdd>(array::Array<complexdd> prev_vals,  array::Array<complexdd> params,
                              std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>> jacob_func);

// Newton-Rapson method for solving non-linear equations: implementation for R^{n} -> R^{n}

template array::Array<float> 
    newton_opt<float, float>(std::vector<std::function<float(array::Array<float>)>> func,
                             std::vector<std::vector<std::function<float(array::Array<float>)>>> deriv,
                             array::Array<float> position,
                             float eps, int epochs_max);

template array::Array<float> 
    newton_opt<float, double>(std::vector<std::function<float(array::Array<float>)>> func,
                             std::vector<std::vector<std::function<float(array::Array<float>)>>> deriv,
                             array::Array<float> position,
                             double eps, int epochs_max);

template array::Array<double> 
    newton_opt<double, double>(std::vector<std::function<double(array::Array<double>)>> func,
                               std::vector<std::vector<std::function<double(array::Array<double>)>>> deriv,
                               array::Array<double> position,
                               double eps, int epochs_max);

template array::Array<long double> 
    newton_opt<long double, long double>(std::vector<std::function<long double(array::Array<long double>)>> func,
                                         std::vector<std::vector<std::function<long double(array::Array<long double>)>>> deriv,
                                         array::Array<long double> position,
                                         long double eps, int epochs_max);

template array::Array<long double> 
    newton_opt<long double, double>(std::vector<std::function<long double(array::Array<long double>)>> func,
                                    std::vector<std::vector<std::function<long double(array::Array<long double>)>>> deriv,
                                    array::Array<long double> position,
                                    double eps, int epochs_max);

template array::Array<complexf> 
    newton_opt<complexf, float>(std::vector<std::function<complexf(array::Array<complexf>)>> func,
                                std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>> deriv,
                                array::Array<complexf> position,
                                float eps, int epochs_max);

template array::Array<complexf> 
    newton_opt<complexf, double>(std::vector<std::function<complexf(array::Array<complexf>)>> func,
                                std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>> deriv,
                                array::Array<complexf> position,
                                double eps, int epochs_max);

template array::Array<complexd> 
    newton_opt<complexd, double>(std::vector<std::function<complexd(array::Array<complexd>)>> func,
                                 std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>> deriv,
                                 array::Array<complexd> position,
                                 double eps, int epochs_max);

template array::Array<complexdd> 
    newton_opt<complexdd, long double>(std::vector<std::function<complexdd(array::Array<complexdd>)>> func,
                                       std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>> deriv,
                                       array::Array<complexdd> position,
                                       long double eps, int epochs_max);

template array::Array<complexdd> 
    newton_opt<complexdd, double>(std::vector<std::function<complexdd(array::Array<complexdd>)>> func,
                                  std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>> deriv,
                                  array::Array<complexdd> position,
                                  double eps, int epochs_max);

} // namespace gallite::optimize