#include <vector>
#include <map>

#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"
#include "array/linalg.hpp"

#include "array/optimize.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexl
#define complexl std::complex<long>
#endif

#ifndef complexll
#define complexll std::complex<long long>
#endif


namespace gallite::optimize{

constexpr long long PI = 3.14159265358979323846;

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
    return static_cast <T> (std::cos(getPI<T>() * (4*root_ord - 1) / (4*order + 2)));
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
        next_pos = position - func(position)/deriv(position);

        if (std::abs(position - next_pos) < std::abs(eps))
        {
            position = next_pos;
            break;
        }
        position = next_pos;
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

    for (int comp_idx = 0; comp_idx < prev_vals.size(); comp_idx++)
    {
        prev_vals.at(comp_idx) = discrep_func[comp_idx](params);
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

    for (int var_idx = 0; var_idx < jacob_func.size(); var_idx++)
    {
        for (int discr_idx = 0; discr_idx < jacob_func.size(); discr_idx++)
        {
            prev_vals.at({discr_idx, var_idx}) = jacob_func.at(discr_idx).at(var_idx)(params);
        }
    } 
    return prev_vals;
}

template <typename T, typename G>
array::Array<T> newton_opt(std::vector<std::function<T(array::Array<T>)>> func,
                           std::vector<std::vector<std::function<T(array::Array<T>)>>> deriv, // Deriv shall be introduced as the vectorial
                           array::Array<T> position, // InitPosGenerator<T> initial_pos int order, int root_ord,
                           G eps, int epochs_max)  // 10^(-5) , int arg_dim = 1
{
    if (deriv.size() != deriv.at(0).size())
        throw std::runtime_error("Jacobian for implemented method has to be a square matrix.");

    array::Array<T> discrepancies(func.size());
    array::Array<T> jacobian({deriv.size(), deriv.size()});

    for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        discrepancies = recalcValues(discrepancies, position, func);
        jacobian = updateJacobian(jacobian, position, deriv);

        array::Array<T> param_increment = linalg::solve(jacobian, discrepancies);
        position += param_increment;

        if (std::all_of(param_increment.begin(), param_increment.end(), 
            [eps](T p){return std::abs(p) < std::abs(eps);}))
        {
            break;
        }
    }
    return position;
}

// Explicit declaration for classes

// Initial guess (position) generator for Newton-Rapson method

template struct InitPosGenerator<double>;

template struct InitPosGenerator<long>;

template struct InitPosGenerator<long long>;

template struct InitPosGenerator<complexd>;

template struct InitPosGenerator<complexl>;

template struct InitPosGenerator<complexll>;

// Legendre polynomial initial guess generator

template struct LegendrePolyInitPos<double>;

template struct LegendrePolyInitPos<long>;

template struct LegendrePolyInitPos<long long>;

template struct LegendrePolyInitPos<complexd>;

template struct LegendrePolyInitPos<complexl>;

template struct LegendrePolyInitPos<complexll>;

// templated functions

// getPI

template double getPI();

template long getPI();

template long long getPI();

template complexd getPI();

template complexl getPI();

template complexll getPI();

// Newton-Rapson method for solving non-linear equations: implementation for R^{1} -> R^{1}

template double newton_opt<double, double>(std::function<double(double)> func,
                                           std::function<double(double)> deriv,
                                           double position, double eps, int epochs_max);

template long newton_opt<long, long>(std::function<long(long)> func,
                                     std::function<long(long)> deriv,
                                     long position, long eps, int epochs_max);

template long long newton_opt<long long, long long>(std::function<long long(long long)> func,
                                                    std::function<long long(long long)> deriv,
                                                    long long position, long long eps, int epochs_max);

template complexd 
    newton_opt<complexd, double>(std::function<complexd(complexd)> func,
                                 std::function<complexd(complexd)> deriv,
                                 complexd position, double eps, int epochs_max);

template complexl 
    newton_opt<complexl, long>(std::function<complexl(complexl)> func,
                               std::function<complexl(complexl)> deriv,
                               complexl position, long eps, int epochs_max);

template complexll 
    newton_opt<complexll, long long>(std::function<complexll(complexll)> func,
                                     std::function<complexll(complexll)> deriv,
                                     complexll position, long long eps, int epochs_max);                                             

// recalcValues templates

template array::Array<double>
    recalcValues<double>(array::Array<double> prev_vals, array::Array<double> params,
                         std::vector<std::function<double(array::Array<double>)>> discrep_func);

template array::Array<long>
    recalcValues<long>(array::Array<long> prev_vals, array::Array<long> params,
                       std::vector<std::function<long(array::Array<long>)>> discrep_func);

template array::Array<long long>
    recalcValues<long long>(array::Array<long long> prev_vals, array::Array<long long> params,
                            std::vector<std::function<long long(array::Array<long long>)>> discrep_func);

template array::Array<complexd>
    recalcValues<complexd>(array::Array<complexd> prev_vals, array::Array<complexd> params,
                           std::vector<std::function<complexd(array::Array<complexd>)>> discrep_func);

template array::Array<complexl>
    recalcValues<complexl>(array::Array<complexl> prev_vals, array::Array<complexl> params,
                           std::vector<std::function<complexl(array::Array<complexl>)>> discrep_func);

template array::Array<complexll>
    recalcValues<complexll>(array::Array<complexll> prev_vals, 
                            array::Array<complexll> params,
                            std::vector<std::function<complexll(array::Array<complexll>)>> discrep_func);

// recalcJacobian templates

template array::Array<double>
    recalcJacobian<double>(array::Array<double> prev_vals, array::Array<double> params,
                           std::vector<std::vector<std::function<double(array::Array<double>)>>> jacob_func);

template array::Array<long>
    recalcJacobian<long>(array::Array<long> prev_vals, array::Array<long> params,
                         std::vector<std::vector<std::function<long(array::Array<long>)>>> jacob_func);

template array::Array<long long>
    recalcJacobian<long long>(array::Array<long long> prev_vals, array::Array<long long> params,
                              std::vector<std::vector<std::function<long long(array::Array<long long>)>>> jacob_func);

template array::Array<complexd>
    recalcJacobian<complexd>(array::Array<complexd> prev_vals, array::Array<complexd> params,
                             std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>> jacob_func);

template array::Array<complexl>
    recalcJacobian<complexl>(array::Array<complexl> prev_vals, array::Array<complexl> params,
                             std::vector<std::vector<std::function<complexl(array::Array<complexl>)>>> jacob_func);

template array::Array<complexll>
    recalcJacobian<complexll>(array::Array<complexll> prev_vals,  array::Array<complexll> params,
                              std::vector<std::vector<std::function<complexll(array::Array<complexll>)>>> jacob_func);

// Newton-Rapson method for solving non-linear equations: implementation for R^{n} -> R^{n}

template array::Array<double> 
    newton_opt<double, double>(std::vector<std::function<double(array::Array<double>)>> func,
                               std::vector<std::vector<std::function<double(array::Array<double>)>>> deriv,
                               array::Array<double> position,
                               double eps, int epochs_max);

template array::Array<long> 
    newton_opt<long, long>(std::vector<std::function<long(array::Array<long>)>> func,
                           std::vector<std::vector<std::function<long(array::Array<long>)>>> deriv,
                           array::Array<long> position,
                           long eps, int epochs_max);

template array::Array<long long> 
    newton_opt<long long, long long>(std::vector<std::function<long long(array::Array<long long>)>> func,
                                     std::vector<std::vector<std::function<long long(array::Array<long long>)>>> deriv,
                                     array::Array<long long> position,
                                     long long eps, int epochs_max);

template array::Array<complexd> 
    newton_opt<complexd, double>(std::vector<std::function<complexd(array::Array<complexd>)>> func,
                                 std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>> deriv,
                                 array::Array<complexd> position,
                                 double eps, int epochs_max);

template array::Array<complexl> 
    newton_opt<complexl, long>(std::vector<std::function<complexl(array::Array<complexl>)>> func,
                               std::vector<std::vector<std::function<complexl(array::Array<complexl>)>>> deriv,
                               array::Array<complexl> position,
                               long eps, int epochs_max);

template array::Array<complexll> 
    newton_opt<complexll, long long>(std::vector<std::function<complexll(array::Array<complexll>)>> func,
                                    std::vector<std::vector<std::function<complexll(array::Array<complexll>)>>> deriv,
                                    array::Array<complexll> position,
                                    long long eps, int epochs_max);



} // namespace gallite::optimize