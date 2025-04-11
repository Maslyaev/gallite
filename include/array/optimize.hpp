#pragma once

#include <vector>
#include <map>
#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"
#include "core/discrepancies.hpp"

namespace gallite::optimize{

// Add here virtual class and some case-specific children
template <typename T>
struct InitPosGenerator{
    int dim = 0;

    T operator()(int root_ord, int order);
};


template <typename T>
struct LegendrePolyInitPos : InitPosGenerator<T>{
    int dim = 1;

    T operator()(int root_ord, int order);
};


template <typename T, typename G>
T newton_opt(const std::function<T(T)>& func,
             const std::function<T(T)>& deriv,
             T position, 
             G eps = static_cast <G> (1E-6), int epochs_max = 1E5);


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(
                           discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type> solvable,
                           array::Array<T> position,
                           T eps = static_cast <T> (1E-6), int epochs_max = 1E4,
                           bool levenberg_marq_on = false, bool armijo_on = false);

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
T armijoBacktrackingLS(
                       discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                       array::Array<T> func_vals, array::Array<T> jacobian,
                       array::Array<T> init_params, array::Array<T> increment,
                       T alpha, T rho, T c, unsigned int iter_max = 1E2);

} // namespace gallite::optimize