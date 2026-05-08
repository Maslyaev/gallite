#pragma once

#include <vector>
#include <map>
#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"
#include "core/discrepancies.hpp"

// #ifndef uint
// #define uint unsigned int
// #endif

typedef unsigned int uint;

namespace gallite::optimize{

// Add here virtual class and some case-specific children
template <typename T>
struct InitPosGenerator{
    luint dim = 0;

    T operator()(luint root_ord, luint order);
};

template <typename T>
struct LegendrePolyInitPos : InitPosGenerator<T>{
    luint dim = 1;

    T operator()(luint root_ord, luint order);
};


template <typename T>
T newton_opt(const std::function<T(T)>& func,
             const std::function<T(T)>& deriv,
             T position, 
             T eps = static_cast <T> (1E-8), uint epochs_max = 1E5);


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type> solvable,
                           array::Array<T>& position,
                           T eps = static_cast <T> (1E-8), uint epochs_max = 1E4,
                           bool levenberg_marquardt_on = false, bool armijo_on = false);

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type> solvable,
                           array::Array<T>& position,
                           T eps = static_cast <T> (1E-8), uint epochs_max = 1E4,
                           bool levenberg_marquardt_on = false, bool armijo_on = false,
                           const std::vector<std::pair<std::vector<int>, std::vector<int>>> subproblems);

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
T armijoBacktrackingLS(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                       array::Array<T> func_vals, array::Array<T> jacobian,
                       array::Array<T> init_params, array::Array<T> increment,
                       T alpha, T rho, T c, uint iter_max = 4); // 1E1

} // namespace gallite::optimize