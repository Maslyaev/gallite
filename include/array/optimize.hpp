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


template <typename T, typename discrepancy_eval>
array::Array<T> recalcValues(array::Array<T> prev_vals, const array::Array<T> params,
                             const std::vector<discrepancy_eval>& discrep_func);


template <typename T, typename discrepancy_jacob>
array::Array<T> recalcJacobian(array::Array<T> prev_vals, const array::Array<T> params,
                               const std::vector<std::vector<discrepancy_jacob>>& jacob_func);


template <typename T, typename G, typename discrepancy_eval, typename discrepancy_jacob>
array::Array<T> newton_opt(const std::vector<discrepancy_eval>& func,
                           const std::vector<std::vector<discrepancy_jacob>>& deriv,
                           array::Array<T> position,
                           G eps = static_cast <G> (1E-6), int epochs_max = 1E4,
                           bool levenberg_marq_on = false, bool armijo_on = false);

template <typename T, typename discrepancy_type>
T armijoBacktrackingLS(const std::vector<discrepancy_type>& func,
                       array::Array<T> func_vals, array::Array<T> jacobian,
                       array::Array<T> init_params, array::Array<T> increment,
                       T alpha, T rho, T c, unsigned int iter_max = 1E2);

// template <typename T>
// array::Array<T> recalcValues(array::Array<T> prev_vals, const array::Array<T> params,
//                              const std::vector<discrepancies::EvalFunc<T>>& discrep_func);


// template <typename T>
// array::Array<T> recalcJacobian(array::Array<T> prev_vals, const array::Array<T> params,
//                                const std::vector<std::vector<discrepancies::EvalJacob<T>>>& jacob_func);


// template <typename T, typename G>
// array::Array<T> newton_opt(const std::vector<discrepancies::EvalFunc<T>>& func,
//                            const std::vector<std::vector<discrepancies::EvalJacob<T>>>& deriv,
//                            array::Array<T> position,
//                            G eps = static_cast <G> (1E-6), int epochs_max = 1E4);                           

} // namespace gallite::optimize