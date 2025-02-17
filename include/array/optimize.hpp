#pragma once

#include <vector>
#include <map>
#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"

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
T newton_opt(std::function<T(T)> func,
             std::function<T(T)> deriv,
             T position, 
             G eps = static_cast <G> (1E-6), int epochs_max = 1E5);


template <typename T>
array::Array<T> recalcValues(array::Array<T> prev_vals, array::Array<T> params,
                             std::vector<std::function<T(array::Array<T>)>> discrep_func);


template <typename T>
array::Array<T> recalcJacobian(array::Array<T> prev_vals, array::Array<T> params,
                               std::vector<std::vector<std::function<T(array::Array<T>)>>> jacob_func);


template <typename T, typename G>
array::Array<T> newton_opt(std::vector<std::function<T(array::Array<T>)>> func,
                           std::vector<std::vector<std::function<T(array::Array<T>)>>> deriv,
                           array::Array<T> position,
                           G eps = static_cast <G> (1E-6), int epochs_max = 1E4);

} // namespace gallite::optimize