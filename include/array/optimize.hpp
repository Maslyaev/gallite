#pragma once

#include <vector>
#include <map>
#include <numeric>
#include <functional>
#include <math.h>

#include "types.hpp"

#include "array/array.hpp"
#include "core/discrepancies.hpp"

namespace gallite::optimize{

using namespace gallite::types;

// Add here virtual class and some case-specific children
template <typename T>
struct InitPosGenerator{
    luint dim = 0;

    explicit InitPosGenerator(luint dim = 0) : dim(dim) {}
    virtual ~InitPosGenerator() = default;

    virtual T operator()(const luint root_ord, const luint order) const;
};

template <typename T>
struct LegendrePolyInitPos : InitPosGenerator<T>{
    LegendrePolyInitPos() : InitPosGenerator<T>(1) {}

    T operator()(const luint root_ord, const luint order) const override;
};


template <typename T>
T newton_opt(const std::function<T(T)>& func,
             const std::function<T(T)>& deriv,
             T position, 
             real_type_t<T> eps = 1E-8, uint epochs_max = 1E5);


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                           array::Array<T>& position,
                           real_type_t<T> eps = 1E-8, uint epochs_max = 1E4,
                           bool levenberg_marquardt_on = false, bool armijo_on = false,
                           bool use_reference = false, 
                           const array::Array<T>& reference_position = array::Array<T>()
                        );

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
real_type_t<T> armijoBacktrackingLS(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                                    array::Array<T>& func_vals, array::Array<T>& jacobian,
                                    array::Array<T>& init_params, array::Array<T>& increment,
                                    real_type_t<T> alpha, real_type_t<T> rho,
                                    real_type_t<T> c, uint iter_max = 4);

} // namespace gallite::optimize