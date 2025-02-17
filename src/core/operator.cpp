#include <iostream>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include "array/array.hpp"

#include "core/operator.hpp"

namespace gallite::operators{

// enum class CondType{
//     Operator,
//     Dirichlet,
//     Neumann,
//     Periodic
// };


template <typename GridType, typename ValType>
BoundaryCond<GridType, ValType>::BoundaryCond(){}


template <typename GridType, typename ValType>
BoundaryCond<GridType, ValType>::BoundaryCond(char var, GridType loc, ValType value, CondType type)
: var(var), loc(loc), value(value), bctype(type)
{
    switch (bctype)
    {
    case CondType::Dirichlet:
        diff_axes = {};
        break;
    case CondType::Neumann:
        diff_axes = {0};
        break;
    case CondType::Periodic:
        throw std::runtime_error("Periodic bconds are not yet implemented.");
        break;
    default:
        throw std::runtime_error("Arbitrary operator bconds are not yet implemented.");
        break;
    }  
}

template <typename GridType, typename ValType>
CondType BoundaryCond<GridType, ValType>::type() const
{
    return bctype;
}

}