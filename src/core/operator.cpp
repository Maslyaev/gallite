#include <iostream>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include "array/array.hpp"

#include "core/operator.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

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
BoundaryCond<GridType, ValType>::BoundaryCond(char var, std::vector<int> diff_axes, ValType value, CondType type)
: var(var), loc(loc), value(value), diff_axes(diff_axes)
{
    switch (diff_axes.size())
    {
    case 0:
        bctype = CondType::Dirichlet;
        break;
    case 1:
        bctype = CondType::Neumann;
        break;
    default:
        bctype = CondType::Operator;
        break;
    }  
}

template <typename GridType, typename ValType>
CondType BoundaryCond<GridType, ValType>::type() const
{
    return bctype;
}

// Explicit instantiation

// Operator class 

template class BoundaryCond<float, float>;

template class BoundaryCond<double, double>;

template class BoundaryCond<long double, long double>;

template class BoundaryCond<float, complexf>;

template class BoundaryCond<complexf, complexf>;

template class BoundaryCond<double, complexd>;

template class BoundaryCond<complexd, complexd>;

template class BoundaryCond<long double, complexdd>;

template class BoundaryCond<complexdd, complexdd>;

}