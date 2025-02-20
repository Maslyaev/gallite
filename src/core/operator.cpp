#include <iostream>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include "array/array.hpp"

#include "core/operator.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexl
#define complexl std::complex<long>
#endif

#ifndef complexll
#define complexll std::complex<long double>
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
CondType BoundaryCond<GridType, ValType>::type() const
{
    return bctype;
}

// Explicit instantiation

// Operator class 

template class BoundaryCond<double, double>;

template class BoundaryCond<long, long>;

template class BoundaryCond<long double, long double>;

template class BoundaryCond<complexd, double>;

template class BoundaryCond<complexd, complexd>;

template class BoundaryCond<complexl, long>;

template class BoundaryCond<complexl, complexl>;

template class BoundaryCond<complexll, long double>;

template class BoundaryCond<complexll, complexll>;

}