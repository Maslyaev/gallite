#pragma once

// using namespace std;
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include <array/array.hpp>

namespace gallite::operators{

// mimic solver architecture



enum class CondType{
    Operator,
    Dirichlet,
    Neumann,
    Periodic
};

template <typename GridType, typename ValType>
struct BoundaryCond{
    bool condset;
    CondType type;
    GridType loc;
    ValType value;

    BoundaryCond(GridType loc, ValType value, CondType type)
    : loc(loc), value(value), type(type)
    {
        switch (type)
        {
        case Dirichlet:
            /* code */
            break;
        case Neumann:

            break;
        case Periodic:

            break;
        default:
            break;
        }
    }

}


}