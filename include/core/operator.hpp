#pragma once

#include <iostream>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include "types.hpp"

#include "array/array.hpp"


namespace gallite::operators{

using namespace gallite::types;

enum class CondType{
    Operator,
    Dirichlet,
    Neumann,
    Periodic
};

template <typename GridType, typename ValType>
struct BoundaryCond{
    uint var;
    GridType loc;
    ValType value;

    CondType bctype;
    std::vector<uint> diff_axes;    

    // bool condset;

    BoundaryCond();
    
    BoundaryCond(uint var, GridType loc, ValType value, CondType type);

    BoundaryCond(uint var, GridType loc, ValType value, std::vector<uint> diff_axes);

    CondType type() const; 
};

}