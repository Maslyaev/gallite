#pragma once

#include <iostream>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include "array/array.hpp"

namespace gallite::operators{

enum class CondType{
    Operator,
    Dirichlet,
    Neumann,
    Periodic
};

template <typename GridType, typename ValType>
struct BoundaryCond{
    bool condset;
    CondType bctype;

    char var;
    std::vector<int> diff_axes;    
    GridType loc;
    ValType value;

    BoundaryCond();
    
    BoundaryCond(char var, GridType loc, ValType value, CondType type);

    BoundaryCond(char var, std::vector<int> diff_axes, ValType value, CondType type);

    CondType type() const; 
};

}