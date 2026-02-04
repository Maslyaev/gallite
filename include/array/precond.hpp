#pragma once

#include <cstdlib>
#include <cstddef>
// #include <initializer_list>
#include <vector>

#include "array/array.hpp"

typedef long unsigned int luint;

namespace gallite::precond
{

template <typename T>
T norm(const array::Array<T>& A, int ord);

template <typename T>
bool assertDiagonality(const array::Array<T>& arg, const T eps = T(1E-9));

template <typename T>
array::Array<T> inverseDiagMatrix(const array::Array<T>& arg);

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> precondMatrix(const array::Array<T>& arg, 
                                                                            const uint iter_max = 1E5, const T eps = T(1E-8));

} // namespace gallite::linalg