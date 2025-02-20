#pragma once

#include <cstdlib>
#include <cstddef>
// #include <initializer_list>
#include <vector>

#include "array/array.hpp"

namespace gallite::linalg
{

template <typename T, typename G>
G norm(array::Array<T> A, int ord);

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<int>> lup(array::Array<T> A);

template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b);

} // namespace gallite::linalg