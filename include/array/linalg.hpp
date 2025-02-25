#pragma once

#include <cstdlib>
#include <cstddef>
// #include <initializer_list>
#include <vector>

#include "array/array.hpp"

namespace gallite::linalg
{

class linalg_exception : public std::runtime_error
{
public:
   explicit linalg_exception(const std::string& msg);

   virtual ~linalg_exception() throw();

   virtual const char* what() const throw();
   
private:
   std::string msg_;
};

template <typename T, typename G>
G norm(array::Array<T> A, int ord);

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<int>> lup(array::Array<T> A);

template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b);

} // namespace gallite::linalg