#pragma once

#include <cstdlib>
#include <cstddef>
// #include <initializer_list>
#include <vector>

#include "array/array.hpp"

typedef long unsigned int luint;

// #ifndef luint
// #define luint long unsigned int
// #endif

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
G norm(const array::Array<T>& A, int ord);

// array::Array<luint> formPMatrix(array::Array<luint> p);

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<luint>> lup(array::Array<T>& A, bool det_check = true);

template <typename T>
array::Array<T> diagScaling(array::Array<T>& A, array::Array<T>& b);

// std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> diagScaling(array::Array<T>& A, array::Array<T>& b);

template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b);

template <typename T>
array::Array<T> projection(const array::Array<T>& u, const array::Array<T>& v, const bool rows = false);

template <typename T>
std::pair<int, array::Array<T>> GramSchmidtOrtho(const array::Array<T>& input, const bool rows = false);

} // namespace gallite::linalg