#pragma once

#include <cstdlib>
#include <cstddef>
#include <vector>

#include "types.hpp"
#include "array/array.hpp"


namespace gallite::linalg
{

using namespace gallite::types;

class linalg_exception : public std::runtime_error
{
public:
   using std::runtime_error::runtime_error;

   explicit linalg_exception(const std::string& msg);

   virtual ~linalg_exception() throw();

   virtual const char* what() const throw();
   
private:
   std::string msg_;
};

// template <typename T, typename G>
// G norm(const array::Array<T>& A, int ord);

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