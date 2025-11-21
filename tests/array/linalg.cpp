#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "../tester.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

using namespace gallite::array;
using namespace gallite::linalg;

template <typename T>
void runLinalgTest(T eps = T(1E-7))
{

    // 3x3 solve general test

    Array<T> A({3, 3});
    Array<T> b(3);
    Array<T> x_ref(3);

    std::cout << "Boop!\n";

    A.at({0, 0}) = static_cast<T> (1.); A.at({0, 1}) = static_cast<T> (1.); A.at({0, 2}) = static_cast<T> (2.);
    A.at({1, 0}) = static_cast<T> (3.); A.at({1, 1}) = static_cast<T> (4.); A.at({1, 2}) = static_cast<T> (5.);
    A.at({2, 0}) = static_cast<T> (6.); A.at({2, 1}) = static_cast<T> (7.); A.at({2, 2}) = static_cast<T> (8.);

    b.at(0) = static_cast<T> (1.); b.at(1) = static_cast<T> (2.); b.at(2) = static_cast<T> (3.);
    x_ref.at(0) = static_cast<T> (0.); x_ref.at(1) = static_cast<T> (-1./3.); x_ref.at(2) = static_cast<T> (2./3.);

    std::cout << "Proceeding to LUP solutuion.\n";

    Array<T> x_solution = solve(A, b);

    std::cout << "LUP solved\n";
    // for (unsigned int idx = 0; idx < x_solution.size(); idx++)
    //     std::cout << x_solution.at(idx) << ' ' << x_ref.at(idx) << " | ";
    // std::cout << '\n';

    TEST_ASSERT(is_close(x_solution, x_ref, eps));

    // Singular matrix test

    bool singval_passed = false;

    try
    {
    Array<T> A({3, 3});
    Array<T> b(3);

    A.at({0, 0}) = static_cast<T> (0.); A.at({0, 1}) = static_cast<T> (1.); A.at({0, 2}) = static_cast<T> (2.);
    A.at({1, 0}) = static_cast<T> (3.); A.at({1, 1}) = static_cast<T> (4.); A.at({1, 2}) = static_cast<T> (5.);
    A.at({2, 0}) = static_cast<T> (6.); A.at({2, 1}) = static_cast<T> (7.); A.at({2, 2}) = static_cast<T> (8.);

    b.at(0) = static_cast<T> (1.); b.at(1) = static_cast<T> (2.); b.at(2) = static_cast<T> (3.);

    Array<T> x_solution = solve(A, b);
    throw std::runtime_error("linalg_exception, associated with singular matrix in LUP solve, was not thrown.");
    }
    catch(linalg_exception& ex)
    {
        singval_passed = true;
    }
    TEST_ASSERT(singval_passed);

    // TODO: introduce LUP decomposition tests...
}

int main()
{
    runLinalgTest<float>(1E-6f);    
    runLinalgTest<double>(1E-7);
    runLinalgTest<long double>(1E-8l);
    runLinalgTest<complexf>(complexf(1E-6f));
    runLinalgTest<complexd>(complexf(1E-7));
    runLinalgTest<complexdd>(complexf(1E-8l));                
    return 0;
}