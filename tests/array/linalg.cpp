#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include <random>
#include <chrono>

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "array/precond.hpp"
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

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

using namespace gallite::array;
using namespace gallite::linalg;
using namespace gallite::precond;

template <typename T>
Array<T> getRandomSquareMatrix(luint size, unsigned seed, T left = T(0.), T right = T(1.))
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<long double> distribution;
    if constexpr(std::is_same_v<T, complexf> || std::is_same_v<T, complexd> || std::is_same_v<T, complexdd>)
        distribution = std::uniform_real_distribution<long double>(static_cast <long double> (left.real()), 
                                                                   static_cast <long double> (right.real()));
    else
        distribution = std::uniform_real_distribution<long double>(static_cast <long double> (left),
                                                                   static_cast <long double> (right));

    std::vector<luint> shape = {size, size};
    Array<T> matrix = zeros<T>(shape);
    for (luint i = 0; i < size; i++)
    {
        for (luint j = 0; j < size; j++)
        {
            if constexpr(std::is_same_v<T, complexf> || std::is_same_v<T, complexd> || std::is_same_v<T, complexdd>)
                matrix.at({i, j}) = T(distribution(rng), distribution(rng));
            else
                matrix.at({i, j}) = static_cast <T> (distribution(rng));
        }
    }

    return matrix;
}

template <typename T>
Array<T> getPoorCondNumMatrix(luint size, unsigned seed, 
                              T high_singval = T(10000.), T low_singval = T(1.),
                              T left = T(0.), T right = T(1.))
{
    bool s1, s2;
    Array<T> U = getRandomSquareMatrix<T>(size, seed, left, right);
    std::tie(s1, U) = GramSchmidtOrtho(U, false);
    // std::cout << "--------------- U in getPoorCondNumMatrix ---------------\n";
    // U.numpyOutput();

    Array<T> V = getRandomSquareMatrix<T>(size, seed+10, left, right);
    std::tie(s2, V) = GramSchmidtOrtho(V, true);
    // std::cout << "--------------- V in getPoorCondNumMatrix ---------------\n";
    // V.numpyOutput();

    Array<T> S = zeros_like<T>(U);

    for (luint i = 0; i < S.shape.at(0); i++)
    {
        S.at({i, i}) = high_singval * T(S.shape.at(0) - 1 - i)/T(S.shape.at(0) - 1) +
                       low_singval * T(i)/T(S.shape.at(0) - 1);
    }

    // std::cout << "--------------- S in getPoorCondNumMatrix ---------------\n";
    // S.numpyOutput();
    // std::cout << "In getPoorCondNumMatrix orthogonalization successes:" << s1 << " & " << s2 << '\n';

    Array<T> res = U.mmprod(S);
    res = res.mmprod(V);
    return res;
}

template <typename T>
Array<T> getHilbertSquareMatrix(luint size, unsigned seed, T left = T(0.), T right = T(1.))
{
    // Must be singular and det -> 0 as size grows
    UNUSED(seed); UNUSED(left); UNUSED(right);

    std::vector<luint> shape = {size, size};
    Array<T> matrix = zeros<T>(shape);
    for (luint i = 0; i < size; i++)
    {
        for (luint j = 0; j < size; j++)
        {
            if constexpr(std::is_same_v<T, complexf> || std::is_same_v<T, complexd> || std::is_same_v<T, complexdd>)
                matrix.at({i, j}) = T(1./(static_cast<long double>(i) + static_cast<long double>(j) + 1.), 
                                      1./(static_cast<long double>(i) + static_cast<long double>(j) + 1.));
            else
                matrix.at({i, j}) = static_cast <T> (1./(static_cast<long double>(i) + static_cast<long double>(j) + 1.));
        }
    }

    matrix.numpyOutput(); // std::ostream& stream = 
    // UNUSED(stream);
    return matrix;
}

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
}

template <typename T>
bool runMatrixOperationsTest(T eps = T(1E-7), unsigned seed = 0, luint size = 50, bool random_matrix = true)
{
    Array<T> A;
    if (random_matrix)
        A = getRandomSquareMatrix<T>(size, seed);
    else
        A = getPoorCondNumMatrix<T>(size, seed, T(109121345.07874928));

    Array<T> A_copy = A;

    auto [L, U, P_flat] = lup(A);

    Array<T> P = zeros_like(A);
    for (luint i = 0; i < P_flat.size(); i++)
        P.at({i, P_flat.at(i)}) = T(1.);    

    Array<T> reconstr = P.mmprod(L, true);
    reconstr = reconstr.mmprod(U);

    bool correct_LUP = is_close(reconstr, A_copy, eps);
    std::cout << "correct_LUP flag is " << static_cast <int> (correct_LUP) << '\n';

    return correct_LUP;
}


template <typename T>
void runOrthogonalizationTest()
{
    bool ortho_success_flag, rm_ortho_success_flag;
    Array<T> eye_matrix = eye<T>(3);
    std::tie(ortho_success_flag, eye_matrix) = GramSchmidtOrtho<T>(eye_matrix);
    std::cout << "Orthogonalization success flag: " << ortho_success_flag << '\n';
    eye_matrix.numpyOutput(); // std::ostream& stream = 
    // UNUSED(stream);

    luint size = 10;
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();


    Array<T> random_matrix = getRandomSquareMatrix<T>(size, seed);

    std::cout << "--------------- Random matrix before ---------------\n";
    random_matrix.numpyOutput(); // stream =

    std::tie(rm_ortho_success_flag, random_matrix) = GramSchmidtOrtho<T>(random_matrix);
    std::cout << "--------------- Random matrix after ---------------\n";
    random_matrix.numpyOutput(); // stream =

    std::cout << "--------------- Poor Cond Num Matrix ---------------\n";
    Array<T> high_singval_matrix = getPoorCondNumMatrix<T>(size, seed, T(1E8));
    high_singval_matrix.numpyOutput(); // stream =
}

template <typename T>
void testPrecond(T eps = T(1E-7), unsigned seed = 0, luint size = 20)
{
    UNUSED(eps);
    Array<T> A;

    A = getPoorCondNumMatrix<T>(size, seed, T(10000000.));
    A.numpyOutput(); // std::ostream& stream = 

    Array<T> D_1, D_2;
    std::tie(D_1, A, D_2) = precondMatrix(A, 300, T(1e-8));
    A.numpyOutput(); // stream =
    // UNUSED(stream);
}

template <typename T>
void testPrecondArticle(T eps = T(1E-7), unsigned seed = 0, luint size = 20)
{
    UNUSED(eps); UNUSED(seed); UNUSED(size);
    Array<T> A = ones<T>({2, 2});
    A.at({0, 0}) = T(1.); A.at({0, 1}) = T(2420);
    A.at({1, 0}) = T(1.); A.at({1, 1}) = T(1.58);

    // A = getPoorCondNumMatrix<T>(size, seed, T(10000000.));
    A.numpyOutput(); // std::ostream& stream = 

    Array<T> D_1, D_2;
    std::tie(D_1, A, D_2) = precondMatrix(A, 300, T(1e-8));
    A.numpyOutput(); // stream = 
    // UNUSED(stream);
}

int main()
{
    // runLinalgTest<float>(1E-6f);
    // runLinalgTest<double>(1E-7);
    // runLinalgTest<long double>(1E-8l);
    // runLinalgTest<complexf>(complexf(1E-6f));
    // runLinalgTest<complexd>(complexf(1E-7));
    // runLinalgTest<complexdd>(complexf(1E-8l));

    // std::cout << "Basic linalg tests have been conducted successfully.\n";
    // luint size = 150;
    // unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    // bool use_random_matrix = false;

    // bool e1, e2, e3, e4, e5, e6;
    // e1 = runMatrixOperationsTest<float>(1E-5f, seed, size, use_random_matrix);   // runMatrixOperationsTest
    // e2 = runMatrixOperationsTest<double>(1E-8f, seed, size, use_random_matrix);
    // e3 = runMatrixOperationsTest<long double>(1E-10l, seed, size, use_random_matrix);

    // e4 = runMatrixOperationsTest<complexf>(1E-5f, seed, size, use_random_matrix);
    // e5 = runMatrixOperationsTest<complexd>(1E-8f, seed, size, use_random_matrix);
    // e6 = runMatrixOperationsTest<complexdd>(1E-10l, seed, size, use_random_matrix);

    // std::cout << "LUP tests: " << e1 << ' ' << e2 << ' ' << e3 << ' ' << e4 << ' ' << e5 << ' ' << e6 << '\n';
    // // TEST_ASSERT(e1 && e2 && e3 && e4 && e5 && e6)
    // runOrthogonalizationTest<double>();
    testPrecondArticle<double>();
    return 0;
}