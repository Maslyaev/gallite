#include <vector>
#include <map>
#include <string>
#include <tuple>
#include <stdexcept>
#include <math.h>
#include <iostream>

#include "array/array.hpp"
#include "array/linalg.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite::linalg{

linalg_exception::linalg_exception(const std::string& msg)
    : std::runtime_error(msg)
{}

linalg_exception::~linalg_exception() throw() {}

const char* linalg_exception::what() const throw()
{
    return msg_.c_str();
}


template <typename T, typename G>
G norm(array::Array<T> A, int ord){
    G val = static_cast <G> (0.0);

    switch (ord)
    {
    case 1:
        throw std::runtime_error("1 Norm not implemented yet");
        // for (T a : A){
        //     val += (std::abs(a.real()) + std::abs(a.imag()));
        // }
        break;

    case 2:
        for (T a : A){
            val += std::pow(std::abs(a), 2);
        }
        val = std::sqrt(val);
        break;
    
    default:
        throw std::runtime_error("N != 2 - Norm not implemented yet");
        // for (T a : A){
        //     val += std::pow(std::pow(a.real(), a) + std::pow(a.imag(), a), -a);
        // }
        // val = std::pow(a, 1./ord);
        break;
    }

    return val;
}

// Rethink logic of accessing 2d-array elements

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<int>> lup(array::Array<T> A){
    // Consider parallelizable versions of the LUP decomposition
    // int n = A.shape[0];
    int n = A.shape[0];
    std::vector<int> new_shape = {0};
    array::Array<int> P{n};

    for (int idx = 0; idx < n; idx++)
    {
        P.at(idx) = idx;
    }
    T err_tol = static_cast <T> (1E-12);    

    auto err_tol_val = std::abs(err_tol);
    for (int idx_k = 0; idx_k < n; idx_k++)
    {
        T p = static_cast <T> (0);
        int permute_k = -1;

        
        for (int idx_i = idx_k; idx_i < n; idx_i++)
        {
            // std::cout << std::abs(A.at({idx_i, idx_k})) << " vs " << std::abs(p) << "in idx " << idx_k << '\n';
            if (std::abs(A.at({idx_i, idx_k})) > std::abs(p))
            {
                // std::cout << "Greater!" << '\n';
                p = std::abs(A.at({idx_i, idx_k}));
                permute_k = idx_i;
            }
        }
        
        if (std::abs(p) < err_tol_val)
        {
            std::cout << "Singular matrix: p = " << p << " at " << idx_k << " less than tolearble error.\n";
            throw linalg_exception{"Singular matrix detected"};
        }

        P.swap(permute_k, idx_k, 0);
        A.swap(permute_k, idx_k, 0);

        for (int idx_i = idx_k+1; idx_i < n; idx_i++)
        {
            A.at({idx_i, idx_k}) *= static_cast<T> (1.)/A.at({idx_k, idx_k});
            for (int idx_j = idx_k+1; idx_j < n; idx_j++)
            {
                A.at({idx_i, idx_j}) -= A.at({idx_i, idx_k}) * A.at({idx_k, idx_j});
            } 
        }
    }

    array::Array<T> L = zeros_like(A);

    array::Array<T> U = zeros_like(A);        

    for (int idx_i = 0; idx_i < n; idx_i++)
    {
        #pragma pragma omp parallel        
        for (int idx_j = 0; idx_j < n; idx_j++)
        {
            if (idx_i > idx_j)
            {
                L.at({idx_i, idx_j}) = A.at({idx_i, idx_j});
            }
            else
            {
                U.at({idx_i, idx_j}) = A.at({idx_i, idx_j});
            }
        }
    }
    return std::make_tuple(L, U, P);
}


template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b){
    // Solve system Ax = b, using lup-algorithm
    auto [L, U, P] = lup<T>(A);

    if (L.shape[0] != b.size())
    {
        throw linalg_exception("Dims of matrix A and b mismatch, no solution can be produced.");
    }

    int n = L.shape[0];
    array::Array<T> x{n};
    array::Array<T> y{n};

    // forward substitution phase
    for (int idx_i = 0; idx_i < n; idx_i++)
    {
        if (idx_i == 0)
        {
            y.at(idx_i) = b.at(P.at(idx_i)); // [idx_i] Ugly!
        }
        else
        {
            T subst_sum = 0;
            #pragma pragma omp for reduction(+ : subst_sum)
            for (int idx_j = 0; idx_j < idx_i; idx_j++)
            {
                subst_sum += y.at(idx_j) * L.at({idx_i, idx_j});
            }
            y.at(idx_i) = b.at(P.at(idx_i)) - subst_sum; // Ugly!
        }
    }

    // backward substitution phase
    for (int idx_i = n-1; idx_i >= 0; idx_i--)
    {
        if (idx_i == n-1)
        {
            x.at(idx_i) = y.at(idx_i) / U.at({idx_i, idx_i});
        }        
        else
        {
            T subst_sum = 0;
            #pragma pragma omp for reduction(+ : subst_sum)            
            for (int idx_j = idx_i+1; idx_j < n; idx_j++)
            {
                subst_sum += U.at({idx_i, idx_j}) * x.at(idx_j);
            } 
            x.at(idx_i) = (y.at(idx_i) - subst_sum) / U.at({idx_i, idx_i});
        }
    }
    return x;
}

// Explicit instantiation for functions

// norm templates  

template float norm<float, float>(array::Array<float> A, int ord);

template double norm<double, double>(array::Array<double> A, int ord);

template long double norm<long double, long double>(array::Array<long double> A, int ord);

template float norm<complexf>(array::Array<complexf> A, int ord);

template double norm<complexd>(array::Array<complexd> A, int ord);

template long double norm<complexdd>(array::Array<complexdd> A, int ord);

// LUP decomposition templates

template std::tuple<array::Array<float>, array::Array<float>, array::Array<int>>
    lup<float>(array::Array<float> A);

template std::tuple<array::Array<double>, array::Array<double>, array::Array<int>>
    lup<double>(array::Array<double> A);

template std::tuple<array::Array<long double>, array::Array<long double>, array::Array<int>>
    lup<long double>(array::Array<long double> A);

template std::tuple<array::Array<complexf>, array::Array<complexf>, array::Array<int>>
    lup<complexf>(array::Array<complexf> A);

template std::tuple<array::Array<complexd>, array::Array<complexd>, array::Array<int>>
    lup<complexd>(array::Array<complexd> A);

template std::tuple<array::Array<complexdd>, array::Array<complexdd>, array::Array<int>>
    lup<complexdd>(array::Array<complexdd> A);

// system of linear equations solve template

template array::Array<float> solve(array::Array<float> A, array::Array<float> b);

template array::Array<double> solve(array::Array<double> A, array::Array<double> b);

template array::Array<long double> solve(array::Array<long double> A, array::Array<long double> b);

template array::Array<complexf> solve<complexf>(array::Array<complexf> A, array::Array<complexf> b);

template array::Array<complexd> solve<complexd>(array::Array<complexd> A, array::Array<complexd> b);

template array::Array<complexdd> solve<complexdd>(array::Array<complexdd> A, array::Array<complexdd> b);

}; // namespace gallite::linalg