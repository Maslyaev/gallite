#include <vector>
#include <map>
#include <string>
#include <tuple>
#include <stdexcept>
#include <math.h>

#include "array/array.hpp"
#include "array/linalg.hpp"

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexl
#define complexl std::complex<long>
#endif

#ifndef complexll
#define complexll std::complex<long long>
#endif

namespace gallite::linalg{

template <typename T, typename G>
G norm(array::Array<T> A, int ord){
    G val = static_cast <G> (0.0);

    switch (ord)
    {
    case 1:
        for (T a : A){
            val += std::abs(a);
        }
        break;

    case 2:
        for (T a : A){
            val += std::pow(a, 2);
        }
        val = std::sqrt(val);
        break;
    
    default:
        for (T a : A){
            val += std::pow(a, ord);
        }
        // val = std::pow(a, 1./ord);
        break;
    }

    return val;
}

// Rethink logic of accessing 2d-array elements

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> lup(array::Array<T> A){
    // int n = A.shape[0];
    int n = A.shape[0];
    std::vector<int> new_shape = {0};
    array::Array<T> P{0};

    for (int idx = 0; idx < n; idx++)
    {
        P.push_back(idx);
    }

    for (int idx_k = 0; idx_k < n; idx_k++)
    {
        T p = static_cast <T> (0);
        int permute_k = -1;
        T err_tol = static_cast <T> (0.05);
        
        for (int idx_i = idx_k; idx_i < n; idx_i++)
        {
            if (std::abs(A.at({idx_i, idx_k})) > p)
            {
                p = std::abs(A.at({idx_i, idx_k}));
                permute_k = idx_i;
            }
        }
        
        if (p < err_tol)
        {
            throw std::runtime_error{"Singular matrix detected"};
        }

        P.swap(permute_k, idx_k);
        A.swap(permute_k, idx_k, 0);

        for (int idx_i = idx_k+1; idx_i < n; idx_i++)
        {
            A.at({idx_i, idx_k}) *= 1./A.at({idx_k, idx_k});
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
    return {L, U, P};
}


template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b){
    // Solve system Ax = b, using lup-algorithm
    auto [L, U, P] = lup(A);

    if (L.shape[0] != b.size())
    {
        throw std::runtime_error("Dims of matrix A and b mismatch, no solution can be produced.");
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
            for (int idx_j = idx_i+1; idx_j < n; idx_j++)
            {
                subst_sum += U.at({idx_i, idx_j}) * x.at(idx_j);
            } 
            x.at(idx_i) = (y.at(idx_i) - subst_sum) / U.at({idx_i, idx_i});
        }
    }
    return x;
}

// Explicit declaration for functions

// norm templates  

template double norm<double, double>(array::Array<double> A, int ord);

template long norm<long, long>(array::Array<long> A, int ord);

template long long norm<long long, long long>(array::Array<long long> A, int ord);

template double norm<complexd>(array::Array<complexd> A, int ord);

template long norm<complexl>(array::Array<complexl> A, int ord);

template long long norm<complexll>(array::Array<complexll> A, int ord);

// LUP decomposition templates

template std::tuple<array::Array<double>, array::Array<double>, array::Array<double>>
    lup<double>(array::Array<double> A);

template std::tuple<array::Array<long>, array::Array<long>, array::Array<long>>
    lup<long>(array::Array<long> A);

template std::tuple<array::Array<long long>, array::Array<long long>, array::Array<long long>>
    lup<long long>(array::Array<long long> A);

template std::tuple<array::Array<complexd>, array::Array<complexd>, array::Array<complexd>>
    lup<complexd>(array::Array<complexd> A);

template std::tuple<array::Array<complexl>, array::Array<complexl>, array::Array<complexl>>
    lup<complexl>(array::Array<complexl> A);

template std::tuple<array::Array<complexll>, array::Array<complexll>, array::Array<complexll>>
    lup<complexll>(array::Array<complexll> A);

// system of linear equations solve template

template array::Array<double> solve(array::Array<double> A, array::Array<double> b);

template array::Array<long> solve(array::Array<long> A, array::Array<long> b);

template array::Array<long long> solve(array::Array<long long> A, array::Array<long long> b);

template array::Array<complexd> solve<complexd>(array::Array<complexd> A, array::Array<complexd> b);

template array::Array<complexl> solve<complexl>(array::Array<complexl> A, array::Array<complexl> b);

template array::Array<complexll> solve<complexll>(array::Array<complexll> A, array::Array<complexll> b);

}; // namespace gallite::linalg