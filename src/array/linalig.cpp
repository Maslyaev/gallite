#include <vector>
#include <map>
#include <string>
#include <tuple>
#include <stdexcept>
#include <math.h>

#include <array.hpp>

namespace gallite::linalg{

template <typename T>
double norm(array::Array<T> A, int ord = 2){
    double val = 0.0;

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
            val += std::power(a, ord);
        }
        val = std::power(a, 1./ord);
        break;
    }

    return val;
}

// template <typename T>
// std::vector<array::Array<T>> eig(array::Array<T> A){

// Implement, if it is neccessary.

// }

// template <typename T>
// double condnum(array::Array<T> A){
    
// }

// template <typename T>
// bool issingular(array::Array<T> A){
//     if (A.ndim != 2){
//         throw std::runtime_error('Condition number can be calculated only for matrices.');
//     }
//     else if (A.shape[0] != A.shape[1]){
//         throw std::runtime_error('Condition number can be calculated only for square matrices.');
//     }
//     bool is_sing = false;
    

//     return 
// }




// Rethink logic of accessing 2d-array elements

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> lup(array::Array<T> A){
    int n = A.shape[0];
    array::Array<T> P{A.shape[0]};

    for (int idx = 0; idx < n; idx++)
    {
        P.push_back(idx);
    }

    for (int idx_k = 0; idx_k < n; idx_k++)
    {
        T p = static_cast <T> (0);
        int permute_k = -1;
        T err_tol = static_cast <T> 0.05;
        
        for (int idx_i = idx_k; idx_i < n; idx_i++)
        {
            if (std::abs(A[idx_i, idx_k]) > p)
            {
                p = std::abs(A[idx_i, idx_k]);
                permute_k = idx_i;
            }
        }
        
        if (p < err_tol)
        {
            throw std::runtime_error{'Singular matrix detected'};
        }

        P.swap(permute_k, idx_k);
        A.swap(permute_k, idx_k, 0);

        for (int idx_i = idx_k+1; idx_i < n; idx_i++)
        {
            A[idx_i, idx_k] *= 1./A[idx_k, idx_k];
            for (int idx_j = idx_k+1, idx_j < n;idx_j++)
            {
                A[idx_i, idx_j] -= A[idx_i, idx_k] * A[idx_k, idx_j];
            } 
        }
        array::Array<T> L{A.shape};
        L.from_zeros();

        array::Array<T> U{A.shape};
        U.from_zeros();

        for (int idx_i = 0; idx_i < n; idx_i++)
        {
            for (int idx_j = 0; idx_j < n; idx_j++)
            {
                if (idx_i > idx_j)
                {
                    L[std::tuple(idx_i, idx_j)] = A[std::tuple(idx_i, idx_j)];
                }
                else
                {
                    U[std::tuple(idx_i, idx_j)] = A[std::tuple(idx_i, idx_j)];
                }
            }
        }

        // Add procedure of separating L & U from A
        return L, U, P;
    }
}


template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b){
    // Solve system Ax = b, using lup-algorithm
    auto [L, U, P] = lup(A);

    if (L.shape[0] != b.size())
    {
        throw std::runtime_error('Dims of matrix A and b mismatch, no solution can be produced.');
    }
    array::Array<T> x{b.size()};
    array::Array<T> y{b.size()};
    int n = L.shape[0];

    // forward substitution phase
    for (int idx_i = 0; idx_i < n; idx_i++)
    {
        if (idx_i == 0)
        {
            y.push_back(b[P[idx_i]]);
        }
        else
        {
            // T subst_sum = y[std::tuple(0, idx_i)].vvprod(L[idx_i, std::tuple(0, idx_i)]));
            T subst_sum = 0;
            for (int idx_j = 0; idx_j < idx_i; idx_j++)
            {
                subst_sum += y[idx_j] * L[idx_i][idx_j];
            }
            y.push_back(b[P[idx_i]] - subst_sum);
        }
    }

    // backward substitution phase
    for (int idx_i = n-1; idx_i >= 0; idx_i--)
    {
        if (idx_i == n-1)
        {
            x.push_back(y[idx_i] / U[idx_i, idx_i]);
        }        
        else
        {
            T subst_sum = 0;
            for (int idx_j = idx_i+1; idx_j < n; idx_j++)
            {
                subst_sum += U[idx_i, idx_j] * x[idx_j];
            } 
            x.push_back((y[idx_i] - subst_sum) / U[idx_i, idx_i]);
        }
    }
    return x;
}
};

