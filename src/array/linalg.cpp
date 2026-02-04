#include <vector>
#include <map>
#include <string>
#include <tuple>
#include <stdexcept>
#include <math.h>
#include <iostream>

// #include <quadmath.h>
// typedef __float128 quad;

#include "array/array.hpp"
#include "array/linalg.hpp"

typedef long unsigned int luint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

namespace gallite::linalg{

linalg_exception::linalg_exception(const std::string& msg)
    : std::runtime_error(msg)
{}

linalg_exception::~linalg_exception() throw() {}

const char* linalg_exception::what() const throw()
{
    return msg_.c_str();
}

// Possibly, delegate unoptimized logic into a separate function

// __attribute__((optimize("O0")))
// Implement LUP with full pivoting
#pragma GCC push_options
#pragma GCC optimize ("O0")
template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<luint>> lup(array::Array<T>& A, bool det_check){
    luint n = A.shape[0];
    int permute_pow = 1;
    array::Array<luint> P = array::Array<luint>(n);

    array::Array<T> A_copy;
    A_copy = A;

    for (luint idx = 0; idx < n; idx++)
    {
        P.at(idx) = idx;
    }
    T err_tol = static_cast <T> (1E-12);    

    array::Array<T> corr = array::zeros_like(A);

    // std::cout << "------------------------ A ------------------------\n";
    // A.numpy_output();
    // std::cout << "------------------------ A ------------------------\n";

    // if constexpr(std::is_same_v<T, float>)
    //     std::cout << "Decomposing matrix of float";
    // if constexpr(std::is_same_v<T, double>)
    //     std::cout << "Decomposing matrix of double";    
    // if constexpr(std::is_same_v<T, long double>)
    //     std::cout << "Decomposing matrix of long double";                    
    // else if constexpr(std::is_same_v<T, complexf>)
    //     std::cout << "Decomposing matrix of std::complex<float>";
    // else if constexpr(std::is_same_v<T, complexd>)
    //     std::cout << "Decomposing matrix of std::complex<double>";
    // else if constexpr(std::is_same_v<T, complexdd>)
    //     std::cout << "Decomposing matrix of std::complex<long double>";

    auto err_tol_val = std::abs(err_tol);
    for (luint idx_k = 0; idx_k < n; idx_k++)
    {
        T p(0.);
        lint permute_k = -1;
        
        for (luint idx_i = idx_k; idx_i < n; idx_i++)
        {
            if (std::abs(A.at({idx_i, idx_k})) > std::abs(p))
            {
                p = A.at({idx_i, idx_k});
                permute_k = static_cast<lint>(idx_i);
            }
        }
        
        if (std::abs(p) < err_tol_val)
        {
            std::cout << "Singular matrix: p = " << p << " at " << idx_k << " less than tolearble error.\n";
            throw linalg_exception{"Singular matrix detected"};
        }

        if (permute_k >= 0)
        {
            permute_pow *= -1;

            P.swap(permute_k, idx_k, 0);
            A.swap(permute_k, idx_k, 0);
        }
        else
        {
            throw std::runtime_error("permute_k somehow is less, than 0");
        }

        for (luint idx_i = idx_k+1; idx_i < n; idx_i++)
        {
            // A.at({idx_i, idx_k}) *= static_cast<T> (1.)/A.at({idx_k, idx_k});
            // std::cout << "Dividing " << A.at({idx_i, idx_k});
            A.at({idx_i, idx_k}) = A.at({idx_i, idx_k}) / A.at({idx_k, idx_k});
            // std::cout << " by " <<  A.at({idx_k, idx_k}) << " got " << A.at({idx_i, idx_k}) << '\n';

            for (luint idx_j = idx_k+1; idx_j < n; idx_j++)
            {
                T y = - A.at({idx_i, idx_k}) * A.at({idx_k, idx_j}) - corr.at({idx_i, idx_j});
                T t = A.at({idx_i, idx_j}) + y;
                T z = t - A.at({idx_i, idx_j}); // Validate

                corr.at({idx_i, idx_j}) = z - y;
                // std::cout << z - y << ' ';
                A.at({idx_i, idx_j}) = t;

                // Introduce matrix of corrections and sums, examine inverse LU factorization
                // A.at({idx_i, idx_j}) -= A.at({idx_i, idx_k}) * A.at({idx_k, idx_j});
            } 
        }
    }
    // std::cout << '\n';

    array::Array<T> L = eye_like(A);

    array::Array<T> U = zeros_like(A);

    for (luint idx_i = 0; idx_i < n; idx_i++)
    {
        // #pragma omp parallel for // pragma
        for (luint idx_j = 0; idx_j < n; idx_j++)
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

    if (det_check)
    {
        T det(permute_pow);
        for (luint idx_i = 0; idx_i < n; idx_i++)
            det *= U.at({idx_i, idx_i});

        // if (std::abs(det) < std::abs(T(1e-4)))
            // std::cout << "In LUP decompoition, input matrix has det(A) = " << det << '\n';
    }


    array::Array<T> P_full = array::zeros_like(A);
    for (luint i = 0; i < P.size(); i++)
        P_full.at({i, P.at(i)}) = T(1.);

    array::Array<T> temp = P_full.mmprod(L, true);
    temp = temp.mmprod(U);
    // std::cout << "A_copy.at({0, 0})" << A_copy.at({0, 0}) << " and rec. " << temp.at({0, 0}) << '\n';

    temp = A_copy - temp;
    long double max_err(0.); //, correction(0.);

    for (luint i = 0; i < temp.shape.at(0); i++)
        for (luint j = 0; j < temp.shape.at(1); j++)
        {
            // T y = T(std::abs(temp.at({i, j}))) / (A_copy.at({i, j}) + T(1E-9)); // - correction;
            // // T t = avg_err + y;
            // // T z = t - avg_err;
            // // correction = z - y;
            // avg_err = t;
            T local_error = temp.at({i, j});

            if constexpr(std::is_same_v<T, complexf> || std::is_same_v<T, complexd> || std::is_same_v<T, complexdd>)
            {
                if (max_err < static_cast<long double>(std::abs(local_error)))
                    max_err = static_cast<long double>(std::abs(local_error));
            }
            else
            {
                if (max_err < static_cast<long double>(std::abs(local_error)))
                    max_err = static_cast<long double>(std::abs(local_error));
            }
            // (T(std::abs(temp.at({i, j}))))
        }
    
    std::cout << "Reconstructed A with max error: " << max_err << '\n'; // avg_err / T(temp.size())

    // std::cout << "after decomposition L: \n";
    // L.numpy_output();

    // std::cout << "after decomposition U: \n";
    // U.numpy_output();

    // std::cout << "after decomposition P: \n";
    // P_full.numpy_output();

    // std::cout << "Just to double-check: P_flattened \n";
    // P.numpy_output();

    return std::make_tuple(L, U, P);
}
#pragma GCC pop_options


template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> diagScaling(array::Array<T>& A, array::Array<T>& b)
{
    /// Returning values and in-place modification just in case,,,
    std::function<T(T)> sqrt = [](T input){return std::sqrt(input);};
    std::function<T(T)> abs  = [](T input){return std::abs(input);};

    array::Array<T> D = array::diag<T>(A);
    D = D.apply(abs).apply(sqrt);
    D = T(1.0) / D + T(1e-15);
    D = array::diag(D);

    A = (D.mmprod(A)).mmprod(D);
    b = array::mvprod(D, b);
    return std::make_tuple(A, b, D);
}

// template <typename T>
// std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> rcRuizScaling(const array::Array<T>& A, const array::Array<T>& b)
// {

// }

// array::Array<luint> formPMatrix(array::Array<luint> p)
// {
//     std::vector<luint> shape = {p.size(), p.size()};
//     array::Array<luint> result = array::zeros<luint>(shape);

//     for (luint idx = 0; idx < shape.at(0); idx++)
//         result.at({idx, p.at(idx)}) = 1;
    
//     return result;
// }

template <typename T>
array::Array<T> solve(array::Array<T> A, array::Array<T> b){
    // Solve system Ax = b, using lup-algorithm

    array::Array<T> D;
    std::tie(A, b, D) = diagScaling<T>(A, b);
    auto [L, U, P] = lup<T>(A);

    if (L.shape[0] != b.size())
    {
        throw linalg_exception("Dims of matrix A and b mismatch, no solution can be produced.");
    }

    luint n = L.shape[0];
    array::Array<T> x{n};
    array::Array<T> y{n};

    // forward substitution phase
    for (luint idx_i = 0; idx_i < n; idx_i++)
    {
        if (idx_i == 0)
        {
            y.at(idx_i) = b.at(P.at(idx_i)); // [idx_i] Ugly!
        }
        else
        {
            T subst_sum(0);
            luint idx_j;

            // #pragma omp parallel for reduction(+ : subst_sum)// pragma private(idx_j) public(y, L, idx_i)
            // #pragma pragma omp for reduction(+ : subst_sum)                       
            for (idx_j = 0; idx_j < idx_i; idx_j++)
            {
                subst_sum += y.at(idx_j) * L.at({idx_i, idx_j});
            }
            y.at(idx_i) = b.at(P.at(idx_i)) - subst_sum; // Ugly!
        }
    }

    // backward substitution phase
    for (luint idx_i = n-1; idx_i != static_cast<long unsigned>(-1); idx_i--)
    {
         if (idx_i == n-1)
        {
            x.at(idx_i) = y.at(idx_i) / U.at({idx_i, idx_i});
        }        
        else
        {
            T subst_sum(0.);

            #pragma omp parallel
            {
                T subst_part(0.); 
                #pragma omp for
                for (luint idx_j = idx_i+1; idx_j < n; idx_j++)
                {
                    subst_part += U.at({idx_i, idx_j}) * x.at(idx_j);
                } 

                #pragma omp critical
                {
                    subst_sum += subst_part;
                }
            }
            x.at(idx_i) = (y.at(idx_i) - subst_sum) / U.at({idx_i, idx_i});

        }
    }
    // std::cout << "Reached mvprod\n";
    return array::mvprod(D, x);
}

// template <typename T>
// array::Array<T> (array::Array<T> u, array::Array<T> v)

template <typename T>
array::Array<T> projection(const array::Array<T>& u, const array::Array<T>& v, const bool rows)
{
    if (rows)
    {
        if (u.shape.at(0) != 1 || v.shape.at(0) != 1)
            throw std::runtime_error("Inputs to projection must be vectors, passed as 2D-arrays with 2nd unsqueezed dimension.");     
    }
    else
    {
        if (u.shape.at(1) != 1 || v.shape.at(1) != 1)
            throw std::runtime_error("Inputs to projection must be vectors, passed as 2D-arrays with 2nd unsqueezed dimension.");        
    }

    
    array::Array<T> res = u;
    T vuprod = v.vvprod(u); T uuprod = u.vvprod(u);

    res = (vuprod / uuprod) * res;
    return res;
}


template <typename T>
std::pair<int, array::Array<T>> GramSchmidtOrtho(const array::Array<T>& input, const bool rows)
{
    // Add linear independence check if neccessary

    if (input.ndim != 2)
        throw std::runtime_error("Only 2D-arrays, aka matrices, can be orthogonalized.");

    if (input.shape.at(0) != input.shape.at(1))
        throw std::runtime_error("Only square matrices, can be orthogonalized.");

    array::Array<T> result, orthogonalized;
    result = input;

    if (rows)
    {
        for (luint i = 0; i < result.shape.at(0); i++)
        {
            
            orthogonalized = input.get_slice(std::make_tuple(i, i+1, 1),
                                             std::make_tuple(0, result.shape.at(1), 1));

            for (luint j = 0; j < i; j++)
            {
                array::Array<T> proj = projection(result.get_slice(std::make_tuple(j, j+1, 1),
                                                                   std::make_tuple(0, result.shape.at(1), 1)),
                                                  orthogonalized, rows);

                orthogonalized = orthogonalized - proj;
            }
            T norm_val = std::sqrt(orthogonalized.vvprod(orthogonalized));

            orthogonalized = (T(1.) / norm_val) * orthogonalized;

            result.set_slice(std::make_tuple(i, i+1, 1),
                             std::make_tuple(0, result.shape.at(1), 1),
                             orthogonalized);
        }
        return std::make_pair(1, result);
    }
    else
    {
        for (luint i = 0; i < result.shape.at(1); i++)
        {
            
            orthogonalized = input.get_slice(std::make_tuple(0, result.shape.at(1), 1),
                                             std::make_tuple(i, i+1, 1));

            for (luint j = 0; j < i; j++)
            {
                array::Array<T> proj = projection(result.get_slice(std::make_tuple(0, result.shape.at(1), 1),
                                                                   std::make_tuple(j, j+1, 1)),
                                                  orthogonalized, rows);

                orthogonalized = orthogonalized - proj;
            }
            T norm_val = std::sqrt(orthogonalized.vvprod(orthogonalized));

            orthogonalized = (T(1.) / norm_val) * orthogonalized;
            result.set_slice(std::make_tuple(0, result.shape.at(1), 1), 
                            std::make_tuple(i, i+1, 1),
                            orthogonalized);
        }
        return std::make_pair(1, result);
    }
}

// Explicit instantiation for functions

// LUP decomposition templates

template std::tuple<array::Array<float>, array::Array<float>, array::Array<luint>>
    lup<float>(array::Array<float>& A, bool det_check);

template std::tuple<array::Array<double>, array::Array<double>, array::Array<luint>>
    lup<double>(array::Array<double>& A, bool det_check);

template std::tuple<array::Array<long double>, array::Array<long double>, array::Array<luint>>
    lup<long double>(array::Array<long double>& A, bool det_check);

template std::tuple<array::Array<complexf>, array::Array<complexf>, array::Array<luint>>
    lup<complexf>(array::Array<complexf>& A, bool det_check);

template std::tuple<array::Array<complexd>, array::Array<complexd>, array::Array<luint>>
    lup<complexd>(array::Array<complexd>& A, bool det_check);

template std::tuple<array::Array<complexdd>, array::Array<complexdd>, array::Array<luint>>
    lup<complexdd>(array::Array<complexdd>& A, bool det_check);

//

template std::tuple<array::Array<float>, array::Array<float>, array::Array<float>>
    diagScaling(array::Array<float>& A, array::Array<float>& b);

template std::tuple<array::Array<double>, array::Array<double>, array::Array<double>>
    diagScaling(array::Array<double>& A, array::Array<double>& b);

template std::tuple<array::Array<long double>, array::Array<long double>, array::Array<long double>>
    diagScaling(array::Array<long double>& A, array::Array<long double>& b);

template std::tuple<array::Array<complexf>, array::Array<complexf>, array::Array<complexf>>
    diagScaling(array::Array<complexf>& A, array::Array<complexf>& b);

template std::tuple<array::Array<complexd>, array::Array<complexd>, array::Array<complexd>> 
    diagScaling(array::Array<complexd>& A, array::Array<complexd>& b);

template std::tuple<array::Array<complexdd>, array::Array<complexdd>, array::Array<complexdd>>
    diagScaling(array::Array<complexdd>& A, array::Array<complexdd>& b);


// system of linear equations solve template

template array::Array<float> solve(array::Array<float> A, array::Array<float> b);

template array::Array<double> solve(array::Array<double> A, array::Array<double> b);

template array::Array<long double> solve(array::Array<long double> A, array::Array<long double> b);

template array::Array<complexf> solve<complexf>(array::Array<complexf> A, array::Array<complexf> b);

template array::Array<complexd> solve<complexd>(array::Array<complexd> A, array::Array<complexd> b);

template array::Array<complexdd> solve<complexdd>(array::Array<complexdd> A, array::Array<complexdd> b);

// simple projection

template array::Array<float> projection(const array::Array<float>& u, const array::Array<float>& v, const bool rows);

template array::Array<double> projection(const array::Array<double>& u, const array::Array<double>& v, const bool rows);

template array::Array<long double> projection(const array::Array<long double>& u, const array::Array<long double>& v, const bool rows);

template array::Array<complexf> projection(const array::Array<complexf>& u, const array::Array<complexf>& v, const bool rows);

template array::Array<complexd> projection(const array::Array<complexd>& u, const array::Array<complexd>& v, const bool rows);

template array::Array<complexdd> projection(const array::Array<complexdd>& u, const array::Array<complexdd>& v, const bool rows);

// Gram-Schmidt orthogonalization

template std::pair<int, array::Array<float>> GramSchmidtOrtho(const array::Array<float>& input, const bool rows);

template std::pair<int, array::Array<double>> GramSchmidtOrtho(const array::Array<double>& input, const bool rows);

template std::pair<int, array::Array<long double>> GramSchmidtOrtho(const array::Array<long double>& input, const bool rows);

template std::pair<int, array::Array<complexf>> GramSchmidtOrtho(const array::Array<complexf>& input, const bool rows);

template std::pair<int, array::Array<complexd>> GramSchmidtOrtho(const array::Array<complexd>& input, const bool rows);

template std::pair<int, array::Array<complexdd>> GramSchmidtOrtho(const array::Array<complexdd>& input, const bool rows);

}; // namespace gallite::linalg