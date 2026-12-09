#include <vector>
#include <map>
#include <string>
#include <tuple>
#include <stdexcept>
#include <math.h>
#include <iostream>

#include "types.hpp"

#include "array/array.hpp"
#include "array/linalg.hpp"

#include "array/precond.hpp"


namespace gallite::precond{

using namespace gallite::types;

template <typename T>
T norm(const array::Array<T>& A, int ord){
    T val = static_cast <T> (0.0);
    T tempval;

    switch (ord)
    {
    case 1:
        // throw std::runtime_error("1 Norm not implemented yet");
        for (const T& a : A){
            val += std::abs(a);
        }
        break;

    case 2:
        for (const T& a : A){
            val += std::pow(std::abs(a), T(2));
        }
        val = std::sqrt(val);
        break;
    
    case -1: // "-1" for infinity norm
        // val = A.max();        
        for (const T& a : A){
            tempval = std::abs(a);
            if (std::abs(tempval) > std::abs(val))
                val = tempval;
        }

        break;

    default:
        throw std::runtime_error("N != 2 - Norm not implemented yet");
        break;
    }

    return val;
}

template <typename T>
bool assertDiagonality(const array::Array<T>& arg, const T eps)
{
    const auto eps_ = std::abs(eps); 
    if (arg.ndim != 2)
        throw std::runtime_error("Only 2D arrays shall be checked, if they are diagonal, or not.");

    if (arg.shape.at(0) != arg.shape.at(1))
        throw std::runtime_error("Only square matrices are to be considered as diagonal.");

    const luint size(arg.shape.at(0));
    bool diagonal(true);
    for (luint i = 0; i < size; i++)
    {
        for (luint j = 0; j < size; j++)
        {
            if (i == j)
                continue;
            
            if (std::abs(arg.at({i, j})) > eps_)
                diagonal = false;
        }
    }
    return diagonal;
}

template <typename T>
array::Array<T> inverseDiagMatrix(const array::Array<T>& arg)
{
    if (!assertDiagonality(arg))
        throw std::runtime_error("Trying to inverse non-diagonal matrix with inverseDiagMatrix function.");

    array::Array<T> result = array::zeros_like(arg);

    for (luint i = 0; i < arg.shape.at(0); i++)
        result.at({i, i}) = T(1.) / arg.at({i, i});

    return result;
}

template <typename T>
std::tuple<array::Array<T>, array::Array<T>, array::Array<T>> precondMatrix(const array::Array<T>& arg, 
                                                                            const uint iter_max, const T eps)
{
    // Implement non-square matrix logic:
    //
    // Non-square matrix bugs in precondMatrix
    // Location: src/array/precond.cpp:113-114, 131, 141
    //
    // Issues:
    // D_R and D_C are allocated with zeros_like(arg) ($M \times N$) instead of $M \times M$ 
    // and $N \times N$ (contradicting D_1 = eye(shape[0]) and D_2 = eye(shape[1])).
    // Line 131 slices {0, res.shape.at(0), 1} for columns instead of res.shape.at(1).
    // Line 141 loops over D_1.shape.at(1) instead of D_2.shape.at(0) (or res.shape.at(1)).
    // Never checks arg.ndim == 2.
    //
    // Fix: Represent D_R and D_C as 1D vectors of lengths arg.shape[0] and arg.shape[1], and validate arg.ndim == 2.

    if (arg.ndim != 2)
        throw std::runtime_error("Preconditioner is implemented only for square matrices.");

    array::Array<T> D_R = array::zeros_like(arg);
    array::Array<T> D_C = array::zeros_like(arg);
    
    array::Array<T> D_1 = array::eye<T>(arg.shape.at(0));
    array::Array<T> res = arg;
    array::Array<T> D_2 = array::eye<T>(arg.shape.at(1));
    
    array::Array<T> slice;

    T norm_r, rval, max_rval, cval, max_cval; 


    for (uint iter = 0; iter < iter_max; iter++)
    {
        max_rval = T(0); max_cval = T(0);
        // setting D_R
        for (luint i = 0; i < D_1.shape.at(0); i++)
        {
            slice = res.get_slice({i, i+1, 1}, {0, res.shape.at(0), 1});
            norm_r = norm(slice, -1);  // -1
            rval = std::abs(T(1) - norm_r);
            if (std::abs(rval) > std::abs(max_rval))
                max_rval = rval;

            D_R.at({i, i}) = std::sqrt(norm_r);
        }

        // setting D_C
        for (luint i = 0; i < D_1.shape.at(1); i++)
        {
            slice = res.get_slice({0, res.shape.at(0), 1}, {i, i+1, 1});
            norm_r = norm(slice, -1); // -1
            cval = std::abs(T(1) - norm_r);
            if (std::abs(cval) > std::abs(max_cval))
                max_cval = cval;            

            D_C.at({i, i}) = std::sqrt(norm_r);
        }

        std::cout << "max_rval " << max_rval  << ' ' << D_R.max() << ", max_cval " << max_cval << ' ' << D_C.max() << '\n';
        if (std::abs(max_rval) < std::abs(eps) && std::abs(max_cval) < std::abs(eps))
            break;

        // std::cout << "Before inversal:\n";
        // D_R.numpyOutput();
        D_R = inverseDiagMatrix(D_R);
        // std::cout << "After inversal:\n";
        // D_R.numpyOutput();

        D_C = inverseDiagMatrix(D_C);


        
        // D_R.numpyOutput();
        res = D_R.mmprod(res); res = res.mmprod(D_C);
        // std::cout << "res: \n";
        // res.numpyOutput();

        D_1 = D_1.mmprod(D_R); D_2 = D_2.mmprod(D_C);
    }

    return std::make_tuple(D_1, res, D_2);
}

// Explicit instantations

// norm templates  

template float norm<float>(const array::Array<float>& A, int ord);

template double norm<double>(const array::Array<double>& A, int ord);

template long double norm<long double>(const array::Array<long double>& A, int ord);

template complexf norm<complexf>(const array::Array<complexf>& A, int ord);

template complexd norm<complexd>(const array::Array<complexd>& A, int ord);

template complexdd norm<complexdd>(const array::Array<complexdd>& A, int ord);

// assertDiagonality

template bool assertDiagonality(const array::Array<float>& arg, const float eps);

template bool assertDiagonality(const array::Array<double>& arg, const double eps);

template bool assertDiagonality(const array::Array<long double>& arg, const long double eps);

template bool assertDiagonality(const array::Array<complexf>& arg, const complexf eps);

template bool assertDiagonality(const array::Array<complexd>& arg, const complexd eps);

template bool assertDiagonality(const array::Array<complexdd>& arg, const complexdd eps);

// inverseDiagMatrix

template array::Array<float> inverseDiagMatrix(const array::Array<float>& arg);

template array::Array<double> inverseDiagMatrix(const array::Array<double>& arg);

template array::Array<long double> inverseDiagMatrix(const array::Array<long double>& arg);

template array::Array<complexf> inverseDiagMatrix(const array::Array<complexf>& arg);

template array::Array<complexd> inverseDiagMatrix(const array::Array<complexd>& arg);

template array::Array<complexdd> inverseDiagMatrix(const array::Array<complexdd>& arg);

// precondMatrix

template std::tuple<array::Array<float>, array::Array<float>, array::Array<float>>
     precondMatrix(const array::Array<float>& arg, const uint iter_max, const float eps);

template std::tuple<array::Array<double>, array::Array<double>, array::Array<double>>
     precondMatrix(const array::Array<double>& arg, const uint iter_max, const double eps);

template std::tuple<array::Array<long double>, array::Array<long double>, array::Array<long double>>
     precondMatrix(const array::Array<long double>& arg, const uint iter_max, const long double eps);

template std::tuple<array::Array<complexf>, array::Array<complexf>, array::Array<complexf>>
     precondMatrix(const array::Array<complexf>& arg, const uint iter_max, const complexf eps);

template std::tuple<array::Array<complexd>, array::Array<complexd>, array::Array<complexd>>
     precondMatrix(const array::Array<complexd>& arg, const uint iter_max, const complexd eps);

template std::tuple<array::Array<complexdd>, array::Array<complexdd>, array::Array<complexdd>>
     precondMatrix(const array::Array<complexdd>& arg, const uint iter_max, const complexdd eps);          

// 

}
