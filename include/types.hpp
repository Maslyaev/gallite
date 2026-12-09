#pragma once

#include <complex>
#include <tuple>


#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

#ifndef PARAMREF
#define PARAMREF(T) std::vector<std::reference_wrapper<T>>
#endif

#ifndef DEFFUNC
#define DEFFUNC(T) function<T(T)>
#endif


namespace gallite::types
{

typedef unsigned int uint;
typedef long int lint;
typedef long unsigned int luint;

typedef long double ldouble;
typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

typedef std::tuple<lint, lint> index2d; // aka uindex2d

typedef std::tuple<lint, lint, lint> slice_1D;
typedef std::tuple<std::tuple<lint, lint, lint>, std::tuple<lint, lint, lint>> slice_2D;    

template <typename T> struct real_type { using type = T; };
template <typename T> struct real_type<std::complex<T>> { using type = T; };
template <typename T> using real_type_t = typename real_type<T>::type;

}