#include <iostream>
#include <functional>
#include <math.h>
#include <complex>
#include <typeinfo>

#include "array/array.hpp"
#include "../tester.hpp"

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif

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

template <typename T>
void runArrayTest(T eps = T(1E-7))
{
    Array<T> z_int_10 = zeros<T>(10);
    Array<T> z_vector_10 = zeros<T>({10});
    TEST_ASSERT(is_close(z_int_10, z_vector_10, eps));
    
    std::cout << "first part executed!\n";

    Array<T> o_int_10 = ones<T>(10);
    Array<T> o_vector_10 = ones<T>({10});
    for (auto const& elem: o_int_10)
        std::cout << elem << ' ';
    std::cout << '\n';

    for (auto const& elem: o_vector_10)
        std::cout << elem << ' ';
    std::cout << '\n';

    TEST_ASSERT(is_close(o_int_10, o_vector_10, eps));
    
    std::cout << o_int_10.sum() << '\n';    
    std::cout << std::abs(o_int_10.sum() - static_cast<T>(10.)) << ' ' << std::abs(static_cast<T>(1E-7)) << '\n';
    TEST_ASSERT(std::abs(o_int_10.sum() - static_cast<T>(10.)) < std::abs(static_cast<T>(1E-7)));

    std::cout << "second part executed!\n";

    Array<T> z_like_o = zeros_like<T>(o_int_10);
    Array<T> o_like_z = ones_like<T>(z_int_10);
    for (auto const& elem: z_like_o)
        std::cout << elem << ' ';
    std::cout << '\n';

    Array<T> oned_z = z_like_o + static_cast<T> (1.);
    Array<T> zeroed_o = o_like_z - static_cast<T> (1.);
    for (auto const& elem: z_like_o)
        std::cout << elem << ' ';
    std::cout << '\n';
    
    TEST_ASSERT(is_close(z_like_o, zeroed_o, eps));
    TEST_ASSERT(is_close(o_like_z * z_like_o, z_like_o, eps))

    std::cout << "third part executed!\n";

    Array<T> exemp_t = linspace<T>(static_cast<T> (0.), static_cast<T> (10.), 101);
    Array<T> sliced_t_1 = exemp_t.get_slice({1, exemp_t.size() - 1, 1});
    Array<T> sliced_t_2 = exemp_t.get_slice({1, -1, 1});

    // TEST_ASSERT((sliced_t_1.size() + 2) == exemp_t.size());
    std::cout << "Slices: " << exemp_t.size() << ' ' << sliced_t_1.size() << ' ' << sliced_t_2.size() << '\n'; 
    TEST_ASSERT((sliced_t_1.size() + 2) == exemp_t.size() && sliced_t_1.size() == sliced_t_2.size() && 
                (std::abs(sliced_t_1.at(0) - exemp_t.at(1)) < std::abs(T(1E-7))))

    Array<T> pow_t_1 = exemp_t.power(2);
    Array<T> pow_t_2 = exemp_t * exemp_t;
    std::cout << "Powers: ";
    for (unsigned long idx = 0; idx < pow_t_1.size(); idx++)
        std::cout << pow_t_1.at(idx) << ' ' << pow_t_2.at(idx) << ' ' << std::abs(pow_t_1.at(idx) - pow_t_2.at(idx)) << " | ";
    std::cout << '\n';

    TEST_ASSERT(is_close(pow_t_1, pow_t_2, eps));

    Array<T> exemp_sin = exemp_t.apply([](T arg){return std::sin(arg);});
    Array<T> exemp_cos = exemp_t.apply([](T arg){return std::cos(arg);});
    Array<T> exemp_2t = exemp_t * static_cast<T> (2.);
    TEST_ASSERT(is_close(exemp_t * static_cast<T> (2.), exemp_2t, eps));

    Array<T> exemp_sin_2t = exemp_2t.apply([](T arg){return std::sin(arg);});
    Array<T> intermediate = static_cast<T> (2.) * exemp_sin * exemp_cos;
    TEST_ASSERT(is_close(exemp_sin_2t, intermediate, eps));

    Array<T> exemp_t_swapped = exemp_t;
    exemp_t_swapped.swap(0, 1, 0);
    TEST_ASSERT((exemp_t_swapped.at(0) == exemp_t.at(1)) && (exemp_t_swapped.at(1) == exemp_t.at(0)));
}

template <typename T>
void typeConversions() // T eps = T(1E-7)
{
    Array<T> arr = linspace<T>(static_cast<T> (0.), static_cast<T> (10.), 101);
    Array<T> arr_same = matchTypes<T, T>(arr);
    Array<std::complex<T>> arr_complex = matchTypes<std::complex<T>, T>(arr); 

    TEST_ASSERT(typeid(arr_complex.at(0)) != typeid(arr.at(0)));
    
    std::function<std::complex<T>(std::complex<T>)>
        complex_testfunc = std::function<std::complex<T>(std::complex<T>)>([](std::complex<T> arg)
                                                                           {return std::exp(std::complex<T>(0., 1.) * arg);});

    std::function<std::complex<T>(T)>
        testfunc = std::function<std::complex<T>(T)>([complex_testfunc](T arg)
                                                     {return complex_testfunc(std::complex<T>(arg));});

    Array<std::complex<T>> applied_from_T = apply<std::complex<T>, T>(arr, testfunc);
    Array<std::complex<T>> applied_from_complex = arr_complex.apply(complex_testfunc);

    TEST_ASSERT(is_close(applied_from_T, applied_from_complex) && (applied_from_T.size() == arr.size()));

    Array<T> test_grid = linspace<T>(static_cast<T>(0.), static_cast<T>(10.), std::pow(2, 7));

    std::function<std::complex<T>(T)> sine([](T arg){return std::complex<T>(std::sin(arg));});
    Array<std::complex<T>> applied_from_T_sine = apply<std::complex<T>, T>(test_grid, sine);    

    Array<std::complex<T>> test_sine = apply<std::complex<T>, T>(test_grid, sine); // std::complex<T>
    TEST_ASSERT(std::abs(test_sine.at(0)) < static_cast <T> (1E-6));
}

void testArrayMult()
{
    typedef complexd T;

    std::vector<luint> vec_like_arr_shape = {1, 5};
    Array<T> ones_arr = ones<T>(vec_like_arr_shape);
    Array<T> vals_arr = full_like(ones_arr, T(3.));

    T vvprod = ones_arr.vvprod(vals_arr);
    std::cout << "vvprod result = " << vvprod << '\n';
    TEST_ASSERT(std::abs(vvprod) < std::abs( static_cast <T> (1E-6 + 5. * 3.)));
    
    Array<T> A({3, 3});
    A.at({0, 0}) = T(0); A.at({0, 1}) = T(1); A.at({0, 2}) = T(2);
    A.at({1, 0}) = T(3); A.at({1, 1}) = T(4); A.at({1, 2}) = T(5);
    A.at({2, 0}) = T(6); A.at({2, 1}) = T(7); A.at({2, 2}) = T(8);

    Array<T> B = ones_like(A);

    Array<T> C = A.mmprod(B);
    std::cout << C.at({0, 0}) << ' ' << C.at({0, 1})  << ' ' << C.at({0, 2}) << '\n';
    std::cout << C.at({1, 0}) << ' ' << C.at({1, 1})  << ' ' << C.at({1, 2}) << '\n';
    std::cout << C.at({2, 0}) << ' ' << C.at({2, 1})  << ' ' << C.at({2, 2}) << '\n';

    C = A.mmprod(B, true);
    std::cout << C.at({0, 0}) << ' ' << C.at({0, 1})  << ' ' << C.at({0, 2}) << '\n';
    std::cout << C.at({1, 0}) << ' ' << C.at({1, 1})  << ' ' << C.at({1, 2}) << '\n';
    std::cout << C.at({2, 0}) << ' ' << C.at({2, 1})  << ' ' << C.at({2, 2}) << '\n';

    Array<T> section = A.get_slice(std::make_tuple(0, 3, 1), std::make_tuple(1, 2, 1));
    std::cout << "Shape of the section is " << section.shape.at(0) << ' ' << section.shape.at(1) << '\n';
    section.numpyOutput(); // std::ostream& stream = 
    // UNUSED(stream);
}

int main()
{
    std::cout << "Float:\n";    
    runArrayTest <float> ();
    typeConversions <float> ();

    std::cout << "Double:\n";
    runArrayTest <double> ();
    typeConversions <double> ();

    std::cout << "Long double:\n";
    runArrayTest <long double> ();
    typeConversions <long double> ();

    std::cout << "Complex:\n";
    runArrayTest <complexf> (complexf(1E-5));
    runArrayTest <complexd> (complexd(1E-6));
    runArrayTest <complexdd> (complexdd(1E-7));

    testArrayMult();
    return 0;
}