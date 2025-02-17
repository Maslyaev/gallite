#include <iostream>
#include <functional>
#include <math.h>
#include <complex>

#include "gallite.hpp"
#include "tester.hpp"

using namespace gallite::interface;


template <typename T>
void execute()
{
    Dummy zul("Dazdingo");
    zul.push_back('!');
    zul.print();
    TEST_ASSERT(true);
    // std::cout << "Running test of array structures" << '\n';
    // Array<T> z_int_10 = zeros<T>(10);
    // Array<T> z_vector_10 = zeros<T>({10});
    // TEST_ASSERT(z_int_10 == z_vector_10);
    
    // Array<T> o_int_10 = ones<T>(10);
    // Array<T> o_vector_10 = ones<T>({10});
    // TEST_ASSERT(o_int_10 == o_vector_10);

    // Array<T> z_like_o = zeros_like(o_int_10);
    // Array<T> o_like_z = ones_like<T>(z_int_10);
    // Array<T> oned_z = z_like_o + static_cast<T> (1.);
    // Array<T> zeroed_o = o_like_z - static_cast<T> (1.);
    // TEST_ASSERT(z_like_o == zeroed_o);
    // TEST_ASSERT(o_like_z * z_like_o == z_like_o)
    // TEST_ASSERT(o_like_z == zeroed_o)

    // Array<T> exemp_t = linspace<T>(static_cast<T> (0.), static_cast<T> (10.), 101);
    // Array<T> exemp_sin = exemp_t.apply([](T arg){return std::sin(arg);});
    // Array<T> exemp_cos = exemp_t.apply([](T arg){return std::cos(arg);});
    // Array<T> exemp_sin_2t = (exemp_t * static_cast<T> (2.)).apply([](T arg){return std::sin(arg);});
    // Array<T> intermediate = static_cast<T> (2.) * exemp_sin * exemp_cos;
    // TEST_ASSERT(exemp_sin_2t == intermediate);

    // Array<T> exemp_t_swapped = exemp_t;
    // exemp_t_swapped.swap(0, 1, 0);
    // TEST_ASSERT(exemp_t_swapped.at(0) == exemp_t.at(1) && exemp_t_swapped.at(1) == exemp_t.at(0))
}

int main()
{
    execute<double>();
    return 0;
}