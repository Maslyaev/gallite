// #include <cstdlib>
// #include <functional>
// #include <math.h>
// #include <complex>

#include <array/array.hpp>

namespace gallite::basisfunc{

template <typename T> 
T heaviside(T arg);

template <typename T> // , int order
struct AbstractFunction{
    // virtual T operator()(T arg) = 0;
    // virtual diff() = 0;
};


template <typename T>
struct ConstFunction : public AbstractFunction{
    
    ConstFunction(T value); // : value(value)

    T operator()(T arg);

    std::function<T(T)> diff();
};


template <typename T>
struct LinearFunction : public AbstractFunction{

    LinearFunction(T slope = static_cast<T> (1.) , T intercept = static_cast<T> (0.), 
                   std::function<T(T)> on_arg = [](T arg){return arg});

    T operator()(T arg);


    std::function<T(T)> diff();
};


template <typename T>
struct Monomial : public AbstractFunction{

    Monomial(int power, std::function<T(T)> intrinsic_coeff = TrivialFunction() ,
             std::function<T(T)> on_arg = [=](T arg){return arg});

    T operator()(T arg);

    Monomial<T> diff();
};


template <typename T>
struct Harmonic : public AbstractFunction{
    Harmonic(std::complex<T> freq, std::function<T(T)> intrinsic_coeff);

    std::complex<T> operator()(std::complex<T> arg);

    std::complex<T> operator()(T arg);

    Harmonic<T> diff();
};


template <typename T>
class BasisFunction{
    // Check abstract function declaration for header files
    public:

    virtual set_parameters(std::vector<T> A);

    virtual std::function<T(T)> create_callable();

    virtual std::complex<T> get_multipliers(std::complex<T> arg, int idx);

    virtual std::complex<T> operator()(T arg);
    
    virtual array::Array<std::complex<T>> operator()(array::Array<T> arg);

    virtual array::Array<std::complex<T>> grad(T arg);

    virtual array::Array<std::function<std::complex<T>(std::complex<T>)>> pgrad(T arg, bool full = false);

    virtual CorrectedFourierSeries<T> operator+(CorrectedFourierSeries<T>& other);
};

}