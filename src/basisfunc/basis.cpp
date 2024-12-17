#include <cstdlib>
#include <functional>
#include <math.h>
#include <complex>

#include <array.hpp>

namespace gallite::basisfunc{

constexpr double PI = 3.14159265358979323846;
constexpr double E = 2.71828182845904523536;

template <typename T> 
T heaviside(T arg)
{
    if (arg < static_cast <T>(0)){
        return static_cast <T>(0);
    }
    else {
        return static_cast <T>(1);
    };
}


template <typename T>
struct AbstractFunction{
    virtual T operator()(T arg) = 0;
    virtual diff() = 0;
};


template <typename T>
struct ConstFunction : public AbstractFunction{
    T value;

    ConstFunction(T value): value(value) {}

    T operator()(T arg) const
    {
        return value;
    }

    std::function<T(T)> diff() const
    {
        return [=](T arg) {static_cast <T> (0.)};
    }
};


template <typename T>
struct LinearFunction : public AbstractFunction{
    T slope;
    T intercept;

    LinearFunction(T slope = static_cast<T> (1.) , T intercept = static_cast<T> (0.), 
                   std::function<T(T)> on_arg = [](T arg){return arg})
        : slope(slope), intercept(intercept) 
        {
            std::function<T(T)> callable = [slope, on_arg, intercept](T arg)
            {
                return slope * on_arg(arg) + intercept;
            };            
        }

    T operator()(T arg) const
    {
        return callable(arg);
    }

    std::function<T(T)> diff() const
    {
        return [slope](T arg) {return slope;};
    }
};


template <typename T>
struct Monomial : public AbstractFunction{
    int power;
    std::function<T(T)> intrinsic_coeff;
    std::function<T(T)> callable;
    std::function<T(T)> on_arg;

    Monomial(int power, std::function<T(T)> intrinsic_coeff = TrivialFunction(),
             std::function<T(T)> on_arg = [=](T arg){return arg}) // AbstractFunction -> std::function<T(T)>
    : power(power), intrinsic_coeff(intrinsic_coeff), on_arg(on_arg)
    {
        // example of an on_arg function is [t_0](T arg){return arg - t_0}
        // that is the linear function with slope = 1., thus its derivative is 1.
        std::function<T(T)> callable = [power = this->power, func = this->on_arg](T arg)
        {
            return intrinsic_coeff(arg) * std::power(func(arg), power);
        };
    }

    T operator()(T arg) const
    {
        return callable(arg);
    }

    Monomial<T> diff() const
    {
        // Modify to return linear func if order is 1 and lower 
        std::function<T(T)> new_intrinsic_coeff = [pow = this->power, prev_coeff = this->intrinsic_coeff](T arg)
        {
            return pow * prev_coeff(arg);
        };
        return Monomial<T>(power - 1, new_intrinsic_coeff, on_arg);
    }
};


template <typename T>
struct Harmonic : public AbstractFunction{
    std::complex<T> freq;
    std::complex<T> exponent;
    std::function<T(T)> intrinsic_coeff;

    Harmonic(std::complex<T> freq, std::function<T(T)> intrinsic_coeff)
    : freq(freq), intrinsic_coeff(intrinsic_coeff)
    {
        exponent = - i1 * 2 * PI * freq;
    }

    std::complex<T> operator()(std::complex<T> arg)
    {
        return intrinsic_coeff(arg) * std::exp(exponent * arg);
    }

    std::complex<T> operator()(T arg)
    {
        return intrinsic_coeff(arg) * std::exp(exponent * arg);
    }

    Harmonic<T> diff()
    {
        std::function<T(T)> new_intrinsic_coeff = [exp = this->exponent, prev_coeff = this->intrinsic_coeff](T arg)
        {
            return exp * prev_coeff(arg);
        };
        return Harmonic<T>(freq, new_intrinsic_coeff);        
    }
};


template <typename T>
class BasisFunction{
    int order; // Number of linarily independent functions, used to form basis 
    std::vector<T> params;
    std::vector<functional<T(T)>> basis_multiplier; // multipliers for basis functions, implemented for differentiation

    public:

    virtual set_parameters(std::vector<T> A) = 0;

    virtual std::function<T(T)> create_callable() = 0;

    virtual std::complex<T> get_multipliers(std::complex<T> arg, int idx) = 0;

    virtual std::complex<T> operator()(T arg) = 0;
    
    virtual array::Array<std::complex<T>> operator()(array::Array<T> arg) = 0;

    virtual array::Array<std::complex<T>> grad(T arg) = 0;

    virtual array::Array<std::function<std::complex<T>(std::complex<T>)>> pgrad(T arg, bool full = false) = 0;

    virtual CorrectedFourierSeries<T> operator+(CorrectedFourierSeries<T>& other) = 0;
};

}