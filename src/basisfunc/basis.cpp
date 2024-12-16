#include <cstdlib>
#include <array.hpp>
#include <functional>

namespace gallite::basisfunc{

template <typename T>
class BasisFunction{
    int order; // Number of linarily independent functions, used to form basis 
    std::vector<T> params;
    std::vector<functional<T(T)>> basis_multiplier; // multipliers for basis functions, implemented for differentiation

    public:

    virtual set_parameters(std::vector<T> A){
    }

    void fit(array::Array<float> args){
    }

};

}