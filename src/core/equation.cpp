#include <functional>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include <array/array.cpp>
#include <basisfunc/basis.cpp>
#include <basisfunc/fourier.cpp>

namespace gallite::equation{

class DefaultSystem
{
    private:
    std::vector<basisfunc::CorrectedFourierSeries<double>> solutions;

    public:
    DefaultSystem(std::vector<Equation> equations){}

    std::function<array::Array<double>(array::Array<double>)> variational_form(){
        
    }

    }
};


class Equation
{
    private:
    std::function<array::Array<double>(array::Array<double>)>
    
    public:
    Equation();

    void add_operator(std::map<std::string, std::tuple<double, std::vector<int>, std::vector<int>, std::vector<int>>> symb_form);


    // ~equation();
};

}