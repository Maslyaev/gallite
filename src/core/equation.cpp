#include <functional>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include <array/array.hpp>
#include <basisfunc/basis.hpp>
#include <basisfunc/fourier.hpp>

namespace gallite::equation{

class System
{
    private:
    std::vector<fourier::CorrectedFourierSeries<double>> solution_comps;

    public:
    System(std::vector<std::vector<Term>>){
        for 

    }
};


// class Equation
// {
//     private:
//     std::function<array::Array<double>(array::Array<double>)> 
    
//     public:
//     Equation();

//     void add_operator(std::map<std::string, std::tuple<double, std::vector<int>, std::vector<int>, std::vector<int>>> symb_form);


//     // ~equation();
// };

}