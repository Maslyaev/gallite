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
    std::map<int, fourier::CorrectedFourierSeries<double>> solution_comps;
    array::Array<double> grid;
    array::Array<int> discontinuities_loc;

    // public:
    // System(std::vector<std::vector<Term>>){

    // }

    std::vector<double> prepare_term(Term<T> )

    void solve(){
        for (auto const& [key, val] : solution_comps)
        {
            return
        }
    }

};

struct Term
{
    double coeff;
    std::vector<char> vars;
    std::vector<int> deriv; // Diff for ODE only
    std::vector<int> pow;

    double dotprod(basisfunc::Harmonic<double> exp){}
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