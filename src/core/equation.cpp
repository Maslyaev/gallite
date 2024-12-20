#include <functional>
#include <vector>
#include <map>
#include <string>
#include <tuple>

#include <array/array.hpp>
#include <basisfunc/prod.hpp>
#include <basisfunc/basis.hpp>
#include <basisfunc/fourier.hpp>

# define PARAMREF(T) std::vector<std::reference_wrapper<std::complex<std::complex<T>>>>
# define PARAMVEC(T) std::vector<std::complex<double>> 

namespace gallite::equation{

class System
{
    private:
    std::map<char, std::tuple<PARAMREF(double), PARAMREF(double), PARAMREF(double)>> solution_params;
    std::map<char, fourier::CorrectedFourierSeries<double>> solution;
    // array::Array<double> grid;
    array::Array<double> discontinuities;
    

    public:
    System(){

    }

    std::tuple<PARAMVEC(double), PARAMVEC(double), PARAMVEC(double)> get_initial_params(int eq_order, int n_freq, int n_disc){
        // Insert some logic
    }  

    void solve(double right, int interp_points = 10){
        prod::LegendrePoly<double> legendre_roots_gen(interp_points);
        legendre_roots_gen.shift_roots(0, right);

        for (auto const& [key, val] : solution_comps)
        {
            
        }
    }

    std::vector<std::function<double(std::vector<std::complex<double>>)>>
    get_funcs(){
        
    }

};

struct Term
{
    double coeff;
    std::vector<char> vars;
    std::vector<int> deriv; // Diff for ODE only
    std::vector<int> pow;

    double dotprod(basisfunc::Harmonic<double> exp, std::map<char, fourier::CorrectedFourierSeries<double>> series){
        return 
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