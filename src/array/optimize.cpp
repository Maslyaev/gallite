#include <vector>
#include <map>
#include <iostream>

#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"
#include "array/linalg.hpp"

#include "array/optimize.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif


namespace gallite::optimize{

constexpr long double PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

// Add here virtual class and some case-specific children
template <typename T>
T InitPosGenerator<T>::operator()(int root_ord, int order)
{
    return static_cast <T> (0.);
}


template <typename T>
T LegendrePolyInitPos<T>::operator()(int root_ord, int order)
{
    return std::cos(getPI<T>() * (T(4.) * T(root_ord) - T(1.)) / (T(4.)*T(order) + T(2.)));
}


template <typename T, typename G>
T newton_opt(const std::function<T(T)>& func,
             const std::function<T(T)>& deriv,
             T position, 
             G eps, int epochs_max)             
{
    T next_pos;

    for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        if (std::abs(position) < std::abs(eps))
        {
            break;
        }

        position = position - func(position)/deriv(position);
        //  = next_pos;
    }
    return position;
}


template <typename T, typename discrepancy_type>
array::Array<T> recalcValues(array::Array<T> prev_vals, const array::Array<T> params,
                             const std::vector<discrepancy_type>& discrep_func)
{
    if (prev_vals.ndim != 1 || params.ndim != 1)
        throw std::runtime_error("Discrepancies and params must be passed as a 1D array::Array.");

    if (prev_vals.size() != discrep_func.size())
        throw std::out_of_range("Length of passed discrepancies vals and their evaluation functions \
                                 do not match.");

    int p_size = prev_vals.size();
    int comp_idx;
    #pragma omp parallel for shared(prev_vals, discrep_func, params, p_size) private(comp_idx)    
    for (comp_idx = 0; comp_idx < p_size; comp_idx++)
    {  
        // std::cout << "Estimating discrepancy at idx " << comp_idx << " of " << discrep_func.size() << '\n';
        // std::cout << "value of  " << discrep_func.at(comp_idx)(params) << '\n';
        prev_vals.at(comp_idx) = discrep_func.at(comp_idx)(params);
    }

    return prev_vals;
}


template <typename T, typename jacob_type>
array::Array<T> recalcJacobian(array::Array<T> prev_vals, const array::Array<T> params,
                               const std::vector<std::vector<jacob_type>>& jacob_func)
{
    if (prev_vals.ndim != 2 || params.ndim != 1)
        throw std::runtime_error("Jacobian of discrepances has to be passed as 2d array::Array object \
                                  and params must be passed as a 1D array::Array.");

    if (prev_vals.size() != std::accumulate(jacob_func.begin(), jacob_func.end(),
                                            0, [](int prev, std::vector<jacob_type> next)
                                               {return prev + next.size();}))
        throw std::out_of_range("Size of previously calculated jacobian and the passed eval functions mismatch.");

    // std::cout << "In recalcJacobian.\n";

    int discr_idx;
    int j_size = jacob_func.size();

    // std::cout << "np.array([";
    for (int var_idx = 0; var_idx < j_size; var_idx++)
    {
        
        #pragma omp parallel for shared(prev_vals, var_idx, jacob_func, params, j_size) private(discr_idx)
        for (discr_idx = 0; discr_idx < j_size; discr_idx++)
        {
            // std::cout << "Estimating Jacobian at " << discr_idx << ' ' << var_idx << '\n';            
            T jval = jacob_func.at(discr_idx).at(var_idx)(params);
            // std::cout << "J at " << discr_idx << ' ' << var_idx << jval << '\n';
            prev_vals.at({discr_idx, var_idx}) = jval;
        }

        // std::cout << "[";
        // for (int col_idx = 0; col_idx < j_size-1; col_idx++)
        //     std::cout << "complex" << prev_vals.at({col_idx, var_idx}) << ", ";
        // std::cout << "complex" << prev_vals.at({j_size-1, var_idx}) << "]";
        // if (var_idx != j_size-1)
        //     std::cout << ',';

    }

    // std::cout << "])\n";
    // std::cout << "--------------------------------------\n";
    return prev_vals;
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(const std::vector<discrepancy_type>& func,
                           const std::vector<std::vector<jacob_type>>& deriv,
                           array::Array<T> position,
                           G eps, int epochs_max, bool levenberg_marq_on, bool armijo_on)
{
    if (deriv.size() != deriv.at(0).size())
    {
        std::cout << deriv.size() << " vs " << deriv.at(0).size() << '\n';
        throw std::runtime_error("Jacobian for implemented method has to be a square matrix.");
    }
    if (deriv.size() != func.size())
        throw std::runtime_error("Mismatching number of discrepancy eval functions & its partial derivatives.");


    int f_size = int(func.size()); // TODO: rework array logic for ints
    array::Array<T> discrepancies(f_size);
    array::Array<T> jacobian({f_size, f_size});

    std::cout << " Running solution.\n"; 

    discrepancies = - recalcValues<T, discrepancy_type>(discrepancies, position, func);

    for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        jacobian = recalcJacobian<T, jacob_type>(jacobian, position, deriv);

        array::Array<T> param_increment;
        if (levenberg_marq_on)
        {
            T lambda_val(1E-2);
            array::Array<T> lbd = array::eye<T>(f_size, lambda_val);

            array::Array<T> jTj = jacobian.mmprod(jacobian, true) - lbd;

            param_increment = linalg::solve(jTj, array::mvprod(jacobian, discrepancies, true));            
        }
        else
        {
            param_increment = linalg::solve(jacobian, discrepancies);
        }

        if (armijo_on)
        {
            // T alpha(0.3); // Implement Armijo rule
            T alpha = armijoBacktrackingLS<T, discrepancy_type>(func, discrepancies, jacobian,
                                                                position, param_increment, T(1.), T(0.5), T(1E-7), 20);
            param_increment = alpha * param_increment;
        }

        position += param_increment;

        discrepancies = - recalcValues<T, discrepancy_type>(discrepancies, position, func);
        std::function<T(T)> abs = std::function<T(T)>([](T arg){return T(std::abs(arg));});

        std::cout << " Epoch " << epoch_idx << ' ' << discrepancies.apply(abs).sum() << '\n';
        if (std::all_of(discrepancies.begin(), discrepancies.end(),
                        [eps](T p){return std::abs(p) < std::abs(eps);}))
        {
            break;
        }
    }
    return position;
}

template <typename T, typename discrepancy_type>
T armijoBacktrackingLS(const std::vector<discrepancy_type>& func,
                       array::Array<T> func_vals, array::Array<T> jacobian,
                       array::Array<T> init_params, array::Array<T> increment,
                       T alpha, T rho, T c, unsigned int iter_max)
{
    array::Array<T> params_new = (alpha * increment) + init_params;
    array::Array<T> func_vals_incremented = func_vals;
    func_vals_incremented = recalcValues<T, discrepancy_type>(func_vals_incremented, params_new, func);

    array::Array<T> linear_shift = array::mvprod(jacobian, increment, true);

    // std::cout << "Func values:\n";
    // for (auto const& val : func_vals)
    //     std::cout << val << ' '; std::cout << '\n';

    for (unsigned int iter_idx = 0; iter_idx < 1; iter_idx++)
    {
        // std::cout << iter_idx << ' ' << alpha << ' ' << c <<'\n';

        array::Array<T> temp_shift = (c * alpha) * linear_shift;

        bool conv = true;
        for (int discr_idx = 0; discr_idx < func.size(); discr_idx++)
        {
            // std::cout << "temp shift is " << temp_shift.at(discr_idx) << " : " << func_vals.at(discr_idx) << " : " ;
            // std::cout << std::abs(func_vals_incremented.at(discr_idx)) << " vs " << std::abs(func_vals.at(discr_idx) + temp_shift.at(discr_idx)) << '\n';
            if (std::abs(func_vals_incremented.at(discr_idx)) >= std::abs(func_vals.at(discr_idx) + temp_shift.at(discr_idx)))
                conv = false;
        }
        // std::cout << '\n';
        if (conv)
            break;
        
        alpha = rho * alpha;

        array::Array<T> params_new = (alpha * increment) + init_params;
        array::Array<T> func_vals_incremented = recalcValues<T, discrepancy_type>(func_vals_incremented, params_new, func);
    }
    std::cout << "In armijo search: selected alpha = " << alpha << '\n'; 
    return alpha;
}

// Explicit instantiation for classes

// Initial guess (position) generator for Newton-Rapson method

template struct InitPosGenerator<float>;

template struct InitPosGenerator<double>;

template struct InitPosGenerator<long double>;

template struct InitPosGenerator<complexf>;

template struct InitPosGenerator<complexd>;

template struct InitPosGenerator<complexdd>;

// Legendre polynomial initial guess generator

template struct LegendrePolyInitPos<float>;

template struct LegendrePolyInitPos<double>;

template struct LegendrePolyInitPos<long double>;

template struct LegendrePolyInitPos<complexf>;

template struct LegendrePolyInitPos<complexd>;

template struct LegendrePolyInitPos<complexdd>;

// templated functions

// getPI

template float getPI();

template double getPI();

template long double getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

// Newton-Rapson method for solving non-linear equations: implementation for R^{1} -> R^{1}

template float newton_opt<float, float>(const std::function<float(float)>& func,
                                        const std::function<float(float)>& deriv,
                                        float position, float eps, int epochs_max);


template float newton_opt<float, double>(const std::function<float(float)>& func,
                                         const std::function<float(float)>& deriv,
                                         float position, double eps, int epochs_max);

template double newton_opt<double, double>(const std::function<double(double)>& func,
                                           const std::function<double(double)>& deriv,
                                           double position, double eps, int epochs_max);

template long double newton_opt<long double, long double>(const std::function<long double(long double)>& func,
                                                          const std::function<long double(long double)>& deriv,
                                                          long double position, long double eps, int epochs_max);

template long double newton_opt<long double, double>(const std::function<long double(long double)>& func,
                                                     const std::function<long double(long double)>& deriv,
                                                     long double position, double eps, int epochs_max);

template complexf 
    newton_opt<complexf, float>(const std::function<complexf(complexf)>& func,
                                const std::function<complexf(complexf)>& deriv,
                                complexf position, float eps, int epochs_max);

template complexf 
    newton_opt<complexf, double>(const std::function<complexf(complexf)>& func,
                                 const std::function<complexf(complexf)>& deriv,
                                 complexf position, double eps, int epochs_max);

template complexd 
    newton_opt<complexd, double>(const std::function<complexd(complexd)>& func,
                                 const std::function<complexd(complexd)>& deriv,
                                 complexd position, double eps, int epochs_max);

template complexdd 
    newton_opt<complexdd, long double>(const std::function<complexdd(complexdd)>& func,
                                       const std::function<complexdd(complexdd)>& deriv,
                                       complexdd position, long double eps, int epochs_max);                                             

template complexdd 
    newton_opt<complexdd, double>(const std::function<complexdd(complexdd)>& func,
                                  const std::function<complexdd(complexdd)>& deriv,
                                  complexdd position, double eps, int epochs_max);                 

// recalcValues templates

template array::Array<float>
    recalcValues<float, std::function<float(array::Array<float>)>>(array::Array<float> prev_vals, 
                                                                   const array::Array<float> params,
                                                                   const std::vector<std::function<float
                                                                                                   (array::Array<float>)>>&
                                                                   discrep_func);

template array::Array<float>
    recalcValues<float, discrepancies::EvalFunc<float>>(array::Array<float> prev_vals, 
                                                        const array::Array<float> params,
                                                        const std::vector<discrepancies::EvalFunc<float>>&
                                                        discrep_func);

template array::Array<double>
    recalcValues<double, std::function<double(array::Array<double>)>>(array::Array<double> prev_vals, 
                                                                      const array::Array<double> params,
                                                                      const std::vector<std::function<double
                                                                                                      (array::Array<double>)>>&
                                                                      discrep_func);

template array::Array<double>
    recalcValues<double, discrepancies::EvalFunc<double>>(array::Array<double> prev_vals, 
                                                          const array::Array<double> params,
                                                          const std::vector<discrepancies::EvalFunc<double>>&
                                                          discrep_func);

template array::Array<long double>
    recalcValues<long double, std::function<long double(array::Array<long double>)>>(
         array::Array<long double> prev_vals, 
         const array::Array<long double> params,
         const std::vector<std::function<long double(array::Array<long double>)>>& discrep_func);

template array::Array<long double>
    recalcValues<long double, discrepancies::EvalFunc<long double>>(
        array::Array<long double> prev_vals, 
        const array::Array<long double> params,
        const std::vector<discrepancies::EvalFunc<long double>>& discrep_func);

template array::Array<complexf>
    recalcValues<complexf, std::function<complexf(array::Array<complexf>)>>(
        array::Array<complexf> prev_vals, 
        const array::Array<complexf> params,
        const std::vector<std::function<complexf(array::Array<complexf>)>>& discrep_func);

template array::Array<complexf>
    recalcValues<complexf, discrepancies::EvalFunc<complexf>>(
        array::Array<complexf> prev_vals, 
        const array::Array<complexf> params,
        const std::vector<discrepancies::EvalFunc<complexf>>& discrep_func);

template array::Array<complexd>
    recalcValues<complexd, std::function<complexd(array::Array<complexd>)>>(
        array::Array<complexd> prev_vals, 
        const array::Array<complexd> params,
        const std::vector<std::function<complexd(array::Array<complexd>)>>& discrep_func);

template array::Array<complexd>
    recalcValues<complexd, discrepancies::EvalFunc<complexd>>(
        array::Array<complexd> prev_vals, 
        const array::Array<complexd> params,
        const std::vector<discrepancies::EvalFunc<complexd>>& discrep_func);

template array::Array<complexdd>
    recalcValues<complexdd, std::function<complexdd(array::Array<complexdd>)>>(
        array::Array<complexdd> prev_vals, 
        const array::Array<complexdd> params,
        const std::vector<std::function<complexdd(array::Array<complexdd>)>>& discrep_func);

template array::Array<complexdd>
    recalcValues<complexdd, discrepancies::EvalFunc<complexdd>>(
        array::Array<complexdd> prev_vals, 
        const array::Array<complexdd> params,
        const std::vector<discrepancies::EvalFunc<complexdd>>& discrep_func);

// recalcJacobian templates

template array::Array<float>
    recalcJacobian<float, std::function<float(array::Array<float>)>>(
        array::Array<float> prev_vals, 
        const array::Array<float> params,
        const std::vector<std::vector<std::function<float(array::Array<float>)>>>& jacob_func);

template array::Array<float>
    recalcJacobian<float, discrepancies::EvalJacob<float>>(
        array::Array<float> prev_vals, 
        const array::Array<float> params,
        const std::vector<std::vector<discrepancies::EvalJacob<float>>>& jacob_func);

template array::Array<double>
    recalcJacobian<double, std::function<double(array::Array<double>)>>(
        array::Array<double> prev_vals, 
        const array::Array<double> params,
        const std::vector<std::vector<std::function<double(array::Array<double>)>>>& jacob_func);

template array::Array<double>
    recalcJacobian<double, discrepancies::EvalJacob<double>>(
        array::Array<double> prev_vals, 
        const array::Array<double> params,
        const std::vector<std::vector<discrepancies::EvalJacob<double>>>& jacob_func);

template array::Array<long double>
    recalcJacobian<long double, std::function<long double(array::Array<long double>)>>(
        array::Array<long double> prev_vals, 
        const array::Array<long double> params,
        const std::vector<std::vector<std::function<long double(array::Array<long double>)>>>& jacob_func);

template array::Array<long double>
    recalcJacobian<long double, discrepancies::EvalJacob<long double>>(
        array::Array<long double> prev_vals, 
        const array::Array<long double> params,
        const std::vector<std::vector<discrepancies::EvalJacob<long double>>>& jacob_func);

template array::Array<complexf>
    recalcJacobian<complexf, std::function<complexf(array::Array<complexf>)>>(
        array::Array<complexf> prev_vals, 
        const array::Array<complexf> params,
        const std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>>& jacob_func);

template array::Array<complexf>
    recalcJacobian<complexf, discrepancies::EvalJacob<complexf>>(
        array::Array<complexf> prev_vals, 
        const array::Array<complexf> params,
        const std::vector<std::vector<discrepancies::EvalJacob<complexf>>>& jacob_func);

template array::Array<complexd>
    recalcJacobian<complexd, std::function<complexd(array::Array<complexd>)>>(
        array::Array<complexd> prev_vals, 
        const array::Array<complexd> params,
        const std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>>& jacob_func);

template array::Array<complexd>
    recalcJacobian<complexd, discrepancies::EvalJacob<complexd>>(
        array::Array<complexd> prev_vals, 
        const array::Array<complexd> params,
        const std::vector<std::vector<discrepancies::EvalJacob<complexd>>>& jacob_func);

template array::Array<complexdd>
    recalcJacobian<complexdd, std::function<complexdd(array::Array<complexdd>)>>(
        array::Array<complexdd> prev_vals, 
        const array::Array<complexdd> params,
        const std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>>& jacob_func);

template array::Array<complexdd>
    recalcJacobian<complexdd, discrepancies::EvalJacob<complexdd>>(
        array::Array<complexdd> prev_vals, 
        const array::Array<complexdd> params,
        const std::vector<std::vector<discrepancies::EvalJacob<complexdd>>>& jacob_func);

// Newton-Rapson method for solving non-linear equations: implementation for R^{n} -> R^{n}

template array::Array<float> 
    newton_opt<float, float, std::function<float(array::Array<float>)>, std::function<float(array::Array<float>)>>(
        const std::vector<std::function<float(array::Array<float>)>>& func,
        const std::vector<std::vector<std::function<float(array::Array<float>)>>>& deriv,
        array::Array<float> position,
        float eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<float> 
    newton_opt<float, float, discrepancies::EvalFunc<float>, discrepancies::EvalJacob<float>>(
        const std::vector<discrepancies::EvalFunc<float>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<float>>>& deriv,
        array::Array<float> position,
        float eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);        

template array::Array<double> 
    newton_opt<double, double, std::function<double(array::Array<double>)>, std::function<double(array::Array<double>)>>(
        const std::vector<std::function<double(array::Array<double>)>>& func,
        const std::vector<std::vector<std::function<double(array::Array<double>)>>>& deriv,
        array::Array<double> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<double> 
    newton_opt<double, double, discrepancies::EvalFunc<double>, discrepancies::EvalJacob<double>>(
        const std::vector<discrepancies::EvalFunc<double>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<double>>>& deriv,
        array::Array<double> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);  

template array::Array<long double> 
    newton_opt<long double, long double, std::function<long double(array::Array<long double>)>, std::function<long double(array::Array<long double>)>>(
        const std::vector<std::function<long double(array::Array<long double>)>>& func,
        const std::vector<std::vector<std::function<long double(array::Array<long double>)>>>& deriv,
        array::Array<long double> position,
        long double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<long double> 
    newton_opt<long double, long double, discrepancies::EvalFunc<long double>, discrepancies::EvalJacob<long double>>(
        const std::vector<discrepancies::EvalFunc<long double>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<long double>>>& deriv,
        array::Array<long double> position,
        long double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);  

template array::Array<complexf> 
    newton_opt<complexf, float, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        const std::vector<std::function<complexf(array::Array<complexf>)>>& func,
        const std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>>& deriv,
        array::Array<complexf> position,
        float eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<complexf> 
    newton_opt<complexf, float, discrepancies::EvalFunc<complexf>, discrepancies::EvalJacob<complexf>>(
        const std::vector<discrepancies::EvalFunc<complexf>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexf>>>& deriv,
        array::Array<complexf> position,
        float eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);    

template array::Array<complexf> 
    newton_opt<complexf, double, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        const std::vector<std::function<complexf(array::Array<complexf>)>>& func,
        const std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>>& deriv,
        array::Array<complexf> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<complexf> 
    newton_opt<complexf, double, discrepancies::EvalFunc<complexf>, discrepancies::EvalJacob<complexf>>(
        const std::vector<discrepancies::EvalFunc<complexf>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexf>>>& deriv,
        array::Array<complexf> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);    


template array::Array<complexd> 
    newton_opt<complexd, double, std::function<complexd(array::Array<complexd>)>, std::function<complexd(array::Array<complexd>)>>(
        const std::vector<std::function<complexd(array::Array<complexd>)>>& func,
        const std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>>& deriv,
        array::Array<complexd> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<complexd> 
    newton_opt<complexd, double, discrepancies::EvalFunc<complexd>, discrepancies::EvalJacob<complexd>>(
        const std::vector<discrepancies::EvalFunc<complexd>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexd>>>& deriv,
        array::Array<complexd> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);    

template array::Array<complexdd> 
    newton_opt<complexdd, long double, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        const std::vector<std::function<complexdd(array::Array<complexdd>)>>& func,
        const std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>>& deriv,
        array::Array<complexdd> position,
        long double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<complexdd> 
    newton_opt<complexdd, long double, discrepancies::EvalFunc<complexdd>, discrepancies::EvalJacob<complexdd>>(
        const std::vector<discrepancies::EvalFunc<complexdd>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexdd>>>& deriv,
        array::Array<complexdd> position,
        long double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);    

template array::Array<complexdd> 
    newton_opt<complexdd, double, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        const std::vector<std::function<complexdd(array::Array<complexdd>)>>& func,
        const std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>>& deriv,
        array::Array<complexdd> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

template array::Array<complexdd> 
    newton_opt<complexdd, double, discrepancies::EvalFunc<complexdd>, discrepancies::EvalJacob<complexdd>>(
        const std::vector<discrepancies::EvalFunc<complexdd>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexdd>>>& deriv,
        array::Array<complexdd> position,
        double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);    


// Armijo backtracking line search

template float
    armijoBacktrackingLS<float, std::function<float(array::Array<float>)>>(
        const std::vector<std::function<float(array::Array<float>)>>& func,
        array::Array<float> func_vals, array::Array<float> jacobian,
        array::Array<float> init_params, array::Array<float> increment,
        float alpha, float rho, float c, unsigned int iter_max);    

template float
    armijoBacktrackingLS<float, discrepancies::EvalFunc<float>>(
        const std::vector<discrepancies::EvalFunc<float>>& func,
        array::Array<float> func_vals, array::Array<float> jacobian,
        array::Array<float> init_params, array::Array<float> increment,
        float alpha, float rho, float c, unsigned int iter_max);  

template double
    armijoBacktrackingLS<double, std::function<double(array::Array<double>)>>(
        const std::vector<std::function<double(array::Array<double>)>>& func,
        array::Array<double> func_vals, array::Array<double> jacobian,
        array::Array<double> init_params, array::Array<double> increment,
        double alpha, double rho, double c, unsigned int iter_max);    

template double 
    armijoBacktrackingLS<double, discrepancies::EvalFunc<double>>(
        const std::vector<discrepancies::EvalFunc<double>>& func,
        array::Array<double> func_vals, array::Array<double> jacobian,
        array::Array<double> init_params, array::Array<double> increment,
        double alpha, double rho, double c, unsigned int iter_max);  

template long double
    armijoBacktrackingLS<long double, std::function<long double(array::Array<long double>)>>(
        const std::vector<std::function<long double(array::Array<long double>)>>& func,
        array::Array<long double> func_vals, array::Array<long double> jacobian,
        array::Array<long double> init_params, array::Array<long double> increment,
        long double alpha, long double rho, long double c, unsigned int iter_max);    

template long double
    armijoBacktrackingLS<long double, discrepancies::EvalFunc<long double>>(
        const std::vector<discrepancies::EvalFunc<long double>>& func,
        array::Array<long double> func_vals, array::Array<long double> jacobian,
        array::Array<long double> init_params, array::Array<long double> increment,
        long double alpha, long double rho, long double c, unsigned int iter_max);    

template complexf
    armijoBacktrackingLS<complexf, std::function<complexf(array::Array<complexf>)>>(
        const std::vector<std::function<complexf(array::Array<complexf>)>>& func,
        array::Array<complexf> func_vals, array::Array<complexf> jacobian,
        array::Array<complexf> init_params, array::Array<complexf> increment,
        complexf alpha, complexf rho, complexf c, unsigned int iter_max);    

template complexf
    armijoBacktrackingLS<complexf, discrepancies::EvalFunc<complexf>>(
        const std::vector<discrepancies::EvalFunc<complexf>>& func,
        array::Array<complexf> func_vals, array::Array<complexf> jacobian,
        array::Array<complexf> init_params, array::Array<complexf> increment,
        complexf alpha, complexf rho, complexf c, unsigned int iter_max);    

template complexd
    armijoBacktrackingLS<complexd, std::function<complexd(array::Array<complexd>)>>(
        const std::vector<std::function<complexd(array::Array<complexd>)>>& func,
        array::Array<complexd> func_vals, array::Array<complexd> jacobian,
        array::Array<complexd> init_params, array::Array<complexd> increment,
        complexd alpha, complexd rho, complexd c, unsigned int iter_max);    

template complexd
    armijoBacktrackingLS<complexd, discrepancies::EvalFunc<complexd>>(
        const std::vector<discrepancies::EvalFunc<complexd>>& func,
        array::Array<complexd> func_vals, array::Array<complexd> jacobian,
        array::Array<complexd> init_params, array::Array<complexd> increment,
        complexd alpha, complexd rho, complexd c, unsigned int iter_max);    

template complexdd
    armijoBacktrackingLS<complexdd, std::function<complexdd(array::Array<complexdd>)>>(
        const std::vector<std::function<complexdd(array::Array<complexdd>)>>& func,
        array::Array<complexdd> func_vals, array::Array<complexdd> jacobian,
        array::Array<complexdd> init_params, array::Array<complexdd> increment,
        complexdd alpha, complexdd rho, complexdd c, unsigned int iter_max);    

template complexdd
    armijoBacktrackingLS<complexdd, discrepancies::EvalFunc<complexdd>>(
        const std::vector<discrepancies::EvalFunc<complexdd>>& func,
        array::Array<complexdd> func_vals, array::Array<complexdd> jacobian,
        array::Array<complexdd> init_params, array::Array<complexdd> increment,
        complexdd alpha, complexdd rho, complexdd c, unsigned int iter_max);    


} // namespace gallite::optimize