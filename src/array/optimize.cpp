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
    return static_cast <T> (std::cos(getPI<T>() * static_cast<T> ((4.*root_ord - 1.) / (4.*order + 2.))));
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
    // std::cout << "Jacobian^T:";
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
        // for (int col_idx = 0; col_idx < j_size; col_idx++)
        //     std::cout << prev_vals.at({col_idx, var_idx}) << ' ';
        // std::cout << '\n';  
    }
    // std::cout << "--------------------------------------\n";
    // TODO: fix parameters for the initial cond discrepancy
    return prev_vals;
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(const std::vector<discrepancy_type>& func,
                           const std::vector<std::vector<jacob_type>>& deriv, // Deriv shall be introduced as the vector
                           array::Array<T> position,
                           G eps, int epochs_max)
{
    if (deriv.size() != deriv.at(0).size())
        throw std::runtime_error("Jacobian for implemented method has to be a square matrix.");

    array::Array<T> discrepancies(func.size());
    array::Array<T> jacobian({deriv.size(), deriv.size()});

    std::cout << " Running solution.\n"; 

    discrepancies = recalcValues<T, discrepancy_type>(discrepancies, position, func);

    for (int epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {

        jacobian = recalcJacobian<T, jacob_type>(jacobian, position, deriv);

        array::Array<T> param_increment = linalg::solve(jacobian, -discrepancies);
        position += param_increment;

        discrepancies = recalcValues<T, discrepancy_type>(discrepancies, position, func);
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
        float eps, int epochs_max);

template array::Array<float> 
    newton_opt<float, float, discrepancies::EvalFunc<float>, discrepancies::EvalJacob<float>>(
        const std::vector<discrepancies::EvalFunc<float>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<float>>>& deriv,
        array::Array<float> position,
        float eps, int epochs_max);        

template array::Array<double> 
    newton_opt<double, double, std::function<double(array::Array<double>)>, std::function<double(array::Array<double>)>>(
        const std::vector<std::function<double(array::Array<double>)>>& func,
        const std::vector<std::vector<std::function<double(array::Array<double>)>>>& deriv,
        array::Array<double> position,
        double eps, int epochs_max);

template array::Array<double> 
    newton_opt<double, double, discrepancies::EvalFunc<double>, discrepancies::EvalJacob<double>>(
        const std::vector<discrepancies::EvalFunc<double>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<double>>>& deriv,
        array::Array<double> position,
        double eps, int epochs_max);  

template array::Array<long double> 
    newton_opt<long double, long double, std::function<long double(array::Array<long double>)>, std::function<long double(array::Array<long double>)>>(
        const std::vector<std::function<long double(array::Array<long double>)>>& func,
        const std::vector<std::vector<std::function<long double(array::Array<long double>)>>>& deriv,
        array::Array<long double> position,
        long double eps, int epochs_max);

template array::Array<long double> 
    newton_opt<long double, long double, discrepancies::EvalFunc<long double>, discrepancies::EvalJacob<long double>>(
        const std::vector<discrepancies::EvalFunc<long double>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<long double>>>& deriv,
        array::Array<long double> position,
        long double eps, int epochs_max);  

template array::Array<complexf> 
    newton_opt<complexf, float, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        const std::vector<std::function<complexf(array::Array<complexf>)>>& func,
        const std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>>& deriv,
        array::Array<complexf> position,
        float eps, int epochs_max);

template array::Array<complexf> 
    newton_opt<complexf, float, discrepancies::EvalFunc<complexf>, discrepancies::EvalJacob<complexf>>(
        const std::vector<discrepancies::EvalFunc<complexf>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexf>>>& deriv,
        array::Array<complexf> position,
        float eps, int epochs_max);    

template array::Array<complexf> 
    newton_opt<complexf, double, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        const std::vector<std::function<complexf(array::Array<complexf>)>>& func,
        const std::vector<std::vector<std::function<complexf(array::Array<complexf>)>>>& deriv,
        array::Array<complexf> position,
        double eps, int epochs_max);

template array::Array<complexf> 
    newton_opt<complexf, double, discrepancies::EvalFunc<complexf>, discrepancies::EvalJacob<complexf>>(
        const std::vector<discrepancies::EvalFunc<complexf>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexf>>>& deriv,
        array::Array<complexf> position,
        double eps, int epochs_max);    


template array::Array<complexd> 
    newton_opt<complexd, double, std::function<complexd(array::Array<complexd>)>, std::function<complexd(array::Array<complexd>)>>(
        const std::vector<std::function<complexd(array::Array<complexd>)>>& func,
        const std::vector<std::vector<std::function<complexd(array::Array<complexd>)>>>& deriv,
        array::Array<complexd> position,
        double eps, int epochs_max);

template array::Array<complexd> 
    newton_opt<complexd, double, discrepancies::EvalFunc<complexd>, discrepancies::EvalJacob<complexd>>(
        const std::vector<discrepancies::EvalFunc<complexd>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexd>>>& deriv,
        array::Array<complexd> position,
        double eps, int epochs_max);    

template array::Array<complexdd> 
    newton_opt<complexdd, long double, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        const std::vector<std::function<complexdd(array::Array<complexdd>)>>& func,
        const std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>>& deriv,
        array::Array<complexdd> position,
        long double eps, int epochs_max);

template array::Array<complexdd> 
    newton_opt<complexdd, long double, discrepancies::EvalFunc<complexdd>, discrepancies::EvalJacob<complexdd>>(
        const std::vector<discrepancies::EvalFunc<complexdd>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexdd>>>& deriv,
        array::Array<complexdd> position,
        long double eps, int epochs_max);    

template array::Array<complexdd> 
    newton_opt<complexdd, double, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        const std::vector<std::function<complexdd(array::Array<complexdd>)>>& func,
        const std::vector<std::vector<std::function<complexdd(array::Array<complexdd>)>>>& deriv,
        array::Array<complexdd> position,
        double eps, int epochs_max);

template array::Array<complexdd> 
    newton_opt<complexdd, double, discrepancies::EvalFunc<complexdd>, discrepancies::EvalJacob<complexdd>>(
        const std::vector<discrepancies::EvalFunc<complexdd>>& func,
        const std::vector<std::vector<discrepancies::EvalJacob<complexdd>>>& deriv,
        array::Array<complexdd> position,
        double eps, int epochs_max);    

} // namespace gallite::optimize