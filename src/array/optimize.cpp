#include <vector>
#include <map>
#include <iostream>

#include <complex>
#include <numeric>
#include <functional>
#include <math.h>

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "array/optimize.hpp"

#include "basisfunc/prod.hpp"

#include "core/discrepancies.hpp"

typedef long double ldouble;
typedef unsigned int uint;
typedef long int lint;
typedef long unsigned int luint;

typedef std::complex<float> complexf;
typedef std::complex<double> complexd;
typedef std::complex<long double> complexdd;

#ifndef UNUSED
#define UNUSED(x) (void)(x)
#endif 

// #ifndef ldouble
// #define ldouble long double 
// #endif

// #ifndef complexf
// #define complexf std::complex<float>
// #endif

// #ifndef complexd
// #define complexd std::complex<double>
// #endif

// #ifndef complexdd
// #define complexdd std::complex<ldouble>
// #endif


namespace gallite::optimize{

constexpr ldouble PI = 3.14159265358979323846;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

// Add here virtual class and some case-specific children
template <typename T>
T InitPosGenerator<T>::operator()(luint root_ord, luint order)
{
    UNUSED(root_ord); UNUSED(order);
    return static_cast <T> (0.);
}


template <typename T>
T LegendrePolyInitPos<T>::operator()(luint root_ord, luint order)
{
    return std::cos(getPI<T>() * (T(4.) * T(root_ord) - T(1.)) / (T(4.)*T(order) + T(2.)));
}


template <typename T>
T newton_opt(const std::function<T(T)>& func,
             const std::function<T(T)>& deriv,
             T position,
             T eps, uint epochs_max)
{
    for (uint epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        if (std::abs(position) < std::abs(eps))
        {
            break;
        }

        position = position - func(position)/deriv(position); // TODO: implement complex->real conversion
    }
    return position;
}


template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(
                           discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type> solvable,
                           array::Array<T>& position,
                           T eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on
                           )
{
    // if (deriv.size() != deriv.at(0).size())
    // {
    //     std::cout << deriv.size() << " vs " << deriv.at(0).size() << '\n';
    //     throw std::runtime_error("Jacobian for implemented method has to be a square matrix.");
    // }
    // if (deriv.size() != func.size())
    //     throw std::runtime_error("Mismatching number of discrepancy eval functions & its partial derivatives.");

    uint stab_epochs = 0; const uint stab_max = 350;
    T abs_val; T prev_abs_val = 1e8; // T stab_val;  Assert prev value to ludicrously large value

    luint f_size = luint(solvable.fsize); // TODO: rework array logic for ints
    array::Array<T> discrep_val(f_size);
    array::Array<T> jacobian({f_size, f_size});

    std::cout << " Running solution with levenberg-marquardt mode activity flag = " << int(levenberg_marquardt_on) << ";\n"; 

    solvable.update();
    discrep_val = - solvable.recalcValues(discrep_val, position);


    for (uint epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        jacobian = solvable.recalcJacobian(jacobian, position);


        array::Array<T> param_increment;
        if (levenberg_marquardt_on)
        {
            T lambda_val(1E-2 * (epochs_max - epoch_idx - 1) / epochs_max);

            array::Array<T> lbd = array::eye<T>(f_size, lambda_val);
            array::Array<T> jTj = jacobian.mmprod(jacobian, true) - lbd;

            // jacobian.numpy_output();
            // std::cout << "------------------------------------------\n";
            // jTj.numpy_output();
            param_increment = linalg::solve(jTj, array::mvprod(jacobian, discrep_val, true));
        }
        else
        {
            // jacobian.numpy_output();
            param_increment = linalg::solve(jacobian, discrep_val);
        }

        if (armijo_on)
        {
            T alpha = armijoBacktrackingLS<T, G, discrepancy_type, jacob_type>(solvable, discrep_val, jacobian,
                                                                               position, param_increment, T(1.), 
                                                                               T(0.5), T(1E-3), 12);
            param_increment = alpha * param_increment;
        }
        else
        {
            T alpha = 1E-1;
            param_increment = alpha * param_increment;
        }        

        std::cout << "-------------------------- INCREMENT --------------------------\n";
        param_increment.numpy_output();
        std::cout << "-------------------------- POSITION --------------------------\n";
        position.numpy_output();
        position += param_increment;

        solvable.update();
        discrep_val = - solvable.recalcValues(discrep_val, position);
        std::function<T(T)> abs = std::function<T(T)>([](T arg){return T(std::abs(arg));});
        abs_val = discrep_val.apply(abs).sum();

        std::cout << " Epoch " << epoch_idx << ' ' << abs_val << '\n';
        if (std::all_of(discrep_val.begin(), discrep_val.end(),
                        [eps](T p){return std::abs(p) < std::abs(eps);}))
        {
            break;
        }

        if (std::abs(abs_val - prev_abs_val) < std::abs(abs_val/T(100)))
            stab_epochs += 1;
        else
            stab_epochs = 0;

        if (stab_epochs >= stab_max)
            break;
        prev_abs_val = abs_val;
    }
    return position;
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> adaptive_newton_opt(
                                    discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type> solvable,
                                    array::Array<T>& position,
                                    T eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on
                                    )
{
    static const prod::LegendrePoly<G> integr_poly(5); 

    uint stab_epochs = 0; const uint stab_max = 350000;
    T abs_val; T prev_abs_val = 1e8; // T stab_val;  Assert prev value to ludicrously large value
    T h = T(1e1);
    static const std::function<bool(T, T, T)> 
        term_condition = std::function([](){});

    luint f_size = luint(solvable.fsize); // TODO: rework array logic for ints
    array::Array<T> discrep_val(f_size);
    array::Array<T> jacobian({f_size, f_size});

    std::cout << " Running solution with levenberg-marquardt mode activity flag = " << int(levenberg_marquardt_on) << ";\n"; 

    solvable.update();
    discrep_val = - solvable.recalcValues(discrep_val, position);


    for (uint epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        jacobian = solvable.recalcJacobian(jacobian, position);


        array::Array<T> param_increment;
        if (levenberg_marquardt_on)
        {
            T lambda_val(1E-2 * (epochs_max - epoch_idx - 1) / epochs_max);

            array::Array<T> lbd = array::eye<T>(f_size, lambda_val);
            array::Array<T> jTj = jacobian.mmprod(jacobian, true) - lbd;

            jacobian.numpy_output();
            std::cout << "------------------------------------------\n";
            jTj.numpy_output();
            param_increment = linalg::solve(jTj, array::mvprod(jacobian, discrep_val, true));
        }
        else
        {
            jacobian.numpy_output();
            param_increment = linalg::solve(jacobian, discrep_val);
        }

        if (armijo_on)
        {
            T alpha = armijoBacktrackingLS<T, G, discrepancy_type, jacob_type>(solvable, discrep_val, jacobian,
                                                                               position, param_increment, T(1.), 
                                                                               T(0.5), T(1E-3), 4);
            param_increment = alpha * param_increment;
        }
        else
        {
            T alpha = 1E-3;
            param_increment = alpha * param_increment;
        }

        position += param_increment;

        solvable.update();
        discrep_val = - solvable.recalcValues(discrep_val, position);
        std::function<T(T)> abs = std::function<T(T)>([](T arg){return T(std::abs(arg));});
        abs_val = discrep_val.apply(abs).sum();

        std::cout << " Epoch " << epoch_idx << ' ' << abs_val << " of max " << stab_max <<'\n';
        if (std::all_of(discrep_val.begin(), discrep_val.end(),
                        [eps](T p){return std::abs(p) < std::abs(eps);}))
        {
            break;
        }

        if (std::abs(abs_val - prev_abs_val) < std::abs(abs_val/T(100)))
            stab_epochs += 1;
        else
            stab_epochs = 0;

        if (stab_epochs >= stab_max)
            break;
        prev_abs_val = abs_val;
    }
    return position;
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
T armijoBacktrackingLS(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                       array::Array<T> func_vals, array::Array<T> jacobian,
                       array::Array<T> init_params, array::Array<T> increment,
                       T alpha, T rho, T c, uint iter_max)
{
    array::Array<T> params_new = (alpha * increment) + init_params;
    array::Array<T> func_vals_incremented = func_vals;
    solvable.update();

    func_vals_incremented = solvable.recalcValues(func_vals_incremented, params_new);

    array::Array<T> linear_shift = array::mvprod(jacobian, increment, true);

    // const int ITER_MAX = 5;

    for (uint iter_idx = 0; iter_idx < iter_max; iter_idx++)
    {
        array::Array<T> temp_shift = (c * alpha) * linear_shift;

        bool conv = true;
        for (luint discr_idx = 0; discr_idx < func_vals.size(); discr_idx++)
        {
            if (std::abs(func_vals_incremented.at(discr_idx)) >= std::abs(func_vals.at(discr_idx) + temp_shift.at(discr_idx)))
            {
                conv = false;
                // std::cout << discr_idx << ' ';
            }
        }
        // std::cout << "- discr idxs "<< iter_idx << "\n";

        if (conv)
            break;
        
        alpha = rho * alpha;
        params_new = (alpha * increment) + init_params;

        solvable.update();
        func_vals_incremented = solvable.recalcValues(func_vals_incremented, params_new);
    }
    std::cout << "In armijo search: selected alpha = " << alpha << '\n'; 
    return alpha;
}

// Explicit instantiation for classes

// Initial guess (position) generator for Newton-Rapson method

template struct InitPosGenerator<float>;

template struct InitPosGenerator<double>;

template struct InitPosGenerator<ldouble>;

template struct InitPosGenerator<complexf>;

template struct InitPosGenerator<complexd>;

template struct InitPosGenerator<complexdd>;

// Legendre polynomial initial guess generator

template struct LegendrePolyInitPos<float>;

template struct LegendrePolyInitPos<double>;

template struct LegendrePolyInitPos<ldouble>;

template struct LegendrePolyInitPos<complexf>;

template struct LegendrePolyInitPos<complexd>;

template struct LegendrePolyInitPos<complexdd>;

// templated functions

// getPI

template float getPI();

template double getPI();

template ldouble getPI();

template complexf getPI();

template complexd getPI();

template complexdd getPI();

// Newton-Rapson method for solving non-linear equations: implementation for R^{1} -> R^{1}

template float newton_opt<float>(const std::function<float(float)>& func,
                                 const std::function<float(float)>& deriv,
                                 float position, float eps, uint epochs_max);

template double newton_opt<double>(const std::function<double(double)>& func,
                                   const std::function<double(double)>& deriv,
                                   double position, double eps, uint epochs_max);

template ldouble newton_opt<ldouble>(const std::function<ldouble(ldouble)>& func,
                                     const std::function<ldouble(ldouble)>& deriv,
                                     ldouble position, ldouble eps, uint epochs_max);

template complexf 
    newton_opt<complexf>(const std::function<complexf(complexf)>& func,
                         const std::function<complexf(complexf)>& deriv,
                         complexf position, complexf eps, uint epochs_max);


template complexd 
    newton_opt<complexd>(const std::function<complexd(complexd)>& func,
                         const std::function<complexd(complexd)>& deriv,
                         complexd position, complexd eps, uint epochs_max);
                                     

template complexdd 
    newton_opt<complexdd>(const std::function<complexdd(complexdd)>& func,
                          const std::function<complexdd(complexdd)>& deriv,
                          complexdd position, complexdd eps, uint epochs_max);                                             


// template complexdd 
//     newton_opt<complexdd, double>(const std::function<complexdd(complexdd)>& func,
//                                   const std::function<complexdd(complexdd)>& deriv,
//                                   complexdd position, double eps, int epochs_max);                 

// recalcValues templates

// Newton-Rapson method for solving non-linear equations: implementation for R^{n} -> R^{n}

// template array::Array<float>
//     newton_opt<float, float, std::function<float(array::Array<float>)>, std::function<float(array::Array<float>)>>(
//         discrepancies::NonlinearSolvable<float, float, std::function<float(array::Array<float>)>,
//                                          std::function<float(array::Array<float>)>> solvable,
//         array::Array<float> position,
//         float eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

// template array::Array<float>
//     newton_opt<float, float, discrepancies::EvalFunc<float, float>, discrepancies::EvalJacob<float, float>>(
//         discrepancies::NonlinearSolvable<float, float, discrepancies::EvalFunc<float, float>, 
//                                          discrepancies::EvalJacob<float, float>> solvable,
//         array::Array<float> position,
//         float eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

// template array::Array<double>
//     newton_opt<double, double, std::function<double(array::Array<double>)>, std::function<double(array::Array<double>)>>(
//         discrepancies::NonlinearSolvable<double, double, std::function<double(array::Array<double>)>,
//                                          std::function<double(array::Array<double>)>> solvable,
//         array::Array<double> position,
//         double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

// template array::Array<double>
//     newton_opt<double, double, discrepancies::EvalFunc<double, double>, discrepancies::EvalJacob<double, double>>(
//         discrepancies::NonlinearSolvable<double, double, discrepancies::EvalFunc<double, double>, 
//                                          discrepancies::EvalJacob<double, double>> solvable,
//         array::Array<double> position,
//         double eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

// template array::Array<ldouble> 
//     newton_opt<ldouble, ldouble, std::function<ldouble(array::Array<ldouble>)>, std::function<ldouble(array::Array<ldouble>)>>(
//         discrepancies::NonlinearSolvable<ldouble, ldouble, std::function<ldouble(array::Array<ldouble>)>,
//                                          std::function<ldouble(array::Array<ldouble>)>> solvable,
//         array::Array<ldouble> position,
//         ldouble eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);

// template array::Array<ldouble> 
//     newton_opt<ldouble, ldouble, discrepancies::EvalFunc<ldouble, ldouble>, discrepancies::EvalJacob<ldouble, ldouble>>(
//         discrepancies::NonlinearSolvable<ldouble, ldouble, discrepancies::EvalFunc<ldouble, ldouble>, 
//                                          discrepancies::EvalJacob<ldouble, ldouble>> solvable,
//         array::Array<ldouble> position,
//         ldouble eps, int epochs_max, bool levenberg_marq_on, bool armijo_on);  

template array::Array<complexf> 
    newton_opt<complexf, float, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        discrepancies::NonlinearSolvable<complexf, float, std::function<complexf(array::Array<complexf>)>,
                                         std::function<complexf(array::Array<complexf>)>> solvable,
        array::Array<complexf>& position,
        complexf eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on);

template array::Array<complexf> 
    newton_opt<complexf, float, discrepancies::EvalFunc<complexf, float>, discrepancies::EvalJacob<complexf, float>>(
        discrepancies::NonlinearSolvable<complexf, float, discrepancies::EvalFunc<complexf, float>,
                                         discrepancies::EvalJacob<complexf, float>> solvable,
        array::Array<complexf>& position,
        complexf eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on);    


template array::Array<complexd> 
    newton_opt<complexd, double, std::function<complexd(array::Array<complexd>)>, std::function<complexd(array::Array<complexd>)>>(
        discrepancies::NonlinearSolvable<complexd, double, std::function<complexd(array::Array<complexd>)>,
                                         std::function<complexd(array::Array<complexd>)>> solvable,
        array::Array<complexd>& position,
        complexd eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on);

template array::Array<complexd> 
    newton_opt<complexd, double, discrepancies::EvalFunc<complexd, double>, discrepancies::EvalJacob<complexd, double>>(
        discrepancies::NonlinearSolvable<complexd, double, discrepancies::EvalFunc<complexd, double>,
                                         discrepancies::EvalJacob<complexd, double>> solvable,
        array::Array<complexd>& position,
        complexd eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on);    

template array::Array<complexdd> 
    newton_opt<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>,
                                         std::function<complexdd(array::Array<complexdd>)>> solvable,
        array::Array<complexdd>& position,
        complexdd eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on);

template array::Array<complexdd> 
    newton_opt<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, discrepancies::EvalJacob<complexdd, ldouble>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, 
                                         discrepancies::EvalJacob<complexdd, ldouble>> solvable,
        array::Array<complexdd>& position,
        complexdd eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on);    


// Armijo backtracking line search

// template float
//     armijoBacktrackingLS<float, float, std::function<float(array::Array<float>)>, std::function<float(array::Array<float>)>>(
//         const discrepancies::NonlinearSolvable<float, float, std::function<float(array::Array<float>)>,
//                                                std::function<float(array::Array<float>)>>& solvable,
//         array::Array<float> func_vals, array::Array<float> jacobian,
//         array::Array<float> init_params, array::Array<float> increment,
//         float alpha, float rho, float c, unsigned int iter_max);

// template float
//     armijoBacktrackingLS<float, float, discrepancies::EvalFunc<float, float>, discrepancies::EvalJacob<float, float>>(
//         const discrepancies::NonlinearSolvable<float, float, discrepancies::EvalFunc<float, float>, 
//                                                discrepancies::EvalJacob<float, float>>& solvable,
//         array::Array<float> func_vals, array::Array<float> jacobian,
//         array::Array<float> init_params, array::Array<float> increment,
//         float alpha, float rho, float c, unsigned int iter_max);

// template double
//     armijoBacktrackingLS<double, double, std::function<double(array::Array<double>)>, std::function<double(array::Array<double>)>>(
//         const discrepancies::NonlinearSolvable<double, double, std::function<double(array::Array<double>)>,
//                                                std::function<double(array::Array<double>)>>& solvable,
//         array::Array<double> func_vals, array::Array<double> jacobian,
//         array::Array<double> init_params, array::Array<double> increment,
//         double alpha, double rho, double c, unsigned int iter_max);

// template double 
//     armijoBacktrackingLS<double, double, discrepancies::EvalFunc<double, double>, discrepancies::EvalJacob<double, double>>(
//         const discrepancies::NonlinearSolvable<double, double, discrepancies::EvalFunc<double, double>, 
//                                                discrepancies::EvalJacob<double, double>>& solvable,
//         array::Array<double> func_vals, array::Array<double> jacobian,
//         array::Array<double> init_params, array::Array<double> increment,
//         double alpha, double rho, double c, unsigned int iter_max);

// template ldouble
//     armijoBacktrackingLS<ldouble, ldouble, std::function<ldouble(array::Array<ldouble>)>, std::function<ldouble(array::Array<ldouble>)>>(
//         const discrepancies::NonlinearSolvable<ldouble, ldouble, std::function<ldouble(array::Array<ldouble>)>,
//                                                std::function<ldouble(array::Array<ldouble>)>>& solvable,
//         array::Array<ldouble> func_vals, array::Array<ldouble> jacobian,
//         array::Array<ldouble> init_params, array::Array<ldouble> increment,
//         ldouble alpha, ldouble rho, ldouble c, unsigned int iter_max);

// template ldouble
//     armijoBacktrackingLS<ldouble, ldouble, discrepancies::EvalFunc<ldouble, ldouble>, discrepancies::EvalJacob<ldouble, ldouble>>(
//         const discrepancies::NonlinearSolvable<ldouble, ldouble, discrepancies::EvalFunc<ldouble, ldouble>, 
//                                                discrepancies::EvalJacob<ldouble, ldouble>>& solvable,
//         array::Array<ldouble> func_vals, array::Array<ldouble> jacobian,
//         array::Array<ldouble> init_params, array::Array<ldouble> increment,
//         ldouble alpha, ldouble rho, ldouble c, unsigned int iter_max);

template complexf
    armijoBacktrackingLS<complexf, float, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        discrepancies::NonlinearSolvable<complexf, float, std::function<complexf(array::Array<complexf>)>,
                                               std::function<complexf(array::Array<complexf>)>>& solvable,
        array::Array<complexf> func_vals, array::Array<complexf> jacobian,
        array::Array<complexf> init_params, array::Array<complexf> increment,
        complexf alpha, complexf rho, complexf c, uint iter_max);    

template complexf
    armijoBacktrackingLS<complexf, float, discrepancies::EvalFunc<complexf, float>, discrepancies::EvalJacob<complexf, float>>(
        discrepancies::NonlinearSolvable<complexf, float, discrepancies::EvalFunc<complexf, float>,
                                               discrepancies::EvalJacob<complexf, float>>& solvable,
        array::Array<complexf> func_vals, array::Array<complexf> jacobian,
        array::Array<complexf> init_params, array::Array<complexf> increment,
        complexf alpha, complexf rho, complexf c, uint iter_max);    

template complexd
    armijoBacktrackingLS<complexd, double, std::function<complexd(array::Array<complexd>)>, std::function<complexd(array::Array<complexd>)>>(
        discrepancies::NonlinearSolvable<complexd, double, std::function<complexd(array::Array<complexd>)>,
                                               std::function<complexd(array::Array<complexd>)>>& solvable,
        array::Array<complexd> func_vals, array::Array<complexd> jacobian,
        array::Array<complexd> init_params, array::Array<complexd> increment,
        complexd alpha, complexd rho, complexd c, uint iter_max);    

template complexd
    armijoBacktrackingLS<complexd, double, discrepancies::EvalFunc<complexd, double>, discrepancies::EvalJacob<complexd, double>>(
        discrepancies::NonlinearSolvable<complexd, double, discrepancies::EvalFunc<complexd, double>,
                                               discrepancies::EvalJacob<complexd, double>>& solvable,
        array::Array<complexd> func_vals, array::Array<complexd> jacobian,
        array::Array<complexd> init_params, array::Array<complexd> increment,
        complexd alpha, complexd rho, complexd c, uint iter_max);    

template complexdd
    armijoBacktrackingLS<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>,
                                               std::function<complexdd(array::Array<complexdd>)>>& solvable,
        array::Array<complexdd> func_vals, array::Array<complexdd> jacobian,
        array::Array<complexdd> init_params, array::Array<complexdd> increment,
        complexdd alpha, complexdd rho, complexdd c, uint iter_max);    

template complexdd
    armijoBacktrackingLS<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, discrepancies::EvalJacob<complexdd, ldouble>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, 
                                               discrepancies::EvalJacob<complexdd, ldouble>>& solvable,
        array::Array<complexdd> func_vals, array::Array<complexdd> jacobian,
        array::Array<complexdd> init_params, array::Array<complexdd> increment,
        complexdd alpha, complexdd rho, complexdd c, uint iter_max);    

} // namespace gallite::optimize