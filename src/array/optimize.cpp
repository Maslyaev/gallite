#include <vector>
#include <map>
#include <iostream>

#include <complex>
#include <algorithm>
#include <functional>
#include <math.h>

#include "types.hpp"

#include "array/array.hpp"
#include "array/linalg.hpp"
#include "array/optimize.hpp"

#include "basisfunc/prod.hpp"

#include "core/discrepancies.hpp"


namespace gallite::optimize{

using namespace gallite::types;

constexpr ldouble PI = 3.14159265358979323846264338327950288L;

template <typename T>
T getPI()
{
    return static_cast<T> (PI);
}

// Add here virtual class and some case-specific children
template <typename T>
T InitPosGenerator<T>::operator()(const luint root_ord, const luint order) const
{
    UNUSED(root_ord); UNUSED(order);
    return static_cast <T> (0.);
}


template <typename T>
T LegendrePolyInitPos<T>::operator()(const luint root_ord, const luint order) const
{
    return std::cos(getPI<T>() * (T(4.) * T(root_ord) - T(1.)) / (T(4.)*T(order) + T(2.)));
}


template <typename T>
T newton_opt(const std::function<T(T)>& func,
             const std::function<T(T)>& deriv,
             T position,
             real_type_t<T> eps, uint epochs_max)
{
    for (uint epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        if (std::abs(func(position)) < eps)
        {
            break;
        }

        position = position - func(position)/deriv(position); // TODO: implement complex->real conversion
    }
    return position;
}


// Refactor to retrun NewtonOptResult with solution, converged_flag, iterations, residual_norm
template <typename T, typename G, typename discrepancy_type, typename jacob_type>
array::Array<T> newton_opt(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                           array::Array<T>& position,
                           real_type_t<T> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
                           bool use_reference, const array::Array<T>& reference_position
                           )
{
    luint f_size = luint(solvable.fsize);
    array::Array<T> discrep_val(f_size);
    array::Array<T> new_discrep_val(f_size);
    array::Array<T> old_position(f_size);
    array::Array<T> jacobian({f_size, f_size});

    std::cout << "Running solution with levenberg-marquardt mode activ. flag: "
              << int(levenberg_marquardt_on) << ";\n";

    solvable.update();
    solvable.recalcValues(discrep_val, position);
    discrep_val = -discrep_val;

    real_type_t<T> prev_merit = array::norm2(discrep_val, true);

    // std::cout << "------------- initial discrepancies: -------------\n";
    // discrep_val.numpyOutput();

    array::Array<T> lbd, jTj;
    array::Array<T> param_multipl, param_increment;

    real_type_t<T> lambda_val = static_cast<real_type_t<T>>(1E-2);

    for (uint epoch_idx = 0; epoch_idx < epochs_max; epoch_idx++)
    {
        solvable.recalcJacobian(jacobian, position);

        if (levenberg_marquardt_on)
        {
            jTj = jacobian.mmprod(jacobian, true);
            lbd = array::diag(jTj, false) * T(lambda_val);
            jTj = jTj + lbd;

            param_increment = linalg::solve(jTj, array::mvprod(jacobian, discrep_val, true));
        }
        else
        {
            param_increment = linalg::solve(jacobian, discrep_val);
        }

        if (epochs_max != 1)
        {
            param_multipl = solvable.getParamMultipliers(epoch_idx, epochs_max);
            param_increment = param_increment * param_multipl;
        }

        if (armijo_on)
        {
            real_type_t<T> alpha =
                armijoBacktrackingLS<T, G, discrepancy_type, jacob_type>(
                    solvable, discrep_val, jacobian,
                    position, param_increment,
                    real_type_t<T>(1.0), real_type_t<T>(0.5), real_type_t<T>(1E-3), 7);
            param_increment = T(alpha) * param_increment;
        }
        else
        {
            T alpha = T(0.5);
            param_increment = alpha * param_increment;
        }

        std::copy(position.begin(), position.end(), old_position.begin());
        position += param_increment;

        solvable.update();
        solvable.recalcValues(new_discrep_val, position);
        new_discrep_val = -new_discrep_val;

        real_type_t<T> cur_merit = array::norm2(new_discrep_val, true);

        if (!levenberg_marquardt_on || cur_merit < prev_merit)
        {
            discrep_val = new_discrep_val;
            prev_merit = cur_merit;
            lambda_val *= real_type_t<T>(0.5);
        }
        else
        {
            std::copy(old_position.begin(), old_position.end(), position.begin());
            solvable.update();
            lambda_val *= real_type_t<T>(2.0);
        }

        std::cout << " Epoch " << epoch_idx << ' ' << std::sqrt(prev_merit) << '\n';
        if (std::all_of(discrep_val.begin(), discrep_val.end(),
                        [eps](T p){ return std::abs(p) < eps; }))
        {
            break;
        }
    }


    if (use_reference)
    {
        std::cout << "------------- REFERENCE: -------------\n";
        reference_position.numpyOutput();        
    }
    std::cout << "------------- OPTIMIZED PARAMS: -------------\n";
    position.numpyOutput();
    return position;
}

template <typename T, typename G, typename discrepancy_type, typename jacob_type>
real_type_t<T> armijoBacktrackingLS(discrepancies::NonlinearSolvable<T, G, discrepancy_type, jacob_type>& solvable,
                                    array::Array<T>& func_vals, array::Array<T>& jacobian,
                                    array::Array<T>& init_params, array::Array<T>& increment,
                                    real_type_t<T> alpha, real_type_t<T> rho,
                                    real_type_t<T> c, uint iter_max)
{
    array::Array<T> params_new = (T(alpha) * increment) + init_params;
    array::Array<T> func_vals_neg = - func_vals;
    array::Array<T> func_vals_incremented = - func_vals;

    solvable.update();

    solvable.recalcValues(func_vals_incremented, params_new);

    array::Array<T> linear_shift = array::mvprod(jacobian, increment, false);
    real_type_t<T> merit_grad_dir = 2. * c * std::real(func_vals_neg.vvprod(linear_shift)); // array::mvprod(jacobian, linear_shift, false);
    real_type_t<T> fv_norm = array::norm2(func_vals_neg, true);

    uint reached_iter = 0;
    for (uint iter_idx = 0; iter_idx < iter_max; iter_idx++)
    {
        real_type_t<T> shifted_merit = array::norm2(func_vals_incremented, true);
        real_type_t<T> to_comp = fv_norm + alpha * merit_grad_dir;

        reached_iter = iter_idx;
        if (shifted_merit <= to_comp || iter_idx == iter_max - 1)
            break;
        
        alpha = rho * alpha;
        params_new = (T(alpha) * increment) + init_params;

        solvable.update();
        solvable.recalcValues(func_vals_incremented, params_new);
    }
    std::cout << "In armijo search: selected alpha = " << alpha << ", selected after iters: " << reached_iter << '\n'; 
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
                         complexf position, float eps, uint epochs_max);


template complexd 
    newton_opt<complexd>(const std::function<complexd(complexd)>& func,
                         const std::function<complexd(complexd)>& deriv,
                         complexd position, double eps, uint epochs_max);
                                     

template complexdd 
    newton_opt<complexdd>(const std::function<complexdd(complexdd)>& func,
                          const std::function<complexdd(complexdd)>& deriv,
                          complexdd position, ldouble eps, uint epochs_max);                                             
              

// Newton-Rapson method for solving non-linear equations: implementation for R^{n} -> R^{n}

template array::Array<complexf> 
    newton_opt<complexf, float, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        discrepancies::NonlinearSolvable<complexf, float, std::function<complexf(array::Array<complexf>)>,
                                         std::function<complexf(array::Array<complexf>)>>& solvable,
        array::Array<complexf>& position,
        real_type_t<complexf> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
        bool use_reference, const array::Array<complexf>& reference_position);

template array::Array<complexf> 
    newton_opt<complexf, float, discrepancies::EvalFunc<complexf, float>, discrepancies::EvalJacob<complexf, float>>(
        discrepancies::NonlinearSolvable<complexf, float, discrepancies::EvalFunc<complexf, float>,
                                         discrepancies::EvalJacob<complexf, float>>& solvable,
        array::Array<complexf>& position,
        real_type_t<complexf> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
        bool use_reference, const array::Array<complexf>& reference_position);    


template array::Array<complexd> 
    newton_opt<complexd, double, std::function<complexd(array::Array<complexd>)>, std::function<complexd(array::Array<complexd>)>>(
        discrepancies::NonlinearSolvable<complexd, double, std::function<complexd(array::Array<complexd>)>,
                                         std::function<complexd(array::Array<complexd>)>>& solvable,
        array::Array<complexd>& position,
        real_type_t<complexd> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
        bool use_reference, const array::Array<complexd>& reference_position);

template array::Array<complexd> 
    newton_opt<complexd, double, discrepancies::EvalFunc<complexd, double>, discrepancies::EvalJacob<complexd, double>>(
        discrepancies::NonlinearSolvable<complexd, double, discrepancies::EvalFunc<complexd, double>,
                                         discrepancies::EvalJacob<complexd, double>>& solvable,
        array::Array<complexd>& position,
        real_type_t<complexd> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
        bool use_reference, const array::Array<complexd>& reference_position);    

template array::Array<complexdd> 
    newton_opt<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>,
                                         std::function<complexdd(array::Array<complexdd>)>>& solvable,
        array::Array<complexdd>& position,
        real_type_t<complexdd> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
        bool use_reference, const array::Array<complexdd>& reference_position);

template array::Array<complexdd> 
    newton_opt<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, discrepancies::EvalJacob<complexdd, ldouble>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, 
                                         discrepancies::EvalJacob<complexdd, ldouble>>& solvable,
        array::Array<complexdd>& position,
        real_type_t<complexdd> eps, uint epochs_max, bool levenberg_marquardt_on, bool armijo_on,
        bool use_reference, const array::Array<complexdd>& reference_position);    


// Armijo backtracking line search

template float
    armijoBacktrackingLS<complexf, float, std::function<complexf(array::Array<complexf>)>, std::function<complexf(array::Array<complexf>)>>(
        discrepancies::NonlinearSolvable<complexf, float, std::function<complexf(array::Array<complexf>)>,
                                               std::function<complexf(array::Array<complexf>)>>& solvable,
        array::Array<complexf>& func_vals, array::Array<complexf>& jacobian,
        array::Array<complexf>& init_params, array::Array<complexf>& increment,
        real_type_t<complexf> alpha, real_type_t<complexf> rho,
        real_type_t<complexf> c, uint iter_max);    

template float
    armijoBacktrackingLS<complexf, float, discrepancies::EvalFunc<complexf, float>, discrepancies::EvalJacob<complexf, float>>(
        discrepancies::NonlinearSolvable<complexf, float, discrepancies::EvalFunc<complexf, float>,
                                               discrepancies::EvalJacob<complexf, float>>& solvable,
        array::Array<complexf>& func_vals, array::Array<complexf>& jacobian,
        array::Array<complexf>& init_params, array::Array<complexf>& increment,
        real_type_t<complexf> alpha, real_type_t<complexf> rho,
        real_type_t<complexf> c, uint iter_max);    

template double
    armijoBacktrackingLS<complexd, double, std::function<complexd(array::Array<complexd>)>, std::function<complexd(array::Array<complexd>)>>(
        discrepancies::NonlinearSolvable<complexd, double, std::function<complexd(array::Array<complexd>)>,
                                               std::function<complexd(array::Array<complexd>)>>& solvable,
        array::Array<complexd>& func_vals, array::Array<complexd>& jacobian,
        array::Array<complexd>& init_params, array::Array<complexd>& increment,
        real_type_t<complexd> alpha, real_type_t<complexd> rho,
        real_type_t<complexd> c, uint iter_max);    

template double
    armijoBacktrackingLS<complexd, double, discrepancies::EvalFunc<complexd, double>, discrepancies::EvalJacob<complexd, double>>(
        discrepancies::NonlinearSolvable<complexd, double, discrepancies::EvalFunc<complexd, double>,
                                               discrepancies::EvalJacob<complexd, double>>& solvable,
        array::Array<complexd>& func_vals, array::Array<complexd>& jacobian,
        array::Array<complexd>& init_params, array::Array<complexd>& increment,
        real_type_t<complexd> alpha, real_type_t<complexd> rho,
        real_type_t<complexd> c, uint iter_max);    

template ldouble
    armijoBacktrackingLS<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>, std::function<complexdd(array::Array<complexdd>)>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, std::function<complexdd(array::Array<complexdd>)>,
                                               std::function<complexdd(array::Array<complexdd>)>>& solvable,
        array::Array<complexdd>& func_vals, array::Array<complexdd>& jacobian,
        array::Array<complexdd>& init_params, array::Array<complexdd>& increment,
        real_type_t<complexdd> alpha, real_type_t<complexdd> rho,
        real_type_t<complexdd> c, uint iter_max);    

template ldouble
    armijoBacktrackingLS<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, discrepancies::EvalJacob<complexdd, ldouble>>(
        discrepancies::NonlinearSolvable<complexdd, ldouble, discrepancies::EvalFunc<complexdd, ldouble>, 
                                               discrepancies::EvalJacob<complexdd, ldouble>>& solvable,
        array::Array<complexdd>& func_vals, array::Array<complexdd>& jacobian,
        array::Array<complexdd>& init_params, array::Array<complexdd>& increment,
        real_type_t<complexdd> alpha, real_type_t<complexdd> rho,
        real_type_t<complexdd> c, uint iter_max);    

} // namespace gallite::optimize