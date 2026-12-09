from ctypes import PyDLL, cdll, py_object, c_int
import warnings
import os

os.environ.update({
    "OMP_NUM_THREADS": "28",
    "OMP_PROC_BIND": "true",
    "OMP_PLACES": "cores",
    "OMP_DYNAMIC": "false"
})

from scipy.integrate import solve_ivp

import numpy as np
import matplotlib.pyplot as plt

libc = PyDLL('/home/mikemaslyaev/Documents/gallite/libgallite.so')
# libc.initialize_omp()

full_test = True

def test_const_diff(grid: np.ndarray) -> dict:
    coeff = 0.1
    equation = [{'dudt': {'coeff': 1., 'dudt': [[1,],], 'var': [[0,],], 'pow': [1,]}, 
                 'const':  {'coeff': coeff, 'const': [[0,],], 'var': [[0,],], 'pow': [0,]}},]
    
    ic_loc, ic_val = 0., 1.3
    if not np.isclose(ic_loc, grid[0]):
        warnings.warn('Grid does not match IC')
    
    bop = [{'bnd_loc': {'t': ic_loc}, 'bnd_op': {'coeff': 1, 'var': 0, 'u': None, 'pow': 1}, 'bnd_val': ic_val},]
    referece = ic_val - coeff * grid
    return equation, bop, referece 


def test_vanishing_coeff(grid: np.ndarray) -> dict:
    equation = [{'cos*dxdt': {'coeff': lambda t: np.cos(t), 'dudt': [[1,],], 'var': [[0,],], 'pow': [1,]},
                 'sin*x':    {'coeff': lambda t: np.sin(t), 'const': [[0,],], 'var': [[0,],], 'pow': [1,]},
                 'const':    {'coeff': -1, 'const': [[0,],], 'var': [[0,],], 'pow': [0,]}}]
    
    ic_loc, ic_val = 0., 1.3    
    bop = [{'bnd_loc': {'t': ic_loc}, 'bnd_op': {'coeff': 1, 'var': 0, 'u': None, 'pow': 1}, 'bnd_val': ic_val},]
    
    reference = np.sin(grid) + 1.3 * np.cos(grid)    
    return equation, bop, reference


def test_func_on_func(grid: np.ndarray) -> dict:
    C1 = 1
    reference = 2*np.arctan(C1*np.exp(grid)) - np.pi/2.

    equation = [{'dudt': {'coeff': 1., 'dudt': [[1,],], 'var': [[0,],], 'pow': [1,]},
                 '-cos(u)' : {'coeff': 1., 'dudt': [[0,],], 'var': [[0,],], 'pow': [np.cos,]}}] 

    bop = [{'bnd_loc': {'t': 0.}, 'bnd_op': {'coeff': 1, 'var': 0, 'u': None, 'pow': 1}, 'bnd_val': np.pi/2. + 0.2},]

    return equation, bop, reference

def numeric_lv(grid: np.ndarray, init: list, alpha: float, beta: float, gamma: float, delta: float):
    def lv(t, z, a, b, c, d):
        x, y = z
        return [a*x - b*x*y, -c*y + d*x*y]
    
    return solve_ivp(lv, [grid[0], grid[-1]], init, args=(alpha, beta, gamma, delta), t_eval=grid)

def test_lv(grid: np.ndarray) -> dict:
    bnd_u = 4.; bnd_v = 2.
    alpha = 1.; beta = 1.; gamma = 1.; delta = 1.
    reference = numeric_lv(grid, [bnd_u, bnd_v], alpha, beta, gamma, delta).y

    equation = [{'dudt':            {'coeff': 1.,    'term': [[1,],],      'var': [[0,],],     'pow': [1,]},
                 '- alpha * u' :    {'coeff': -alpha, 'term': [[0,],],      'var': [[0,],],     'pow': [1,]},
                 '+ beta * u * v' : {'coeff': beta,  'term': [[0,], [0,]], 'var': [[0,],[1,]], 'pow': [1, 1]}},
                {'dvdt':             {'coeff': 1.,     'term': [[1,],],      'var': [[1,],],     'pow': [1,]},
                 '+ gamma * v' :     {'coeff': gamma,  'term': [[0,],],      'var': [[1,],],     'pow': [1,]},
                 '- delta * u * v' : {'coeff': -delta,  'term': [[0,], [0,]], 'var': [[0,],[1,]], 'pow': [1, 1]}}]

    bop = [{'bnd_loc': {'t': 0.}, 'bnd_op': {'coeff': 1, 'var': 1, 'u': None, 'pow': 1}, 'bnd_val': bnd_v},
           {'bnd_loc': {'t': 0.}, 'bnd_op': {'coeff': 1, 'var': 0, 'v': None, 'pow': 1}, 'bnd_val': bnd_u}]
    
    return equation, bop, reference

if __name__ == "__main__":

    if full_test:
        my_func = getattr(libc, 'galliteSolve')
        my_func.argtypes = [py_object, py_object, py_object, py_object, py_object]
        my_func.restype = py_object

        # test_equation_1 = [{'dudt': {'coeff': 1., 'dudt': [[1,],], 'var': [[0,],], 'pow': [1,]}, 
        #                     'const':  {'coeff': 0.1, 'const': [[0,],], 'var': [[0,],], 'pow': [0,]}},]
        
        # test_equation_2 = [{'cos*dxdt': {'coeff': lambda t: np.cos(t), 'dudt': [[1,],], 'var': [[0,],], 'pow': [1,]}, 
        #                     'sin*x':    {'coeff': lambda t: np.sin(t), 'const': [[0,],], 'var': [[0,],], 'pow': [1,]},
        #                     'const':    {'coeff': -1, 'const': [[0,],], 'var': [[0,],], 'pow': [0,]}}]        

        # test_equation_3 = [{'dudt': {'coeff': 1., 'dudt': [[1,],], 'var': [[0,],], 'pow': [1,]},
        #                     '-cos(u)' : {'coeff': 0.1, 'dudt': [[0,],], 'var': [[0,],], 'pow': [np.cos,]}}] # anaytical solution is ... convoluded


        # test_bop_2 = [{'bnd_loc': {'t': 0.}, 'bnd_op': {'coeff': 1, 'var': 0, 'u': None, 'pow': 1}, 'bnd_val': 0.4},]

        PROBLEM_ID = 3

        exp = 9 # 9 # 6
        grid = np.linspace(0, 5*np.pi, 2**(exp), True)
        tests = [test_const_diff, test_vanishing_coeff, test_func_on_func, test_lv]
        test_equation, test_bop, reference = tests[PROBLEM_ID](grid)

        n_freq = 42 #2**(exp) if exp < 6.1 else 24

        params = {'n_frequencies'          : n_freq, # 32,
                  'levenberg_marquardt_on' : 1,
                  'armijo_on'              : 1,
                  'heaviside_components'   : 0,
                  'epochs_max'             : 400,
                  'legendre_poly_ord'      : 3,
                  'apriori_as_initials'    : 0}

        
        if reference.ndim == 2:
            ref_arg = [reference[i, ...] for i in range(reference.shape[0])]
        else:
            ref_arg = [reference,]

        test_solution = my_func(test_equation, grid, test_bop, params, ref_arg)
        print(len(test_solution), len(test_solution[0]), len(test_solution[1]), test_solution[0][0].shape)

        if np.ndim(reference) == 2:
            a2_u = ((reference[0, -1] - reference[0, -2]) / (grid[1] - grid[0]) - (reference[0, 1] - reference[0, 0]) / 
                    (grid[1] - grid[0]))/(grid[-1] - grid[0])
            a2_v = ((reference[1, -1] - reference[1, -2]) / (grid[1] - grid[0]) - (reference[1, 1] - reference[1, 0]) / 
                    (grid[1] - grid[0]))/(grid[-1] - grid[0])
            a1_u = (reference[0, -1] - reference[0, 0]) / (grid[-1] - grid[0]) - a2_u * (grid[-1] - grid[0]) / 2.
            a1_v = (reference[1, -1] - reference[1, 0]) / (grid[-1] - grid[0]) - a2_v * (grid[-1] - grid[0]) / 2.

            print("Mean error: {} & {}, err at the trajectory end: {} & {}".format(np.mean(np.abs(reference[0, ...] - (test_solution[0][0] +
                                                                                                                       test_solution[1][0]))),
                                                                                   np.mean(np.abs(reference[1, ...] - (test_solution[0][1] +
                                                                                                                       test_solution[1][1]))), 
                                                                                   np.abs(reference[0, -1] - (test_solution[0][0] +
                                                                                                              test_solution[1][0])[-1]),
                                                                                   np.abs(reference[1, -1] - (test_solution[0][1] +
                                                                                                              test_solution[1][1])[-1])))             
            plt.plot(grid, reference[0, ...], '--', color = 'r')
            plt.plot(grid, (test_solution[0][0] + test_solution[1][0]), '-', color = 'r')
            plt.plot(grid, test_solution[0][0], '*', alpha=0.5, color = 'r')
            plt.plot(grid, test_solution[1][0], 'o', alpha=0.5, color = 'r')
            # plt.plot(grid, a1_u * grid + a2_u * grid**2 / 2., 'o', alpha=0.5, color = 'maroon')


            if len(test_solution[0]) > 1:
                plt.plot(grid, reference[1, ...], '--', color = 'b')
                plt.plot(grid, (test_solution[0][1] + test_solution[1][1]), '-', color = 'b')
                plt.plot(grid, test_solution[0][1], '*', alpha=0.5, color = 'b')
                plt.plot(grid, test_solution[1][1], 'o', alpha=0.5, color = 'b')
                # plt.plot(grid, a1_v * grid + a2_v * grid**2 / 2., 'o', alpha=0.5, color = 'navy')


            plt.show()

            fftfreqs = np.fft.fftfreq(n=grid.size, d=grid[1] - grid[0])
            fft_u = np.fft.fft(reference[0, ...] - a1_u * grid + a2_u * grid**2 / 2.)
            fft_v = np.fft.fft(reference[1, ...] - a1_v * grid + a2_v * grid**2 / 2.)

            plt.scatter(fftfreqs, np.abs(fft_u), color = 'r')
            plt.scatter(fftfreqs, np.abs(fft_u), color = 'b')
            plt.show()
            # print(f'a1_u: {}, a2')
        else:
            print("Mean error: {}, err at the trajectory end: {}".format(np.mean(np.abs(reference - (test_solution[0][0] + test_solution[1][0]))), 
                                                                        np.abs(reference[-1] - (test_solution[0][0] + test_solution[1][0])[-1])))            
            plt.plot(grid, reference[...], '--', color = 'k')
            plt.plot(grid, (test_solution[0][0] + test_solution[1][0]), '-', color = 'r')
            plt.plot(grid, test_solution[0][0], '*', alpha=0.5, color = 'r')
            plt.plot(grid, test_solution[1][0], 'o', alpha=0.5, color = 'r')
            plt.grid(alpha=0.5)
            plt.show()             


    else:
        my_func = getattr(libc, 'test_add_numbers')
        my_func.argtypes = [py_object, py_object]
        my_func.restype = py_object

        print(my_func(1, 2))