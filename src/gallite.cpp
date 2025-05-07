#include <Python.h>
#include <complex>
#include <vector>
#include <functional>
#include <iostream>
#include <type_traits>

#include "array/array.hpp"

#include "core/operator.hpp"
#include "core/onfunc.hpp"
#include "core/equation.hpp"
#include "core/integrate.hpp"

#include "pythontools/pythonmisc.hpp"
#include "pythontools/pyloaders.hpp"

#ifndef complexf
#define complexf std::complex<float>
#endif

#ifndef complexd
#define complexd std::complex<double>
#endif

#ifndef complexdd
#define complexdd std::complex<long double>
#endif

namespace gallite{

// #ifdef __cplusplus
// extern "C" {
// #endif

// #ifdef GALLITE_MODULE

// PyGallite_Solve_RETURN PyGallite_Solve PyGallite_Solve_PROTO; // static 

// #else

// void **PyGallite_API; // static 

// // IMPLEMENT CAPSULE IMPORT

// static int import_pyGallite(void)
// {
//     PyGallite_API = (void **)PyCapsule_Import("gallite._C_API", 0);
//     return (PyGallite_API != NULL) ? 0 : -1;    
// }

// #endif

// #ifdef __cplusplus
// }
// #endif

// template <typename T, typename G>
// static PyTypeObject solutionType = {
//     PyVarObject_HEAD_INIT(&PyType_Type, 0), // IS COMA NEEDED HERE?
//     sizeof()
// };


void parseTermDictElem(PyObject* pylist, std::pair<int, std::vector<std::vector<int>>>& term_info) // maybe, switch to unsigned int?
{
    Py_ssize_t psize = PyList_Size(pylist);
    term_info.second.clear();
    term_info.second.reserve(int(psize));

    PyObject *factor_list, *arg_val;

    for (Py_ssize_t tidx = 0; tidx < psize; tidx++)
    {
        factor_list = PyList_GetItem(pylist, tidx);
        if (!factor_list || !PyList_Check(factor_list))
        {
            Py_DecRef(factor_list); Py_DecRef(arg_val);

            term_info = std::make_pair(0, std::vector<std::vector<int>>());
            return void();
        }

        Py_ssize_t factor_psize = PyList_Size(factor_list);
        std::vector<int> factor_info;
        factor_info.reserve(int(factor_psize));     

        for (Py_ssize_t fidx = 0; fidx < factor_psize; fidx++)
        {
            arg_val = PyList_GetItem(factor_list, fidx);
            if (!factor_list || !PyLong_Check(arg_val))
            {
                Py_DecRef(arg_val); Py_DecRef(factor_list);
                term_info = std::make_pair(0, std::vector<std::vector<int>>());
                return void();
            }
            factor_info.push_back(static_cast <int> (PyLong_AsLong(arg_val)));
        }
        term_info.second.push_back(factor_info);
    }

    Py_DecRef(arg_val); Py_DecRef(factor_list);
}


template <typename T, typename G>
std::pair<int, std::vector<equation::Factor<T, G>>> formFactors(std::vector<std::vector<int>> vars, // Switch elsewhere to int?
                                                                std::vector<std::vector<int>> term_deriv_axes,
                                                                std::vector<int> powers,
                                                                std::vector<onfunc::GenericFuncOnFunc<T>> funcs_on_funcs)
{
    int vsize = vars.size();
    if (vsize != term_deriv_axes.size() || vsize != powers.size() || vsize != funcs_on_funcs.size())
    {
        std::cout << "Error! Term defined with inconsistent number of Factor-obj constructor arguments.\n";
        return std::make_pair(0, std::vector<equation::Factor<T, G>>());
    }

    std::vector<equation::Factor<T, G>> res;
    res.reserve(vsize);
    // equation::Factor<T, G> created_factor();
    for (int idx = 0; idx < vsize; idx++)
    {
        equation::Factor<T, G> created_factor(vars[idx], term_deriv_axes[idx], powers[idx], funcs_on_funcs[idx]);
        res.push_back(created_factor);
    }
    return std::make_pair(1, res);
}


std::pair<int, int> getANNCounts(PyObject* ann)
{
    int inputs, outputs;
    // Assume, that ann is passed as torch.nn.Sequential or torch.nn.ModuleList 

    PyObject* layer;
    layer = PyObject_GetItem(ann, PyLong_FromLong(0));
    inputs = PyLong_AsLong( PyObject_GetAttrString(layer, (const char*) "in_features") );

    Py_ssize_t last_elem_idx = PyObject_Length(ann) - 1;
    layer = PyObject_GetItem(ann, PyLong_FromSsize_t(last_elem_idx));
    outputs = PyLong_AsLong( PyObject_GetAttrString(layer, (const char*) "out_features") );

    Py_DecRef(layer);
    return std::make_pair(inputs, outputs);
}


template <typename T, typename G>
std::pair<int, equation::Term<T, G>> termFromPythonic(PyObject* term_pydict, 
                                                      PyObject* numpy,
                                                      PyObject* torch)
{
    using gallite::onfunc::identityMap;

    std::pair<int, std::vector<std::vector<int>>> vars;
    std::pair<int, std::vector<std::vector<int>>> term_deriv_axes;
    std::vector<int> powers;
    std::vector<onfunc::GenericFuncOnFunc<T>> funcs_on_funcs;

    std::pair<T, std::function<T(G)>> coeff;

    PyObject* pyvars = PyDict_GetItemString(term_pydict, (const char*) "var");
    Py_ssize_t psize = PyList_Size(pyvars);

    int size(psize);

    Py_ssize_t pos = 0; 
    PyObject *key, *value;
    char* key_str;

    while (PyDict_Next(term_pydict, &pos, &key, &value)) 
    {
        key_str = PyBytes_AsString(PyUnicode_AsEncodedString(key, "utf-8", "ERROR"));
        if (!strcmp(key_str, (char*) "coeff"))
        {
            std::function<T(G)> ones_func = std::function<T(G)>([](G arg){return T(1.);});
            if (PyLong_Check(value))
            {
                coeff = std::make_pair( T(PyLong_AsLong(value)), ones_func );
            }
            else if (PyFloat_Check(value))
            {
                coeff = std::make_pair( T(PyFloat_AsDouble(value)), ones_func );
            }
            else if (PyCallable_Check(value))
            {

                coeff = std::make_pair( T(1.), 
                    std::function<T(G)>([pyeval = value](G arg)
                                        {if constexpr (std::is_same_v<G, float> || std::is_same_v<G, double> || std::is_same_v<G, long double>)
                                            return pythontools::pyComplex_AsTrueCComplex<T>(PyObject_CallOneArg(pyeval,
                                                                                            PyFloat_FromDouble(arg)));
                                         else
                                            return pythontools::pyComplex_AsTrueCComplex<T>(PyObject_CallOneArg(pyeval,
                                                                                            pythontools::floatOrComplexToPythoic<G>(arg)));})); // Introduce pythonic eval function
            }
            else
            {
                std::cout << "Incorrect form of coefficients, set coeff as ones." << '\n';
                coeff = std::make_pair( T(1.), ones_func);
            }
        }
        else if (!strcmp(key_str, (char*) "var"))
        {
            parseTermDictElem(value, vars);
            if (!vars.first)
                return std::make_pair(0, equation::Term<T, G>());
        }
        else if (!strcmp(key_str, (char*) "pow"))
        {
            continue;
        }
        else
        {
            parseTermDictElem(value, term_deriv_axes);
            if (!term_deriv_axes.first)
                return std::make_pair(0, equation::Term<T, G>());
        }
    }
    Py_DecRef(key); Py_DecRef(value);

    PyObject *term_pows, *separate_pow;
    term_pows = PyDict_GetItemString(term_pydict, (const char *) "pow");
    Py_ssize_t powsize = PyList_Size(term_pows);
    powers.reserve(int(powsize)); funcs_on_funcs.reserve(int(powsize));

    PyObject *numpy_ufunc, *torch_modulelist, *torch_sequential;
    numpy_ufunc = PyDict_GetItemString(numpy, (const char *) "ufunc");
    torch_modulelist = PyDict_GetItemString(torch, (const char *) "nn");
    torch_sequential = PyDict_GetItemString(torch_modulelist, (const char *) "Sequential");
    torch_modulelist = PyDict_GetItemString(torch_modulelist, (const char *) "ModuleList");

    for (Py_ssize_t pidx = 0; pidx < powsize; pidx++)
    {
        separate_pow = PyList_GetItem(term_pows, pidx);
        if (!separate_pow)
        {
            Py_DecRef(term_pows); Py_DecRef(separate_pow);
            Py_DecRef(term_pydict); Py_DecRef(pyvars);
            Py_DecRef(torch_sequential); Py_DecRef(torch_modulelist); Py_DecRef(numpy_ufunc);
            std::cout << "ERROR in getting power objects (funcs or constants from a term), returning empty factor object.";
            return std::make_pair(0, equation::Term<T, G>());
        }

        if (PyLong_Check(separate_pow))
        {
            powers.push_back(static_cast <int> (PyLong_AsLong(separate_pow)));
            funcs_on_funcs.push_back(identityMap<T>(vars.second[pidx],
                                                       term_deriv_axes.second[pidx]));
        }
        else if (PyObject_IsInstance(separate_pow, numpy_ufunc))
        {
            onfunc::NumpyUfuncOnFunc<T> np_onfunc(vars.second[pidx], term_deriv_axes.second[pidx], 
                                                     separate_pow, numpy, false);
            powers.push_back(1);
            funcs_on_funcs.push_back(np_onfunc);
        }
        else if (PyObject_IsInstance(separate_pow, torch_sequential) || 
                 PyObject_IsInstance(separate_pow, torch_modulelist))
        {
            // Figure out detection of inputs and outputs
            int output_idx(0);

            std::pair<int, int> inp_outp = getANNCounts(separate_pow);
            pyonfuncs::TorchNNFunc<T> nn_container(separate_pow, torch, inp_outp.first, inp_outp.second);
            onfunc::TorchFuncOnFunc<T> torch_onfunc(vars.second[pidx], term_deriv_axes.second[pidx],
                                                       nn_container, output_idx, false); // TODO: fix output_idx

            powers.push_back(1);
            funcs_on_funcs.push_back(torch_onfunc);
        }
    }

    std::pair<int, std::vector<equation::Factor<T, G>>> factors = formFactors<T, G>(vars.second, term_deriv_axes.second, 
                                                                                    powers, funcs_on_funcs);
    if (factors.first)
        return std::make_pair(1, equation::Term<T, G>(factors.second, coeff));
    else
        return std::make_pair(0, equation::Term<T, G>());

}

template <typename T, typename G>
const std::pair<int, std::vector<equation::Equation<T, G>>> errorEquationsCreation()
{
    return std::make_pair(0, std::vector<equation::Equation<T, G>>());
}

template <typename T, typename G>
std::pair<int, std::vector<equation::Equation<T, G>>> prepareEquations(PyObject* system_pylist,
                                                                       PyObject* numpy,
                                                                       PyObject* torch)
{
    if (!PyList_Check(system_pylist))
    {
        Py_DecRef(system_pylist);
        std::cout << "Error occured during term parsing stage, got no python equation object.\n";
        return errorEquationsCreation<T, G>();
    }

    Py_ssize_t psize = PyList_Size(system_pylist);
    int eq_count(psize);
    
    std::vector<equation::Equation<T, G>> equations;
    equations.reserve(eq_count);

    // Fix loop over equations and their construction

    PyObject* equation_dict;
    for (Py_ssize_t idx = 0; idx < psize; idx++)
    {
        equation_dict = PyList_GetItem(system_pylist, idx);
        if (!equation_dict || PyDict_Check(equation_dict))
        {
            Py_DecRef(equation_dict);
            Py_DecRef(system_pylist);
            std::cout << "Error occured during term parsing stage, expected dict, got other (or no) object.\n";
            return errorEquationsCreation<T, G>();
        }

        // Looping over terms of the equation
        PyObject *tkey, *tdict;
        Py_ssize_t pos = 0;

        int success;
        std::vector<equation::Term<T,G>> terms; equation::Term<T, G> generated_term;
        terms.reserve(int( PyDict_Size(equation_dict) ));

        while (PyDict_Next(equation_dict, &pos, &tkey, &tdict)) 
        {
            if (!PyDict_Check(tdict))
            {
                Py_DecRef(tdict); Py_DecRef(tkey);
                Py_DecRef(equation_dict); Py_DecRef(system_pylist);
                return errorEquationsCreation<T, G>();
            }

            auto [success, generated_term] = termFromPythonic<T, G>(tdict, numpy, torch);
            if (!success)
            {
                Py_DecRef(tdict); Py_DecRef(tkey);
                Py_DecRef(equation_dict); Py_DecRef(system_pylist);
                std::cout << "Error occured during term parsing stage, returning empty equation.\n";
                return errorEquationsCreation<T, G>();
            }
            terms.push_back(generated_term); // TODO: check, if the correct method is called!
        }
        equations.push_back(equation::Equation(terms));
    }
    return std::make_pair(1, equations);
}

template <typename T>
const std::pair<int, array::Array<T>> errorGridCreation()
{
    return std::make_pair(0, array::Array<T>());
}

template <typename T>
std::pair<int, array::Array<T>> prepareGrid(PyObject* pygrid, PyObject* numpy, PyObject* torch)
{
    PyObject* grid_format_lib;    
    char gridf;    
    PyObject* ndarray_class = PyObject_GetAttrString(numpy, (const char *) "ndarray");
    PyObject* tensor_class = PyObject_GetAttrString(torch, (const char *) "tensor");

    if (PyList_Check(pygrid))
    {
        grid_format_lib = nullptr;
        gridf = 'l';
    }
    else if (PyObject_IsInstance(pygrid, ndarray_class))
    {
        grid_format_lib = numpy;
        gridf = 'n';
    }
    else if (PyObject_IsInstance(pygrid, tensor_class))
    {
        grid_format_lib = torch;
        gridf = 't';
    }
    else
    {
        Py_DecRef(grid_format_lib);
        Py_DecRef(ndarray_class); Py_DecRef(tensor_class);
        return errorGridCreation<T>();
    }
    
    std::pair<int, array::Array<T>> grid = pyloaders::arrayFromPyobj<T>(pygrid, gridf, grid_format_lib);
    return grid;
}

template <typename T, typename G>
const std::pair<int, std::vector<operators::BoundaryCond<G, T>>> errorCondCreation()
{
    return std::make_pair(0, std::vector<operators::BoundaryCond<G, T>>());
}

std::pair<int, std::pair<int, std::vector<int>>> parseBCondOperator(PyObject *component)
{
    if (PyDict_Check(component) || PyDict_Size(component) == Py_ssize_t(1))
    {
        std::cout << "Error! Incorrectly passed boundary condition operator. Expected dict with a single element.\n";
        std::cout << "This is a temporary error, more formats to be implemented!";
        return std::make_pair(0, std::make_pair(0, std::vector<int>()));
    }

    std::pair<int, std::vector<int>> conditions_info;
    int var; std::pair<int, std::vector<int>> diff_axes;
    Py_ssize_t opos = 0;
    PyObject *okey, *ovalue;

    while (PyDict_Next(component, &opos, &okey, &ovalue)) 
    {
        Py_ssize_t ipos = 0; 
        PyObject *ikey, *ivalue;
        char* key_str;
        while (PyDict_Next(ovalue, &ipos, &ikey, &ivalue))
        {
            key_str = PyBytes_AsString(PyUnicode_AsEncodedString(ikey, "utf-8", "ERROR"));
            if (!strcmp(key_str, (const char*) "coeff"))
            {
                continue;
            }
            else if (!strcmp(key_str, (const char*) "pow"))
            {
                if (PyLong_AsLong(ivalue) != 1)
                    std::cout << "Warning: power of initial cond operator should be set to 1.\n";
            }
            else if (!strcmp(key_str, (const char*) "var"))
            {
                var = PyLong_AsLong(ivalue);
            }
            else
            {
                if (!PyList_Check(ivalue))
                {
                    std::cout << "Error: axes in initial/terminal conditions op. have to be passed in PyList.\n";
                    return std::make_pair(0, std::make_pair(0, std::vector<int>()));           
                }
                // std::pair<int, std::vector<int>> diff_axis; //  = std::make_pair(0)
                pyloaders::vectorFromPyList(diff_axes, ivalue);
                if (!diff_axes.first)
                {
                    std::cout << "Error: in initial/terminal conditions op. axes parsing.\n";
                    return std::make_pair(0, std::make_pair(0, std::vector<int>()));                         
                }
            }
        }
    }

    return std::make_pair(1, std::make_pair(var, diff_axes.second));
}

template <typename G>
std::pair<int, G> parseBCondLoc(PyObject *location)
{
    if (PyDict_Check(location) || PyDict_Size(location) == Py_ssize_t(1))
    {
        std::cout << "Error! Incorrectly passed boundary condition location. Expected dict with a single element.\n";
        std::cout << "This is a temporary error, more formats to be implemented!";
        return std::make_pair(0, G(0.));
    }

    G loc;
    Py_ssize_t pos;
    PyObject *key, *value;
    while (PyDict_Next(location, &pos, &key, &value))
    {
        if constexpr (std::is_same_v<G, float> || std::is_same_v<G, double> || std::is_same_v<G, long double>)
            loc = G(PyFloat_AsDouble(value));
        else
            loc = pythontools::pyComplex_AsTrueCComplex<G>(value);
    }
    return std::make_pair(1, loc);
}

template <typename T>
std::pair<int, T> parseBCondValue(PyObject *value)
{
    if (PyFloat_Check(value))
        return std::make_pair(1, T(PyFloat_AsDouble(value)) );
    else if (PyComplex_Check(value))
        return std::make_pair(1, pythontools::pyComplex_AsTrueCComplex<T>(value) );
    else if (PyLong_Check(value))
        return std::make_pair(1, T(PyLong_AsLong(value)) );        

    std::cout << "Warning! Incorrect for of initial/terminal condition value passed. Expected int, float or complex\n"; 
    return std::make_pair(0, T(0) );
}

/*
* Conditions in the input should mimic pythonic structures like that:
* bop2 = {
*         'dy/dt':
*             { 'coeff': 1,
*               'dy/dt': [0],
*               'pow': 1,
*               'var': 0
*             }, ...
*         }
*
* boundaries = {'bnd_loc': {'t': 0}, 'bnd_op': bop2, 'bnd_val': 2.17628)
*/
template <typename G, typename T>
std::pair<int, std::vector<operators::BoundaryCond<G, T>>> prepareCond(PyObject* cond_pylist, 
                                                                       PyObject* numpy,
                                                                       PyObject* torch)
{
    if (!PyList_Check(cond_pylist))
    {
        return errorCondCreation<T, G>();
    }

    Py_ssize_t psize = PyList_Size(cond_pylist);
    int cond_count(psize);

    std::vector<operators::BoundaryCond<G, T>> conditions;
    conditions.reserve(cond_count);

    PyObject *condition, *cond_elem;
    for (Py_ssize_t idx = 0; idx < psize; idx++)
    {
        
        condition = PyList_GetItem(cond_pylist, idx);
        if (!condition || !PyDict_Check(condition))
        {
            Py_DecRef(condition);
            return errorCondCreation<T, G>();
        }
        
        std::pair<int, std::pair<int, std::vector<int>>> op_info;
        std::pair<int, G> loc; std::pair<int, T> value;

        cond_elem = PyDict_GetItemString(condition, (const char*) "bnd_op");
        op_info = parseBCondOperator(cond_elem);
        if (!op_info.first)
            return std::make_pair(0, std::vector<operators::BoundaryCond<G, T>>());

        cond_elem = PyDict_GetItemString(condition, (const char*) "bnd_loc");
        loc = parseBCondLoc<G>(cond_elem);
        if (!loc.first)
            return std::make_pair(0, std::vector<operators::BoundaryCond<G, T>>());

        cond_elem = PyDict_GetItemString(condition, (const char*) "bnd_val");
        value = parseBCondValue<T>(cond_elem);
        if (!value.first)
            return std::make_pair(0, std::vector<operators::BoundaryCond<G, T>>());
        

        operators::BoundaryCond<G, T> cond(op_info.second.first, loc.second, value.second, op_info.second.second); // Terrific constructions
        conditions.push_back(cond);
    }
    Py_DecRef(condition); Py_DecRef(cond_elem);
    return std::make_pair(1, conditions);
}

int parse_parameter(PyObject* parameter_dict, const char* parameter_name, const long base_value)
{
    PyObject* temp = PyDict_GetItemString(parameter_dict, parameter_name);
    if (!temp)
        return base_value;
    else
        return PyLong_AsLong(temp);
}

float parse_parameter(PyObject* parameter_dict, const char* parameter_name, const double base_value)
{
    PyObject* temp = PyDict_GetItemString(parameter_dict, parameter_name);
    if (!temp)
        return base_value; // BASE VAL
    else
        return PyFloat_AsDouble(temp);
}

PyObject* solve(PyObject *self, PyObject *args) // PyListObject* equation, PyObject* grid, PyObject* conditions static 
{
    Py_Initialize();

    PyObject* sys = PyImport_ImportModule("sys");
    PyObject* sys_path = PyObject_GetAttrString(sys, "path");
    PyObject* folder_path = PyUnicode_FromString((const char*) "./src/python");
    PyList_Append(sys_path, folder_path);

    using G = long double;
    using T = std::complex<G>;
    PyObject *pyequation, *pygrid, *pyconditions, *parameter_dict;
    char gridf;

    if (!PyArg_ParseTuple(args, "OOO", &pyequation, &pygrid, &pyconditions, &parameter_dict))
    {
        Py_DecRef(sys); Py_DecRef(sys_path); Py_DecRef(folder_path);
        Py_DecRef(pyequation); Py_DecRef(pygrid); Py_DecRef(pyconditions); Py_DecRef(parameter_dict);
        return NULL;
    }

    PyObject *numpy, *torch;
    numpy = pyloaders::numpyInit();
    torch = pyloaders::torchInit();

    // int parse_status;

    std::pair<int, array::Array<G>> grid;
    grid = prepareGrid<G>(pygrid, numpy, torch);
    if (!grid.first)
    {
        Py_DecRef(numpy); Py_DecRef(torch);
        Py_DecRef(sys); Py_DecRef(sys_path); Py_DecRef(folder_path);
        Py_DecRef(pyequation); Py_DecRef(pygrid); Py_DecRef(pyconditions);
        std::cout << "Warning! Solver did not manage to parse grid object. Returning null solution object.\n";
        return NULL;
    }

    std::pair<int, std::vector<equation::Equation<T, G>>> equations;
    equations = prepareEquations<T, G>(pygrid, numpy, torch);
    if (!equations.first)
    {
        Py_DecRef(numpy); Py_DecRef(torch);
        Py_DecRef(sys); Py_DecRef(sys_path); Py_DecRef(folder_path);
        Py_DecRef(pyequation); Py_DecRef(pygrid); Py_DecRef(pyconditions);
        std::cout << "Warning! Solver did not manage to parse equations. Returning null solution object.\n";
        return NULL;
    }

    std::pair<int, std::vector<operators::BoundaryCond<G, T>>> conditions;
    conditions = prepareCond<G, T>(pyconditions, numpy, torch);
    if (!conditions.first)
    {
        Py_DecRef(numpy); Py_DecRef(torch);
        Py_DecRef(sys); Py_DecRef(sys_path); Py_DecRef(folder_path);
        Py_DecRef(pyequation); Py_DecRef(pygrid); Py_DecRef(pyconditions);
        std::cout << "Warning! Solver did not manage to parse conditions. Returning null solution object.\n";
        return NULL;
    }

    // Solver parameter specification. TODO: consider separating into a new function
    int legendre_poly_ord = parse_parameter(parameter_dict, (const char*) "legendre_poly_ord", long(3));
    int n_freq = parse_parameter(parameter_dict, (const char*) "n_frequencies", long(0));
    int include_heaviside = parse_parameter(parameter_dict, (const char*) "heaviside_components", long(0));
    int epochs_max = parse_parameter(parameter_dict, (const char*) "epochs_max", long(1E5));


    gallite::prod::Domain1D<G> domain(grid.second, legendre_poly_ord);

    std::vector<int> variables, orders; // Add logic of parsing equations to detect highest derivative orders in equation objects

    integrate::Integrate<T, G> integrator(equations.second, 
                                          domain, 
                                          variables, 
                                          orders, 
                                          conditions.second, 
                                          n_freq, 
                                          include_heaviside);

    integrator.solve(epochs_max); // Maybe, use N-R solve method to set custom termination precision
    
    std::map<int, array::Array<T>> solution_arrays = integrator.get_solutions(domain.grid);

    Py_ssize_t solutions_components = solution_arrays.size(); 
    PyObject* solution = PyList_New(solutions_components);
    for (Py_ssize_t idx = 0; idx < solutions_components; idx++)
        PyList_SetItem(solution, idx, solution_arrays.at(int(idx)).to_numpy(numpy));
    
    return solution;
}

// Explicit instantations

// PyComplex_AsTrueCComplex

// template complexf PyComplex_AsTrueCComplex<complexf>(PyObject* num);

// template complexd PyComplex_AsTrueCComplex<complexd>(PyObject* num);

// template complexdd PyComplex_AsTrueCComplex<complexdd>(PyObject* num);

// Conditions parser

template std::pair<int, std::vector<equation::Factor<complexf, float>>> 
    formFactors<complexf, float>(std::vector<std::vector<int>> vars,
                                 std::vector<std::vector<int>> term_deriv_axes,
                                 std::vector<int> powers,
                                 std::vector<onfunc::GenericFuncOnFunc<complexf>> funcs_on_funcs);

template std::pair<int, std::vector<equation::Factor<complexf, complexf>>> 
    formFactors<complexf, complexf>(std::vector<std::vector<int>> vars,
                                    std::vector<std::vector<int>> term_deriv_axes,
                                    std::vector<int> powers,
                                    std::vector<onfunc::GenericFuncOnFunc<complexf>> funcs_on_funcs);

template std::pair<int, std::vector<equation::Factor<complexd, double>>> 
    formFactors<complexd, double>(std::vector<std::vector<int>> vars,
                                  std::vector<std::vector<int>> term_deriv_axes,
                                  std::vector<int> powers,
                                  std::vector<onfunc::GenericFuncOnFunc<complexd>> funcs_on_funcs);

template std::pair<int, std::vector<equation::Factor<complexd, complexd>>> 
    formFactors<complexd, complexd>(std::vector<std::vector<int>> vars,
                                    std::vector<std::vector<int>> term_deriv_axes,
                                    std::vector<int> powers,
                                    std::vector<onfunc::GenericFuncOnFunc<complexd>> funcs_on_funcs);

template std::pair<int, std::vector<equation::Factor<complexdd, long double>>> 
    formFactors<complexdd, long double>(std::vector<std::vector<int>> vars, 
                                        std::vector<std::vector<int>> term_deriv_axes,
                                        std::vector<int> powers,
                                        std::vector<onfunc::GenericFuncOnFunc<complexdd>> funcs_on_funcs);

template std::pair<int, std::vector<equation::Factor<complexdd, complexdd>>> 
    formFactors<complexdd, complexdd>(std::vector<std::vector<int>> vars,
                                      std::vector<std::vector<int>> term_deriv_axes,
                                      std::vector<int> powers,
                                      std::vector<onfunc::GenericFuncOnFunc<complexdd>> funcs_on_funcs);

// termFromPythonic

template std::pair<int, equation::Term<complexf, float>> termFromPythonic<complexf, float>(PyObject* term_pydict,
                                                                                           PyObject* numpy,
                                                                                           PyObject* torch);

template std::pair<int, equation::Term<complexf, complexf>> termFromPythonic<complexf, complexf>(PyObject* term_pydict,
                                                                                                 PyObject* numpy,
                                                                                                 PyObject* torch);

template std::pair<int, equation::Term<complexd, double>> termFromPythonic<complexd, double>(PyObject* term_pydict,
                                                                                             PyObject* numpy,
                                                                                             PyObject* torch);

template std::pair<int, equation::Term<complexd, complexd>> termFromPythonic<complexd, complexd>(PyObject* term_pydict,
                                                                                                 PyObject* numpy,
                                                                                                 PyObject* torch);

template std::pair<int, equation::Term<complexdd, long double>> 
    termFromPythonic<complexdd, long double>(PyObject* term_pydict,
                                             PyObject* numpy,
                                             PyObject* torch);

template std::pair<int, equation::Term<complexdd, complexdd>> 
    termFromPythonic<complexdd, complexdd>(PyObject* term_pydict,
                                           PyObject* numpy,
                                           PyObject* torch);

// errorEquationsCreation

template const std::pair<int, std::vector<equation::Equation<complexf, float>>> errorEquationsCreation();

template const std::pair<int, std::vector<equation::Equation<complexf, complexf>>> errorEquationsCreation();

template const std::pair<int, std::vector<equation::Equation<complexd, double>>> errorEquationsCreation();

template const std::pair<int, std::vector<equation::Equation<complexd, complexf>>> errorEquationsCreation();

template const std::pair<int, std::vector<equation::Equation<complexdd, long double>>> errorEquationsCreation();

template const std::pair<int, std::vector<equation::Equation<complexdd, complexdd>>> errorEquationsCreation();

// prepareEquations

template std::pair<int, std::vector<equation::Equation<complexf, float>>>
    prepareEquations(PyObject* system_pylist,
                     PyObject* numpy,
                     PyObject* torch);

template std::pair<int, std::vector<equation::Equation<complexf, complexf>>>
    prepareEquations(PyObject* system_pylist,
                     PyObject* numpy,
                     PyObject* torch);

template std::pair<int, std::vector<equation::Equation<complexd, double>>>
    prepareEquations(PyObject* system_pylist,
                     PyObject* numpy,
                     PyObject* torch);

template std::pair<int, std::vector<equation::Equation<complexd, complexd>>>
    prepareEquations(PyObject* system_pylist,
                     PyObject* numpy,
                     PyObject* torch);

template std::pair<int, std::vector<equation::Equation<complexdd, long double>>>
    prepareEquations(PyObject* system_pylist,
                     PyObject* numpy,
                     PyObject* torch);

template std::pair<int, std::vector<equation::Equation<complexdd, complexdd>>>
    prepareEquations(PyObject* system_pylist,
                     PyObject* numpy,
                     PyObject* torch);

// errorGridCreation

template std::pair<int, array::Array<float>> prepareGrid(PyObject* pygrid, 
                                                         PyObject* numpy,
                                                         PyObject* torch);

template std::pair<int, array::Array<complexf>> prepareGrid(PyObject* pygrid, 
                                                            PyObject* numpy,
                                                            PyObject* torch);

template std::pair<int, array::Array<double>> prepareGrid(PyObject* pygrid, 
                                                          PyObject* numpy,
                                                          PyObject* torch);

template std::pair<int, array::Array<complexd>> prepareGrid(PyObject* pygrid, 
                                                            PyObject* numpy,
                                                            PyObject* torch);

template std::pair<int, array::Array<long double>> prepareGrid(PyObject* pygrid, 
                                                               PyObject* numpy,
                                                               PyObject* torch);

template std::pair<int, array::Array<complexdd>> prepareGrid(PyObject* pygrid, 
                                                             PyObject* numpy,
                                                             PyObject* torch);

// errorCondCreation

template const std::pair<int, std::vector<operators::BoundaryCond<complexf, float>>> errorCondCreation();

template const std::pair<int, std::vector<operators::BoundaryCond<complexf, complexf>>> errorCondCreation();

template const std::pair<int, std::vector<operators::BoundaryCond<complexd, double>>> errorCondCreation();

template const std::pair<int, std::vector<operators::BoundaryCond<complexd, complexd>>> errorCondCreation();

template const std::pair<int, std::vector<operators::BoundaryCond<complexdd, long double>>> errorCondCreation();

template const std::pair<int, std::vector<operators::BoundaryCond<complexdd, complexdd>>> errorCondCreation();

// prepareCond

template std::pair<int, std::vector<operators::BoundaryCond<float, complexf>>> prepareCond(PyObject* cond_pylist,
                                                                                           PyObject* numpy,
                                                                                           PyObject* torch);

template std::pair<int, std::vector<operators::BoundaryCond<complexf, complexf>>> prepareCond(PyObject* cond_pylist,
                                                                                              PyObject* numpy,
                                                                                              PyObject* torch);

template std::pair<int, std::vector<operators::BoundaryCond<double, complexd>>> prepareCond(PyObject* cond_pylist,
                                                                                            PyObject* numpy,
                                                                                            PyObject* torch);

template std::pair<int, std::vector<operators::BoundaryCond<complexd, complexd>>> prepareCond(PyObject* cond_pylist,
                                                                                              PyObject* numpy,
                                                                                              PyObject* torch);

template std::pair<int, std::vector<operators::BoundaryCond<long double, complexdd>>> prepareCond(PyObject* cond_pylist,
                                                                                                  PyObject* numpy,
                                                                                                  PyObject* torch);

template std::pair<int, std::vector<operators::BoundaryCond<complexdd, complexdd>>> prepareCond(PyObject* cond_pylist,
                                                                                                PyObject* numpy,
                                                                                                PyObject* torch);
} // namespace gallite