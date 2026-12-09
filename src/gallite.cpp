#ifdef _WIN32
#define EXPORT declspec(dllexport)
#else
#define EXPORT __attribute((visibility("default")))
#endif

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <memory>
#include <Python.h>
#include <complex>
#include <vector>
#include <functional>
#include <iostream>
#include <type_traits>

#include "types.hpp"

#include "array/array.hpp"
#include "basisfunc/fourier.hpp"

#include "core/operator.hpp"
#include "core/onfunc.hpp"
#include "core/equation.hpp"
#include "core/integrate.hpp"

#include "pythontools/pythonmisc.hpp"
#include "pythontools/pyloaders.hpp"

#include "gallite.hpp"


namespace gallite{

using namespace gallite::types;

void parseTermDictElem(PyObject* pylist, std::pair<uint, std::vector<std::vector<uint>>>& term_info) // maybe, switch to unsigned int?
{
    Py_ssize_t psize = PyList_Size(pylist);
    term_info.first = 1;
    term_info.second.clear();
    term_info.second.reserve(uint(psize));

    PyObject *factor_list = nullptr, *arg_val = nullptr;

    for (Py_ssize_t tidx = 0; tidx < psize; tidx++)
    {
        factor_list = PyList_GetItem(pylist, tidx);
        if (!factor_list || !PyList_Check(factor_list))
        {
            Py_DecRef(factor_list); Py_DecRef(arg_val);

            std::cout << "Got empty (or incorrectly typed) factor list\n";
            term_info = std::make_pair(0, std::vector<std::vector<uint>>());
            return void();
        }

        Py_ssize_t factor_psize = PyList_Size(factor_list);
        std::vector<uint> factor_info;
        factor_info.reserve(uint(factor_psize));     

        for (Py_ssize_t fidx = 0; fidx < factor_psize; fidx++)
        {
            arg_val = PyList_GetItem(factor_list, fidx);

            // PyTypeObject* type = arg_val->ob_type;
            // const char* p = type->tp_name;
            if (!arg_val || !(PyLong_Check(arg_val) || Py_IsNone(arg_val)))
            {
                std::cout << "Factor list element is incorrectly defined: expected int or None, got";
                Py_DecRef(arg_val); Py_DecRef(factor_list);
                term_info = std::make_pair(0, std::vector<std::vector<uint>>());
                return void();
            }
            if (PyLong_Check(arg_val))
                factor_info.push_back(static_cast <uint> (PyLong_AsLong(arg_val)));
        }
        factor_info.shrink_to_fit();
        term_info.second.push_back(factor_info);
    }

}


template <typename T, typename G>
std::pair<uint, std::vector<equation::Factor<T, G>>> formFactors(std::vector<std::vector<uint>> vars, // Switch elsewhere to int?
                                                                 std::vector<std::vector<uint>> term_deriv_axes,
                                                                 std::vector<uint> powers,
                                                                 std::vector<onfunc::AbstractFuncOnFunc<T>*> &funcs_on_funcs)
{
    uint vsize = vars.size();
    if (vsize != term_deriv_axes.size() || vsize != powers.size() || vsize != funcs_on_funcs.size())
    {
        std::cout << "Error! Term defined with inconsistent number of Factor-obj constructor arguments.\n";
        return std::make_pair(0, std::vector<equation::Factor<T, G>>());
    }

    std::vector<equation::Factor<T, G>> res;
    res.reserve(vsize);
    
    for (uint idx = 0; idx < vsize; idx++)
    {
        equation::Factor<T, G> created_factor(vars[idx], term_deriv_axes[idx], powers[idx], funcs_on_funcs[idx]);
        res.push_back(std::move(created_factor));
    }
    return std::make_pair(1, std::move(res));
}


std::pair<uint, uint> getANNCounts(PyObject* ann)
{
    uint inputs, outputs;
    // Assume, that ann is passed as torch.nn.Sequential or torch.nn.ModuleList 

    PyObject *layer = nullptr;
    layer = PyObject_GetItem(ann, PyLong_FromLong(0));
    inputs = PyLong_AsLong( PyObject_GetAttrString(layer, (const char*) "in_features") );

    Py_ssize_t last_elem_idx = PyObject_Length(ann) - 1;
    layer = PyObject_GetItem(ann, PyLong_FromSsize_t(last_elem_idx));
    outputs = PyLong_AsLong( PyObject_GetAttrString(layer, (const char*) "out_features") );

    Py_DecRef(layer);
    return std::make_pair(inputs, outputs);
}

template <typename T, typename G>
std::pair<uint, equation::Term<T, G>> termFromPythonic(PyObject* term_pydict, 
                                                      PyObject* numpy,
                                                      PyObject* torch)
{
    using gallite::onfunc::identityMap;

    std::pair<uint, std::vector<std::vector<uint>>> vars;
    std::pair<uint, std::vector<std::vector<uint>>> term_deriv_axes;
    std::vector<uint> powers;
    std::vector<onfunc::AbstractFuncOnFunc<T>*> funcs_on_funcs;

    T coeff_const_part; onfunc::AbstractCoeff<G> *coeff_eval_part;

    PyObject* pyvars = PyDict_GetItemString(term_pydict, (const char*) "var");

    Py_ssize_t pos = 0; 
    PyObject *key = nullptr, *value = nullptr;
    char* key_str;

    while (PyDict_Next(term_pydict, &pos, &key, &value)) 
    {
        key_str = PyBytes_AsString(PyUnicode_AsEncodedString(key, "utf-8", "ERROR"));

        if (!strcmp(key_str, (char*) "coeff"))
        {
            if (PyLong_Check(value))
            {
                coeff_const_part = T(PyLong_AsLong(value));
                coeff_eval_part = onfunc::noEvalCoeff<G>();
            }
            else if (PyFloat_Check(value))
            {
                coeff_const_part = T(PyFloat_AsDouble(value));
                coeff_eval_part = onfunc::noEvalCoeff<G>();                
            }
            else if (PyCallable_Check(value))
            {
                coeff_const_part =  T(1.);
                coeff_eval_part = new onfunc::PyCallableCoeff<G>(value);
            }
            else
            {
                std::cout << "Incorrect form of coefficients, set coeff as ones." << '\n';
                coeff_const_part =  T(1.);
                coeff_eval_part = onfunc::noEvalCoeff<G>();    
            }
        }
        else if (!strcmp(key_str, (char*) "var"))
        {
            parseTermDictElem(value, vars);
            if (!vars.first)
            {
                std::cout << "Failed to parse vars argument.\n"; 
                return std::pair<uint, equation::Term<T, G>>(0, std::move(equation::Term<T, G>()));                               
            }
        }
        else if (!strcmp(key_str, (char*) "pow"))
        {
            continue;
        }
        else
        {
            parseTermDictElem(value, term_deriv_axes);
            if (!term_deriv_axes.first)
            {
                std::cout << "Failed to parse term_deriv_axes.\n";
                return std::pair<uint, equation::Term<T, G>>(0, std::move(equation::Term<T, G>()));
            }
        }
    }

    PyObject *term_pows = nullptr, *separate_pow = nullptr;
    term_pows = PyDict_GetItemString(term_pydict, (const char *) "pow");
    Py_ssize_t powsize = PyList_Size(term_pows);
    powers.reserve(uint(powsize)); funcs_on_funcs.reserve(uint(powsize));

    PyObject *numpy_ufunc = nullptr, *torch_modulelist = nullptr, *torch_sequential = nullptr;
    numpy_ufunc = PyObject_GetAttrString(numpy, (const char *) "ufunc"); // PyDict_GetItemString

    torch_modulelist = PyObject_GetAttrString(torch, (const char *) "nn"); // PyDict_GetItemString

    torch_sequential = PyObject_GetAttrString(torch_modulelist, (const char *) "Sequential"); // PyDict_GetItemString
    torch_modulelist = PyObject_GetAttrString(torch_modulelist, (const char *) "ModuleList"); // PyDict_GetItemString


    if (!torch_sequential || !torch_modulelist)
        std::cout << "Failed to load torch_sequential or torch_modulelist.\n";
    if (!numpy_ufunc)
        std::cout << "Failed to load numpy_ufunc.\n";


    for (Py_ssize_t pidx = 0; pidx < powsize; pidx++)
    {
        separate_pow = PyList_GetItem(term_pows, pidx);

        if (!separate_pow)
        {
            std::cout << "ERROR in getting power objects (funcs or constants from a term), returning empty factor object.";            
            Py_DecRef(term_pows);
            Py_DecRef(term_pydict); Py_DecRef(pyvars);
            Py_DecRef(torch_sequential); Py_DecRef(torch_modulelist); Py_DecRef(numpy_ufunc);

            return std::pair<uint, equation::Term<T, G>>(0, std::move(equation::Term<T, G>()));
        }

        if (PyLong_Check(separate_pow))
        {
            powers.push_back(static_cast <uint> (PyLong_AsLong(separate_pow)));
            funcs_on_funcs.push_back(identityMap<T>(vars.second[pidx],
                                                    term_deriv_axes.second[pidx]));
        }
        else if (PyObject_IsInstance(separate_pow, numpy_ufunc))
        {
            powers.push_back(1);
            funcs_on_funcs.push_back(new onfunc::NumpyUfuncOnFunc<T>(vars.second[pidx], term_deriv_axes.second[pidx], 
                                                                     separate_pow, false));
        }
        else if (PyObject_IsInstance(separate_pow, torch_sequential) || 
                 PyObject_IsInstance(separate_pow, torch_modulelist))
        {
            uint output_idx(0);

            std::pair<uint, uint> inp_outp = getANNCounts(separate_pow);
            pyonfuncs::TorchNNFunc<T> nn_container(separate_pow, torch, inp_outp.first, inp_outp.second);

            powers.push_back(1);
            funcs_on_funcs.push_back(new onfunc::TorchFuncOnFunc<T>(vars.second[pidx], term_deriv_axes.second[pidx],
                                                                    nn_container, output_idx, false));
        }
        else
        {
            std::cout << "Got unexpected type of power during term parsing. Expected int, np.ufunc or torch ANNs, got ";
        }
    }

    powers.shrink_to_fit(); funcs_on_funcs.shrink_to_fit();
    std::pair<uint, std::vector<equation::Factor<T, G>>> factors = formFactors<T, G>(vars.second, term_deriv_axes.second, 
                                                                                     powers, funcs_on_funcs);

    if (factors.first)
        return std::pair<uint, equation::Term<T, G>>(1, std::move(equation::Term<T, G>(factors.second, 
                                                                                       coeff_const_part,
                                                                                       coeff_eval_part)));
    else
        return std::pair<uint, equation::Term<T, G>>(0, std::move(equation::Term<T, G>()));

}

template <typename T, typename G>
std::pair<uint, std::vector<equation::Equation<T, G>>> errorEquationsCreation()
{
    return std::make_pair(0, std::move(std::vector<equation::Equation<T, G>>()));
}

template <typename T, typename G>
std::pair<uint, std::vector<equation::Equation<T, G>>> prepareEquations(PyObject* system_pylist,
                                                                        PyObject* numpy,
                                                                        PyObject* torch,
                                                                        const prod::Domain1D<G>& domain)
{
    if (!PyList_Check(system_pylist))
    {
        Py_DecRef(system_pylist);
        std::cout << "Error occured during equation parsing stage, got no python equation object.\n";
        return errorEquationsCreation<T, G>();
    }

    Py_ssize_t psize = PyList_Size(system_pylist);
    uint eq_count(psize);
    
    std::vector<equation::Equation<T, G>> equations;
    equations.reserve(eq_count);

    // Fix loop over equations and their construction

    PyObject *equation_dict = nullptr;
    for (Py_ssize_t idx = 0; idx < psize; idx++)
    {
        equation_dict = PyList_GetItem(system_pylist, idx);
        if (!equation_dict || !PyDict_Check(equation_dict))
        {
            std::cout << "Error occured during term parsing stage, expected dict, got other (or no) object.\n";

            return errorEquationsCreation<T, G>();
        }

        // Looping over terms of the equation
        PyObject *tkey = nullptr, *tdict = nullptr;
        Py_ssize_t pos = 0;

        // uint success;
        std::vector<equation::Term<T,G>> terms; equation::Term<T, G> generated_term;
        terms.reserve(uint( PyDict_Size(equation_dict) ));

        while (PyDict_Next(equation_dict, &pos, &tkey, &tdict)) 
        {
            if (!PyDict_Check(tdict))
            {
                Py_DecRef(tdict); Py_DecRef(tkey);
                return errorEquationsCreation<T, G>();
            }

            auto [success, generated_term] = termFromPythonic<T, G>(tdict, numpy, torch);
            if (!success)
            {
                Py_DecRef(tdict); Py_DecRef(tkey);
                return errorEquationsCreation<T, G>();
            }
            terms.push_back(std::move(generated_term)); // TODO: check, if the correct method is called!
        }

        termsToStandardInterval(terms, domain);
        equations.push_back(std::move(equation::Equation(terms)));
    }
    return std::make_pair(1, equations);
}

template <typename T>
std::pair<uint, array::Array<T>> errorArrCreation()
{
    return std::make_pair(0, array::Array<T>());
}

template <typename T>
std::pair<uint, array::Array<T>> prepareArr(PyObject* pyarr, PyObject* numpy, PyObject* torch)
{
    PyObject* arr_format_lib = NULL;    
    char arrf;    

    PyObject* ndarray_class = PyObject_GetAttrString(numpy, (const char *) "ndarray");
    PyObject* tensor_class = PyObject_GetAttrString(torch, (const char *) "tensor");

    if (!ndarray_class)
    {
        std::cout << "Failed to load numpy classes.\n";
    }


    if (!tensor_class)
    {
        std::cout << "Failed to load torch classes.\n";
    }

    if (PyList_Check(pyarr))
    {
        arr_format_lib = NULL;
        arrf = 'l';
    }
    else if (PyObject_IsInstance(pyarr, ndarray_class))
    {
        arr_format_lib = numpy;
        arrf = 'n';
    }
    else if (PyObject_IsInstance(pyarr, tensor_class))
    {
        arr_format_lib = torch;
        arrf = 't';
    }
    else
    {
        Py_DecRef(arr_format_lib);
        Py_DecRef(ndarray_class); Py_DecRef(tensor_class);
        return errorArrCreation<T>();
    }
    
    std::pair<uint, array::Array<T>> arr = pyloaders::arrayFromPyobj<T>(pyarr, arrf, arr_format_lib);

    return arr;
}

template <typename T, typename G>
std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> errorCondCreation()
{
    return std::make_pair(0, std::vector<operators::BoundaryCond<G, T>>());
}

std::pair<uint, std::pair<uint, std::vector<uint>>> parseBCondOperator(PyObject *component)
{
    if (!PyDict_Check(component))
    {
        std::cout << "Error! Incorrectly passed boundary condition operator. Expected dict with a single element.\n";
        std::cout << "This is a temporary error, more formats to be implemented!";
        return std::make_pair(0, std::make_pair(0, std::vector<uint>()));
    }

    std::pair<uint, std::vector<uint>> conditions_info;
    uint var; std::pair<uint, std::vector<uint>> diff_axes;

    Py_ssize_t ipos = 0; 
    PyObject *ikey = nullptr, *ivalue = nullptr;
    char* key_str;
    while (PyDict_Next(component, &ipos, &ikey, &ivalue))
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
            if (Py_IsNone(ivalue) or (PyLong_Check(ivalue) && PyLong_AsLong(ivalue) == int(0)))
                diff_axes = std::make_pair(1, std::vector<uint>());
            else if (!PyList_Check(ivalue))
            {
                std::cout << "Error: axes in initial/terminal conditions op. have to be passed in PyList.\n";
                return std::make_pair(0, std::make_pair(0, std::vector<uint>()));           
            }
            else
            {
                pyloaders::vectorFromPyList(diff_axes, ivalue);
                if (!diff_axes.first)
                {
                    std::cout << "Error: in initial/terminal conditions op. axes parsing.\n";
                    return std::make_pair(0, std::make_pair(0, std::vector<uint>()));                         
                }
            }
        }
    }
    // }

    return std::make_pair(1, std::make_pair(var, diff_axes.second));
}

template <typename G>
std::pair<uint, G> parseBCondLoc(PyObject *location)
{
    if (!PyDict_Check(location) || PyDict_Size(location) != Py_ssize_t(1))
    {
        std::cout << "Error! Incorrectly passed boundary condition location. Expected dict with a single element.\n";
        std::cout << "This is a temporary error, more formats to be implemented!";
        return std::make_pair(0, G(0.));
    }

    G loc;
    Py_ssize_t pos = 0;
    PyObject *key = nullptr, *value = nullptr;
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
std::pair<uint, T> parseBCondValue(PyObject *value)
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
std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> prepareCond(PyObject* cond_pylist, 
                                                                        PyObject* numpy,
                                                                        PyObject* torch,
                                                                        const prod::Domain1D<G>& domain)
{
    UNUSED(numpy); UNUSED(torch);

    if (!PyList_Check(cond_pylist))
    {
        return errorCondCreation<T, G>();
    }

    G kappa = (domain.right() + domain.getStep() - domain.left()) / (G(2.)*equation::getPI<G>());

    Py_ssize_t psize = PyList_Size(cond_pylist);
    uint cond_count(psize);

    std::vector<operators::BoundaryCond<G, T>> conditions;
    conditions.reserve(cond_count);

    PyObject *condition = nullptr, *cond_elem = nullptr;
    for (Py_ssize_t idx = 0; idx < psize; idx++)
    {
        
        condition = PyList_GetItem(cond_pylist, idx);
        if (!condition || !PyDict_Check(condition))
        {
            return errorCondCreation<T, G>();
        }
        
        std::pair<uint, std::pair<uint, std::vector<uint>>> op_info;
        std::pair<uint, G> loc; std::pair<uint, T> value;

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
        

        operators::BoundaryCond<G, T> cond(op_info.second.first,
                                           (loc.second - domain.left()) / kappa, 
                                           value.second * T(std::pow(kappa, G(op_info.second.second.size()))), op_info.second.second); // Terrific constructions
        conditions.push_back(cond);
    }
    return std::make_pair(1, conditions);
}

uint parse_parameter(PyObject* parameter_dict, const char* parameter_name, const long base_value)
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

template <typename T, typename G>
void termsToStandardInterval(std::vector<equation::Term<T, G>>& terms, 
                             const prod::Domain1D<G>& initial_domain)
{
    G cappa_coeff = (initial_domain.right() + initial_domain.getStep() - initial_domain.left()) / (G(2.) * equation::getPI<G>());

    for (uint term_idx = 0; term_idx < terms.size(); term_idx++)
    {
        terms.at(term_idx).setIndepFuncRecalcParams(cappa_coeff, initial_domain.left());

        T coeff_multiplier(1.);
        for (equation::Factor<T, G> const& factor : terms[term_idx].factors)
        {
            if (factor.allIdentity())
            {
                for (uint const d_ord : factor.deriv_orders)
                    coeff_multiplier *= std::pow((G(1.) / cappa_coeff), G(d_ord));
            }
        }

        terms[term_idx].coeff_const_part *= coeff_multiplier;
    }
}

template <typename T, typename G>
T getFDDerivative(const array::Array<T>& funcvals, const prod::Domain1D<G>& domain, const bool on_left, const uint order)
{
    T deriv_val;

    switch (order)
    {
    case 0:
        if (on_left)
            deriv_val = funcvals.at(0);
        else
            deriv_val = funcvals.at(-1);
        break;

    case 1:
        if (on_left)
        {
            std::cout << "from: " << funcvals.at(0) << ' ' << funcvals.at(1) << ' ' << funcvals.at(2) << '\n';
            deriv_val = (-T(3.) * funcvals.at(0) + T(4.) * funcvals.at(1) - funcvals.at(2)) / (T(2.) * T(domain.getStep()));
        }
        else
        {
            // std::cout << "from: " << funcvals.at(-1) << ' ' << funcvals.at(-2) << ' ' << funcvals.at(-3) << '\n';
            // std::cout << -T(3.) * funcvals.at(-1) << ' ' << T(4.) * funcvals.at(-2) << ' ' << - funcvals.at(-3) << ' ' << (-T(3.) * funcvals.at(-1) + T(4.) * funcvals.at(-2) - funcvals.at(-3)) <<'\n';
            deriv_val = (T(3.) * funcvals.at(-1) - T(4.) * funcvals.at(-2) + funcvals.at(-3)) / (T(2.) * T(domain.getStep()));
        }
        break;
    
    case 2:
        if (on_left) 
            deriv_val = (T(35.) * funcvals.at(0) - T(104.) * funcvals.at(1) + T(114.) * funcvals.at(2) -
                         T(56.) * funcvals.at(3) + T(11.) * funcvals.at(4)) / (T(12.) * T(std::pow(domain.getStep(), 2)));
        else
            deriv_val = (T(35.) * funcvals.at(-1) - T(104.) * funcvals.at(-2) + T(114.) * funcvals.at(-3) -
                         T(56.) * funcvals.at(-4) + T(11.) * funcvals.at(-5)) / (T(12.) * T(std::pow(domain.getStep(), 2)));
        break;

    case 3:
        if (on_left) 
            deriv_val = T(-1) * (-T(5.) * funcvals.at(0) + T(18.) * funcvals.at(1) - T(24.) * funcvals.at(2) + 
                          T(14.) * funcvals.at(3) - T(3.) * funcvals.at(4)) / (T(2.) * T(std::pow(domain.getStep(), 3)));
        else
            deriv_val = T(-1) * (-T(5.) * funcvals.at(-1) + T(18.) * funcvals.at(-2) - T(24.) * funcvals.at(-3) + 
                          T(14.) * funcvals.at(-4) - T(3.) * funcvals.at(-5)) / (T(2.) * T(std::pow(domain.getStep(), 3)));        
        break;
    // case 4:
    //     if (on_left) 
    //         deriv_val = ( - T(5.) * domain.at(0) + T(4.) * domain.at(1) - domain.at(2)) / (T(2.) * domain.getStep());
    //     else
    //         deriv_val = ( - T(3.) * domain.at(-3) + T(4.) * domain.at(-2) - domain.at(-1)) / (T(2.) * domain.getStep());
    //     break;

    default:
        deriv_val = 0;
        break;
    }

    std::cout << "calculating FD derivative of order: " << order << " on left?" << on_left;
    std::cout << " val " << deriv_val << '\n';
    return deriv_val;
}

template <typename T, typename G>
std::pair<uint, std::vector<T>> getParamsFromSolution(const array::Array<T>& values,
                                                      const uint eq_order,
                                                      luint freq_num,
                                                      const prod::Domain1D<G>& domain)
{
    array::Array<T> temp_params, parameters(0), values_periodized = values; 
    array::Array<T> tmatched_grid = array::matchTypes<T, G>(domain.getGrid(true));
    
    luint dsize = domain.size(true);
    if (freq_num <= 0 || freq_num > dsize)
        freq_num = domain.size(true);

    if (freq_num % 2 == 1)
        freq_num += 1;

    std::vector<T> poly_coeffs_inv_order(eq_order + 1);
    for (uint pidx = 0; pidx < eq_order + 1; pidx++)
    {
        poly_coeffs_inv_order.at(pidx) = (getFDDerivative(values, domain, false, eq_order - pidx) -
                                          getFDDerivative(values, domain, true,  eq_order - pidx)) /
                                         (domain.right(true) - domain.left());

        for (uint subidx = 0; subidx < pidx; subidx++)
        {
            poly_coeffs_inv_order.at(pidx) -= poly_coeffs_inv_order.at(subidx) * 
                                             T(std::pow(domain.right() - domain.left(), pidx - subidx)) / // True
                                             T(fourier::factorialStraight(pidx - subidx + 1));
        }

        array::Array<T> tmp_arr = tmatched_grid.power(eq_order + 1 - pidx);
        T tmp = poly_coeffs_inv_order.at(pidx);
        tmp_arr = tmp * tmp_arr / T(fourier::factorialStraight(eq_order + 1 - pidx));
        values_periodized = values_periodized - tmp_arr;
    }

    std::reverse(poly_coeffs_inv_order.begin(), poly_coeffs_inv_order.end());
    temp_params.from_vector(poly_coeffs_inv_order);

    array::Array<T> fftcomp = fourier::fft<T>(values_periodized.get_slice(std::make_tuple(0, -1, 1))) / T(dsize); // Check types & misc info

    parameters.append(fftcomp.get_slice(std::make_tuple(0, luint(freq_num/2), 1)));
    parameters.append(fftcomp.get_slice(std::make_tuple(dsize - luint(freq_num/2), dsize, -1)));
    parameters.append(temp_params);

    return std::make_pair(1, parameters.to_vector());
}

template <typename T, typename G>
std::pair<uint, std::vector<T>> parseAprioriSolution(PyObject* apriori_sol, 
                                                     const luint& freq, 
                                                     const prod::Domain1D<G>& domain,
                                                     const std::vector<equation::Equation<T, G>>& equations,
                                                     PyObject* numpy,
                                                     PyObject* torch)
{
    // auto [variables, orders]: as std::pair<std::set<uint>, std::map<uint, uint>> 
    auto [variables, orders] = equation::aggregateSystemVarInfo<T, G>(equations);

    if (!PyList_Check(apriori_sol))
    {
        return std::make_pair(1, std::vector<T>());
    }

    Py_ssize_t psize = PyList_Size(apriori_sol);
    if (uint(psize) != equations.size())
    {
        std::cout << "Can not parse apriori solutions due to mismatching lengths: ";
        std::cout << uint(psize) << " vs " << equations.size() << '\n';
        return std::make_pair(0, std::vector<T>());
    }


    // luint total_ord_params = freq * luint(psize);

    std::vector<T> params;
    // params.reserve(total_ord_params);

    std::pair<uint, array::Array<T>> single_sol_vals;
    std::pair<uint, std::vector<T>>  single_sols_params;

    PyObject* single_solution;
    for (Py_ssize_t idx = 0; idx < psize; idx++)
    {        
        single_solution = PyList_GetItem(apriori_sol, idx);

        single_sol_vals = prepareArr<T>(single_solution, numpy, torch);
        
        single_sols_params = getParamsFromSolution<T, G>(single_sol_vals.second, 
                                                                               orders.at(uint(idx)),
                                                                               freq,
                                                                               domain);

        params.insert(params.end(),
                      std::move_iterator(single_sols_params.second.begin()), 
                      std::move_iterator(single_sols_params.second.end()));
    }

    return std::make_pair(uint(1), params);
}

#ifdef __cplusplus
extern "C" {
#endif

PyObject* galliteSolve(PyObject *pyequation, PyObject *pygrid, PyObject *pyconditions, 
                       PyObject *parameter_dict, PyObject *apriori_solution_info) // , PyObject *reference_solution_info
{
    PyObject *sys = nullptr;

    sys = PyImport_ImportModule((const char*)"sys");
    if (!sys)
    {
        std::cout << "Failed to import sys\n";
        Py_DecRef(sys);
    }

    PyObject* sys_path = PyObject_GetAttrString(sys, "path");
    PyObject* folder_path = PyUnicode_FromString((const char*) "./src/python");
    PyList_Append(sys_path, folder_path);

    using G = long double;
    using T = std::complex<G>;

    // Solver parameter specification. TODO: consider separating into a new function
    uint legendre_poly_ord = parse_parameter(parameter_dict, (const char*) "legendre_poly_ord", long(3));
    uint n_freq = parse_parameter(parameter_dict, (const char*) "n_frequencies", long(0));
    bool levenberg_marquardt = (parse_parameter(parameter_dict, (const char*) "levenberg_marquardt_on", long(0))) ? true : false;
    bool armijo_on = (parse_parameter(parameter_dict, (const char*) "armijo_on", long(0))) ? true : false;
    uint include_heaviside = parse_parameter(parameter_dict, (const char*) "heaviside_components", long(0));
    uint epochs_max = parse_parameter(parameter_dict, (const char*) "epochs_max", long(1E2));
    bool apriori_used_as_initials = parse_parameter(parameter_dict, (const char*) "apriori_as_initials", long(0)) ? true : false;

    PyObject *numpy = nullptr, *torch = nullptr;
    numpy = pyloaders::numpyInit();
    torch = pyloaders::torchInit();

    std::pair<uint, array::Array<G>> grid;
    grid = prepareArr<G>(pygrid, numpy, torch);
    if (!grid.first)
    {
        Py_DecRef(numpy); Py_DecRef(torch);
        Py_DecRef(sys);
        std::cout << "Warning! Solver did not manage to parse grid object. Returning null solution object.\n";
        return NULL;
    }

    gallite::prod::Domain1D<G> domain(grid.second, legendre_poly_ord, true);

    std::cout << "Grid initialized\n";

    //  equations;
    std::pair<uint, std::vector<equation::Equation<T, G>>>equations(prepareEquations<T, G>(pyequation, numpy, torch, domain));
    if (!equations.first)
    {
        Py_DecRef(numpy); Py_DecRef(torch);
        Py_DecRef(sys);
        std::cout << "Warning! Solver did not manage to parse equations. Returning null solution object.\n";
        return NULL;
    }

    std::cout << "Equations initialized!\n";

    std::pair<uint, std::vector<operators::BoundaryCond<G, T>>> conditions;
    conditions = prepareCond<G, T>(pyconditions, numpy, torch, domain);
    if (!conditions.first)
    {
        Py_DecRef(numpy); Py_DecRef(torch);
        Py_DecRef(sys);
        std::cout << "Warning! Solver did not manage to parse conditions. Returning null solution object.\n";
        return NULL;
    }

    std::cout << "Condidtions initialized!\n";

    G cappa_coeff = G(2.) * equation::getPI<G>() / (domain.right() + domain.getStep() - domain.left()); // + domain.getStep()
    array::Array<G> corr_grid = (domain.grid - domain.left()) * cappa_coeff;
    domain = prod::Domain1D<G>(corr_grid, legendre_poly_ord, false);
    if ((domain.size(true) & (domain.size(true) - 1)) != 0)
        throw std::runtime_error("FFT grid size domain.size(true) must be a power of 2!");    
    std::cout << "Corrected domain: from " << domain.left() << " to " << domain.right() << '\n';
    std::cout << "Diff: " << domain.getStep() << " vs " << (domain.right(true) - domain.left()) / G(domain.size(true)) << '\n';

    gallite::array::Array<G> freqs_init = fourier::fftfreq<G>(domain.size(true),  
                                                              domain.getStep());

    domain.setFreqs(freqs_init);

// For N = 2^m input points on [a, b]:
    if (!(domain.size(true) == grid.second.size()))
        throw std::runtime_error("Assertion 0 failed"); // FFT length = N (power of 2)
    if (!(domain.size(false) == grid.second.size() + 1))
        throw std::runtime_error("Assertion 1 failed"); // Closed grid = N + 1 nodes
    if (!(std::abs(domain.left() - G(0)) < G(1e-12)))
        throw std::runtime_error("Assertion 2 failed"); // tau_0 == 0
    if (!(std::abs(domain.right(false) - G(2) * equation::getPI<G>()) < G(1e-12)))
        throw std::runtime_error("Assertion 3 failed"); // tau_N == 2*pi
    if (!(std::abs(domain.right(true) + domain.getStep() - G(2) * equation::getPI<G>()) < G(1e-12))) 
        throw std::runtime_error("Assertion 4 failed"); // tau_{N-1} + delta == 2*pi
    if (!(std::abs(G(domain.size(true)) * domain.getStep() - G(2) * equation::getPI<G>()) < G(1e-12))) 
        throw std::runtime_error("Assertion 5 failed"); // N * delta == 2*pi

    std::cout << "Sanity checks safely passed!";
    // And frequencies satisfy:
    // 2 * PI * freqs[k] == k  (exact integer for k = 0, 1, ..., N/2-1, -N/2, ..., -1)
    
    // TODO: specify variables and orders from objects

    integrate::Integrate<T, G> integrator(equations.second,
                                          domain,
                                          conditions.second,
                                          n_freq,
                                          include_heaviside);

    std::cout << "levenberg_marquardt flag is " << uint(levenberg_marquardt) << '\n';

    bool apriori_passed = false;
    // UNUSED(apriori_passed); UNUSED(apriori_solution_info);

    if (apriori_solution_info != Py_None)
    {
        apriori_passed = true;

        std::pair<uint, std::vector<T>> apriori_params = parseAprioriSolution<T, G>(apriori_solution_info,
                                                                                    n_freq,
                                                                                    domain,
                                                                                    equations.second,
                                                                                    numpy,
                                                                                    torch);
        // std::cout << "State in general interface: \n";
        // for (auto const& val : apriori_params.second)
        //     std::cout << val << ' ';
        // std::cout << '\n';
        integrator.setAproriSolution(equations.second, apriori_params.second, apriori_used_as_initials);
    }
    else
    {
        UNUSED(apriori_passed);
        UNUSED(apriori_solution_info);
    }

    integrator.solve(epochs_max, levenberg_marquardt, armijo_on); // Maybe, use N-R solve method to set custom termination precision
    
    std::map<uint, std::pair<array::Array<T>, array::Array<T>>> solution_arrays = integrator.getSplitSolutions(domain.getGrid(true));

    Py_ssize_t solutions_components = solution_arrays.size();

    PyObject* solution_poly = PyList_New(solutions_components);
    PyObject* solution_fourier = PyList_New(solutions_components);
    PyObject* solution = PyList_New(2);
    
    for (Py_ssize_t idx = 0; idx < solutions_components; idx++)
    {
        PyList_SetItem(solution_fourier, idx, solution_arrays.at(uint(idx)).first.to_numpy(numpy));
        PyList_SetItem(solution_poly, idx, solution_arrays.at(uint(idx)).second.to_numpy(numpy));
    }

    Py_INCREF(solution_poly); Py_INCREF(solution_fourier); Py_INCREF(solution);

    Py_DecRef(numpy); Py_DecRef(torch);
    Py_DecRef(sys);

    PyList_SetItem(solution, 0, solution_fourier);
    PyList_SetItem(solution, 1, solution_poly);

    return solution;
}

#ifdef __cplusplus
}
#endif

// Explicit instantations

// Conditions parser

template std::pair<uint, std::vector<equation::Factor<complexf, float>>> 
    formFactors<complexf, float>(std::vector<std::vector<uint>> vars,
                                 std::vector<std::vector<uint>> term_deriv_axes,
                                 std::vector<uint> powers,
                                 std::vector<onfunc::AbstractFuncOnFunc<complexf>*> &funcs_on_funcs);

template std::pair<uint, std::vector<equation::Factor<complexf, complexf>>> 
    formFactors<complexf, complexf>(std::vector<std::vector<uint>> vars,
                                    std::vector<std::vector<uint>> term_deriv_axes,
                                    std::vector<uint> powers,
                                    std::vector<onfunc::AbstractFuncOnFunc<complexf>*> &funcs_on_funcs);

template std::pair<uint, std::vector<equation::Factor<complexd, double>>> 
    formFactors<complexd, double>(std::vector<std::vector<uint>> vars,
                                  std::vector<std::vector<uint>> term_deriv_axes,
                                  std::vector<uint> powers,
                                  std::vector<onfunc::AbstractFuncOnFunc<complexd>*> &funcs_on_funcs);

template std::pair<uint, std::vector<equation::Factor<complexd, complexd>>> 
    formFactors<complexd, complexd>(std::vector<std::vector<uint>> vars,
                                    std::vector<std::vector<uint>> term_deriv_axes,
                                    std::vector<uint> powers,
                                    std::vector<onfunc::AbstractFuncOnFunc<complexd>*> &funcs_on_funcs);

template std::pair<uint, std::vector<equation::Factor<complexdd, long double>>> 
    formFactors<complexdd, long double>(std::vector<std::vector<uint>> vars, 
                                        std::vector<std::vector<uint>> term_deriv_axes,
                                        std::vector<uint> powers,
                                        std::vector<onfunc::AbstractFuncOnFunc<complexdd>*> &funcs_on_funcs);

template std::pair<uint, std::vector<equation::Factor<complexdd, complexdd>>> 
    formFactors<complexdd, complexdd>(std::vector<std::vector<uint>> vars,
                                      std::vector<std::vector<uint>> term_deriv_axes,
                                      std::vector<uint> powers,
                                      std::vector<onfunc::AbstractFuncOnFunc<complexdd>*> &funcs_on_funcs);

// termFromPythonic

template std::pair<uint, equation::Term<complexf, float>> termFromPythonic<complexf, float>(PyObject* term_pydict,
                                                                                            PyObject* numpy,
                                                                                            PyObject* torch);

template std::pair<uint, equation::Term<complexf, complexf>> termFromPythonic<complexf, complexf>(PyObject* term_pydict,
                                                                                                  PyObject* numpy,
                                                                                                  PyObject* torch);

template std::pair<uint, equation::Term<complexd, double>> termFromPythonic<complexd, double>(PyObject* term_pydict,
                                                                                              PyObject* numpy,
                                                                                              PyObject* torch);

template std::pair<uint, equation::Term<complexd, complexd>> termFromPythonic<complexd, complexd>(PyObject* term_pydict,
                                                                                                  PyObject* numpy,
                                                                                                  PyObject* torch);

template std::pair<uint, equation::Term<complexdd, long double>> 
    termFromPythonic<complexdd, long double>(PyObject* term_pydict,
                                             PyObject* numpy,
                                             PyObject* torch);

template std::pair<uint, equation::Term<complexdd, complexdd>> 
    termFromPythonic<complexdd, complexdd>(PyObject* term_pydict,
                                           PyObject* numpy,
                                           PyObject* torch);

// errorEquationsCreation

template std::pair<uint, std::vector<equation::Equation<complexf, float>>> 
    errorEquationsCreation<complexf, float>();

template std::pair<uint, std::vector<equation::Equation<complexf, complexf>>>
    errorEquationsCreation<complexf, complexf>();

template std::pair<uint, std::vector<equation::Equation<complexd, double>>>
    errorEquationsCreation<complexd, double>();

template std::pair<uint, std::vector<equation::Equation<complexd, complexd>>>
    errorEquationsCreation<complexd, complexd>();

template std::pair<uint, std::vector<equation::Equation<complexdd, long double>>>
    errorEquationsCreation<complexdd, long double>();

template std::pair<uint, std::vector<equation::Equation<complexdd, complexdd>>>
    errorEquationsCreation<complexdd, complexdd>();

// prepareEquations

template std::pair<uint, std::vector<equation::Equation<complexf, float>>>
    prepareEquations<complexf, float>(PyObject* system_pylist,
                                      PyObject* numpy,
                                      PyObject* torch,
                                      const prod::Domain1D<float>& domain);

template std::pair<uint, std::vector<equation::Equation<complexf, complexf>>>
    prepareEquations<complexf, complexf>(PyObject* system_pylist,
                                         PyObject* numpy,
                                         PyObject* torch,
                                         const prod::Domain1D<complexf>& domain);

template std::pair<uint, std::vector<equation::Equation<complexd, double>>>
    prepareEquations<complexd, double>(PyObject* system_pylist,
                                       PyObject* numpy,
                                       PyObject* torch,
                                       const prod::Domain1D<double>& domain);

template std::pair<uint, std::vector<equation::Equation<complexd, complexd>>>
    prepareEquations<complexd, complexd>(PyObject* system_pylist,
                                         PyObject* numpy,
                                         PyObject* torch,
                                         const prod::Domain1D<complexd>& domain);

template std::pair<uint, std::vector<equation::Equation<complexdd, long double>>>
    prepareEquations<complexdd, long double>(PyObject* system_pylist,
                                             PyObject* numpy,
                                             PyObject* torch,
                                             const prod::Domain1D<long double>& domain);

template std::pair<uint, std::vector<equation::Equation<complexdd, complexdd>>>
    prepareEquations<complexdd, complexdd>(PyObject* system_pylist,
                                           PyObject* numpy,
                                           PyObject* torch,
                                           const prod::Domain1D<complexdd>& domain);

// errorGridCreation

template std::pair<uint, array::Array<float>> prepareArr<float>(PyObject* pygrid, 
                                                                PyObject* numpy,
                                                                PyObject* torch);

template std::pair<uint, array::Array<complexf>> prepareArr<complexf>(PyObject* pygrid, 
                                                                      PyObject* numpy,
                                                                      PyObject* torch);

template std::pair<uint, array::Array<double>> prepareArr<double>(PyObject* pygrid, 
                                                                  PyObject* numpy,
                                                                  PyObject* torch);

template std::pair<uint, array::Array<complexd>> prepareArr<complexd>(PyObject* pygrid, 
                                                                      PyObject* numpy,
                                                                      PyObject* torch);

template std::pair<uint, array::Array<long double>> prepareArr<long double>(PyObject* pygrid, 
                                                                            PyObject* numpy,
                                                                            PyObject* torch);

template std::pair<uint, array::Array<complexdd>> prepareArr<complexdd>(PyObject* pygrid, 
                                                                        PyObject* numpy,
                                                                        PyObject* torch);

// errorCondCreation

template std::pair<uint, std::vector<operators::BoundaryCond<float, complexf>>> 
    errorCondCreation<complexf, float>();

template std::pair<uint, std::vector<operators::BoundaryCond<complexf, complexf>>> 
    errorCondCreation<complexf, complexf>();

template std::pair<uint, std::vector<operators::BoundaryCond<double, complexd>>> 
    errorCondCreation<complexd, double>();

template std::pair<uint, std::vector<operators::BoundaryCond<complexd, complexd>>>
    errorCondCreation<complexd, complexd>();

template std::pair<uint, std::vector<operators::BoundaryCond<long double, complexdd>>>
    errorCondCreation<complexdd, long double>();

template std::pair<uint, std::vector<operators::BoundaryCond<complexdd, complexdd>>>
    errorCondCreation<complexdd, complexdd>();

// prepareCond

template std::pair<uint, std::vector<operators::BoundaryCond<float, complexf>>> 
    prepareCond<float, complexf>(PyObject* cond_pylist, PyObject* numpy, PyObject* torch,
                                 const prod::Domain1D<float>& domain);

template std::pair<uint, std::vector<operators::BoundaryCond<complexf, complexf>>> 
    prepareCond<complexf, complexf>(PyObject* cond_pylist, PyObject* numpy, PyObject* torch,
                                    const prod::Domain1D<complexf>& domain);

template std::pair<uint, std::vector<operators::BoundaryCond<double, complexd>>> 
    prepareCond<double, complexd>(PyObject* cond_pylist, PyObject* numpy, PyObject* torch,
                                  const prod::Domain1D<double>& domain);

template std::pair<uint, std::vector<operators::BoundaryCond<complexd, complexd>>> 
    prepareCond<complexd, complexd>(PyObject* cond_pylist, PyObject* numpy, PyObject* torch,
                                    const prod::Domain1D<complexd>& domain);

template std::pair<uint, std::vector<operators::BoundaryCond<long double, complexdd>>> 
    prepareCond<long double, complexdd>(PyObject* cond_pylist, PyObject* numpy, PyObject* torch,
                                        const prod::Domain1D<long double>& domain);

template std::pair<uint, std::vector<operators::BoundaryCond<complexdd, complexdd>>> 
    prepareCond<complexdd, complexdd>(PyObject* cond_pylist, PyObject* numpy, PyObject* torch,
                                      const prod::Domain1D<complexdd>& domain);

// termsToStandardInterval

template void termsToStandardInterval<complexf, float>(std::vector<equation::Term<complexf, float>>& terms, 
                                                       const prod::Domain1D<float>& initial_domain);

template void termsToStandardInterval<complexf, complexf>(std::vector<equation::Term<complexf, complexf>>& terms, 
                                                          const prod::Domain1D<complexf>& initial_domain);

template void termsToStandardInterval<complexd, double>(std::vector<equation::Term<complexd, double>>& terms, 
                                                        const prod::Domain1D<double>& initial_domain);

template void termsToStandardInterval<complexd, complexd>(std::vector<equation::Term<complexd, complexd>>& terms, 
                                                          const prod::Domain1D<complexd>& initial_domain);

template void termsToStandardInterval<complexdd, long double>(std::vector<equation::Term<complexdd, long double>>& terms,
                                                              const prod::Domain1D<long double>& initial_domain);

template void termsToStandardInterval<complexdd, complexdd>(std::vector<equation::Term<complexdd, complexdd>>& terms, 
                                                            const prod::Domain1D<complexdd>& initial_domain);

// getFDDerivative

// template float getFDDerivative<float, float>(const array::Array<float>& funcvals, 
//                                              const prod::Domain1D<float>& domain,
//                                              const bool on_left, const uint order);

template complexf getFDDerivative<complexf, float>(const array::Array<complexf>& funcvals, 
                                                   const prod::Domain1D<float>& domain, 
                                                   const bool on_left, const uint order);

template complexf getFDDerivative<complexf, complexf>(const array::Array<complexf>& funcvals, 
                                                      const prod::Domain1D<complexf>& domain, 
                                                      const bool on_left, const uint order);

// template double getFDDerivative<double, double>(const array::Array<double>& funcvals, 
//                                                 const prod::Domain1D<double>& domain,
//                                                 const bool on_left, const uint order);

template complexd getFDDerivative<complexd, double>(const array::Array<complexd>& funcvals, 
                                                    const prod::Domain1D<double>& domain, 
                                                    const bool on_left, const uint order);

template complexd getFDDerivative<complexd, complexd>(const array::Array<complexd>& funcvals, 
                                                      const prod::Domain1D<complexd>& domain, 
                                                      const bool on_left, const uint order);

// template long double getFDDerivative<long double, long double>(const array::Array<long double>& funcvals, 
//                                                                const prod::Domain1D<long double>& domain,
//                                                                const bool on_left, const uint order);

template complexdd getFDDerivative<complexdd, long double>(const array::Array<complexdd>& funcvals, 
                                                           const prod::Domain1D<long double>& domain, 
                                                           const bool on_left, const uint order);

template complexdd getFDDerivative<complexdd, complexdd>(const array::Array<complexdd>& funcvals, 
                                                         const prod::Domain1D<complexdd>& domain, 
                                                         const bool on_left, const uint order);

// getParamsFromSolution

// template std::pair<uint, std::vector<float>>
//     getParamsFromSolution<float, float>(const array::Array<float>& values,
//                                         const uint eq_order,
//                                         luint freq_num,
//                                         const prod::Domain1D<float>& domain);

template std::pair<uint, std::vector<complexf>>
    getParamsFromSolution<complexf, float>(const array::Array<complexf>& values,
                                           const uint eq_order,
                                           luint freq_num,
                                           const prod::Domain1D<float>& domain);

template std::pair<uint, std::vector<complexf>>
    getParamsFromSolution<complexf, complexf>(const array::Array<complexf>& values,
                                              const uint eq_order,
                                              luint freq_num,
                                              const prod::Domain1D<complexf>& domain);

// template std::pair<uint, std::vector<double>>
//     getParamsFromSolution<double, double>(const array::Array<double>& values,
//                                           const uint eq_order,
//                                           luint freq_num,
//                                           const prod::Domain1D<double>& domain);

template std::pair<uint, std::vector<complexd>>
    getParamsFromSolution<complexd, double>(const array::Array<complexd>& values,
                                            const uint eq_order,
                                            luint freq_num,
                                            const prod::Domain1D<double>& domain);

template std::pair<uint, std::vector<complexd>>
    getParamsFromSolution<complexd, complexd>(const array::Array<complexd>& values,
                                              const uint eq_order,
                                              luint freq_num,
                                              const prod::Domain1D<complexd>& domain);

// template std::pair<uint, std::vector<long double>>
//     getParamsFromSolution<long double, long double>(const array::Array<long double>& values,
//                                                     const uint eq_order,
//                                                     luint freq_num,
//                                                     const prod::Domain1D<long double>& domain);

template std::pair<uint, std::vector<complexdd>>
    getParamsFromSolution<complexdd, long double>(const array::Array<complexdd>& values,
                                                  const uint eq_order,
                                                  luint freq_num,
                                                  const prod::Domain1D<long double>& domain);

template std::pair<uint, std::vector<complexdd>>
    getParamsFromSolution<complexdd, complexdd>(const array::Array<complexdd>& values,
                                                const uint eq_order,
                                                luint freq_num,
                                                const prod::Domain1D<complexdd>& domain);

// parseAprioriSolution

// template std::pair<uint, std::vector<float>>
//     parseAprioriSolution<float, float>(PyObject* apriori_sol, 
//                                        const luint& freq, 
//                                        const prod::Domain1D<float>& domain,
//                                        const std::vector<equation::Equation<float, float>>& equations,
//                                        PyObject* numpy,
//                                        PyObject* torch);

template std::pair<uint, std::vector<complexf>>
    parseAprioriSolution<complexf, float>(PyObject* apriori_sol, 
                                          const luint& freq, 
                                          const prod::Domain1D<float>& domain,
                                          const std::vector<equation::Equation<complexf, float>>& equations,
                                          PyObject* numpy,
                                          PyObject* torch);

template std::pair<uint, std::vector<complexf>>
    parseAprioriSolution<complexf, complexf>(PyObject* apriori_sol, 
                                          const luint& freq, 
                                          const prod::Domain1D<complexf>& domain,
                                          const std::vector<equation::Equation<complexf, complexf>>& equations,
                                          PyObject* numpy,
                                          PyObject* torch);


// template std::pair<uint, std::vector<double>>
//     parseAprioriSolution<double, double>(PyObject* apriori_sol, 
//                                        const luint& freq, 
//                                        const prod::Domain1D<double>& domain,
//                                        const std::vector<equation::Equation<double, double>>& equations,
//                                        PyObject* numpy,
//                                        PyObject* torch);

template std::pair<uint, std::vector<complexd>>
    parseAprioriSolution<complexd, double>(PyObject* apriori_sol, 
                                           const luint& freq, 
                                           const prod::Domain1D<double>& domain,
                                           const std::vector<equation::Equation<complexd, double>>& equations,
                                           PyObject* numpy,
                                           PyObject* torch);

template std::pair<uint, std::vector<complexd>>
    parseAprioriSolution<complexd, complexd>(PyObject* apriori_sol, 
                                             const luint& freq, 
                                             const prod::Domain1D<complexd>& domain,
                                             const std::vector<equation::Equation<complexd, complexd>>& equations,
                                             PyObject* numpy,
                                             PyObject* torch);

// template std::pair<uint, std::vector<long double>>
//     parseAprioriSolution<long double, long double>(PyObject* apriori_sol, 
//                                                    const luint& freq, 
//                                                    const prod::Domain1D<long double>& domain,
//                                                    const std::vector<equation::Equation<long double, 
//                                                                                         long double>>& equations,
//                                                    PyObject* numpy,
//                                                    PyObject* torch);

template std::pair<uint, std::vector<complexdd>>
    parseAprioriSolution<complexdd, long double>(PyObject* apriori_sol, 
                                                 const luint& freq, 
                                                 const prod::Domain1D<long double>& domain,
                                                 const std::vector<equation::Equation<complexdd, 
                                                                                      long double>>& equations,
                                                 PyObject* numpy,
                                                 PyObject* torch);

template std::pair<uint, std::vector<complexdd>>
    parseAprioriSolution<complexdd, complexdd>(PyObject* apriori_sol, 
                                               const luint& freq, 
                                               const prod::Domain1D<complexdd>& domain,
                                               const std::vector<equation::Equation<complexdd, 
                                                                                    complexdd>>& equations,
                                               PyObject* numpy,
                                               PyObject* torch);

} // namespace gallite