#pragma once

#include <Python.h>
#include <complex>
#include <vector>
#include <functional>
#include <iostream>

#include "array/array.hpp"

#include "core/equation.hpp"
#include "core/onfunc.hpp"
#include "core/integrate.hpp"
#include "pythontools/pyloaders.hpp"

namespace gallite{

#ifdef __cplusplus
extern "C" {
#endif

#define PyGallite_Solve_NUM 0
#define PyGallite_Solve_RETURN PyObject // Is it even possible?
#define PyGallite_Solve_PROTO () // Make prototype of callable function to solve ODE

#ifdef GALLITE_MODULE

static PyGallite_Solve_RETURN PyGallite_Solve PyGallite_Solve_PROTO;

#else

static void **PyGallite_API;

// IMPLEMENT CAPSULE IMPORT

static int import_pyGallite(void)
{
    PyGallite_API = (void **)PyCapsule_Import("gallite._C_API", 0);
    return (PyGallite_API != NULL) ? 0 : -1;    
}

#endif

#ifdef __cplusplus
}
#endif


void parseTermDictElem(PyObject* pylist, std::vector<std::vector<int>>& term_info) // maybe, switch to unsigned int?
{
    Py_ssize_t psize = PyList_Size(pylist);
    term_info.reserve(int(psize));

    PyObject *factor_list, *arg_val;

    for (Py_ssize_t tidx = 0; tidx < psize; tidx++)
    {
        factor_list = PyList_GetItem(pylist, tidx);
        if (!factor_list || !PyList_Check(factor_list))
        {
            Py_DecRef(factor_list);
            Py_DecRef(pylist);
            throw std::runtime_error("Incorrect format of equations lists.");
        }

        Py_ssize_t factor_psize = PyList_Size(factor_list);
        std::vector<int> factor_info;
        factor_info.reserve(int(factor_psize));     

        for (Py_ssize_t fidx = 0; fidx < factor_psize; fidx++)
        {
            arg_val = PyList_GetItem(factor_list, fidx);
            if (!factor_list || !PyLong_Check(arg_val))
            {
                Py_DecRef(arg_val);
                Py_DecRef(factor_list);
                Py_DecRef(pylist);
                throw std::runtime_error("Incorrect format of a factor in equations lists.");
            }
            factor_info.push_back(static_cast <int> (PyLong_AsLong(arg_val)));
        }
    }

    Py_DecRef(arg_val);
    Py_DecRef(factor_list);
}

// template <typename T>
// std::vector<std::vector<T>> parseTermDictElem(PyObject* pylist, char type_key, PyObject* valtype, 
//                                               PyObject* default_elem, PyObject* torch, 
//                                               PyObject* numpy, bool valtype_admit = true)
// {
//     // type_key must be 'i', 'f', 't', 'c'
//     if (PyList_Check(pylist))
//     {
//         throw std::invalid_argument("Expected term info to be passed as list.")
//         // Implement error handling logic 
//     }

//     Py_ssize_t psize = PyList_Size(pylist);
//     std::vector<std::vector<T>> res;
//     res.reserve(int(psize));

//     PyObject* temp;

//     for (Py_ssize_t idx = 0; idx < psize; idx++)
//     {
//         temp = PyList_GetItem(pylist, idx);
//         if (type_key == 'i') // Work with constexpr to make viable multiple type usages
//             res.push_back(T(PyLong_AsLong(temp)));   // Static methods to set values;
//         else if (type_key == 'f')
//             res.push_back(T(PyFloat_FromDouble(temp)));
//         else if (type_key == 't')
//         {
//             int input_count = ... ;
//             int output_count = ... ;
//             pyonfuncs::TorchNNFunc<T> torch_on_func(temp, torch, input_count, output_count);
//             res.push_back(onfunc::TorchFuncOnFunc(ADD_VARS, ADD_DORDS, torch_on_func, NN_OUTPUT_IDX, false)) // 
//         }

//     }
//     // TODO: implement logic in response to T type

//     return res;
// }

template <typename T, typename G>
std::vector<equation::Factor<T, G>> formFactors(std::vector<std::vector<int>> vars, // Switch elsewhere to int?
                                                std::vector<std::vector<int>> term_deriv_axes,
                                                std::vector<int> powers,
                                                std::vector<onfunc::GenericFuncOnFunc<T, G>> funcs_on_funcs)
{
    int vsize = vars.size();
    if (vsize != term_deriv_axes.size() || vsize != powers.size() || vsize != funcs_on_funcs.size())
        throw std::runtime_error("Term defined with inconsistent number of Factor-obj constructor arguments.");

    std::vector<equation::Factor<T, G>> res;
    equation::Factor<T, G> created_factor();
    for (int idx = 0; idx < vsize; idx++)
    {
        created_factor = equation::Factor<T, G>(vars[idx], term_deriv_axes[idx], powers[idx], funcs_on_funcs[idx]);
        res.push_back(created_factor);
    }
    return res;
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
    outputs = PyLong_AsLong( PyObject_GetAttrString(layer, (const char*) "in_features") );

    Py_DecRef(layer);
    return std::make_pair(inputs, outputs);
}

template <typename T, typename G>
equation::Term<T, G> termFromPythonic(const PyObject* term_pydict, const PyObject* numpy, const PyObject* torch)
{
    using gallite::onfunc::identityMap;

    std::vector<std::vector<int>> vars;
    std::vector<std::vector<int>> term_deriv_axes;
    std::vector<int> powers;
    std::vector<onfunc::GenericFuncOnFunc<T, G>> funcs_on_funcs;

    std::pair<T, std::function<T(G)>> coeff;

    PyObject* pyvars = PyDict_GetItemString(term_pydict, (const char*) "var");
    Py_ssize_t psize = PyList_Size(pyvars);

    int size(psize);

    Py_ssize_t pos = 0; 
    PyObject *key, *value;

    while (PyDict_Next(term_pydict, &pos, &key, &value)) 
    {
        if (!strcmp(key, (const char*) "coeff"))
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

                coeff = std::make_pair( T(1.), std::function<T(G)>([pyeval = value](G arg)
                                                                   {return PyObject_CallOneArg(pyeval)}) ); // Introduce pythonic eval function
            }
            else
            {
                std::cout << "Incorrect form of coefficients, set coeff as ones." << '\n';
                coeff = std::make_pair( T(1.), ones_func);
            }
        }
        else if (!strcmp(key, (const char*) "var"))
        {
            parseTermDictElem<int>(value, vars);
        }
        else if (!strcmp(key, (const char*) "pow"))
        {
            continue;
        }
        else
        {
            parseTermDictElem<int>(value, term_deriv_axes);
        }
    }
    Py_DecRef(key); Py_DecRef(value);

    PyObject *term_pows, *separate_pow;
    term_pows = PyDict_GetItem(term_pydict, (const char *) "pow");
    Py_ssize_t powsize = PyList_Size(term_pows);
    powers.reserve(int(powsize)); funcs_on_funcs.reserve(int(powsize));

    PyObject *numpy_ufunc, *torch_modulelist, *torch_sequential;
    numpy_ufunc = PyDict_GetItemString(numpy, (const char *) "ufunc");
    torch_modulelist = PyDict_GetItemString(torch, (const char *) "nn");
    torch_sequential = PyDict_GetItemString(torch_modulelist, (const char *) "Sequential");
    torch_modulelist = PyDict_GetItemString(torch_modulelist, (const char *) "ModuleList");

    for (Py_ssize_t pidx = 0; pidx < powsize; pidx++)
    {
        separate_pow = PyList_GetItemRef(term_pows, pidx);
        if (!separate_pow)
        {
            Py_DecRef(term_pows); Py_DecRef(separate_pow);
            Py_DecRef(term_pydict); Py_DecRef(pyvars);
            Py_DecRef(torch_sequential); Py_DecRef(torch_modulelist); Py_DecRef(numpy_ufunc);
            throw std::invalid_argument("Empty power argument, needs fixing.")
        }

        if (PyLong_Check(separate_pow))
        {
            powers.push_back(static_cast <int> (PyLong_AsLong(separate_pow)));
            funcs_on_funcs.push_back(identityMap<T, G>(vars[pidx],
                                                       term_deriv_axes[pidx]));
        }
        else if (PyObject_IsInstance(separate_pow, numpy_ufunc))
        {
            onfunc::NumpyUfuncOnFunc<T, G> np_onfunc(vars[pidx], term_deriv_axes[pidx], separate_pow, numpy, false);
            powers.push_back(1);
            funcs_on_funcs.push_back(np_onfunc);
        }
        else if (PyObject_IsInstance(separate_pow, torch_sequential) || 
                 PyObject_IsInstance(separate_pow, torch_modulelist))
        {
            // Figure out detection of inputs and outputs
            std::pair<int, int> inp_outp = getANNCounts(separate_pow);
            pyonfuncs::TorchNNFunc<T> nn_container(separate_pow, torch, inp_outp.first, inp_outp.second);
            onfunc::TorchFuncOnFunc<T, G> torch_onfunc(vars[pidx], term_deriv_axes[pidx], nn_container, numpy, false);

            powers.push_back(1);
            funcs_on_funcs.push_back(torch_onfunc);
        }
    }

    return 
}

template <typename T, typename G>
std::vector<equation::Equation<T, G>> equationsFromPythonic(const PyObject* eq_pylist)
{
    if (!PyList_Check(eq_pylist))
    {
        Py_DecRef(eq_pylist);
        throw std::invalid_argument("Equations must be passed as Python list objects.");
    }

    Py_ssize_t psize = PyList_Size(eq_pylist);
    int eq_count(psize);
    
    std::vector<equation::Equation<T, G>> equations;
    equations.reserve(eq_count);

    PyObject* equation_dict;
    for (Py_ssize_t idx = 0; idx < psize; idx++)
    {
        equation_dict = PyList_GetItemRef(eq_pylist, idx);
        if (!equation_dict || PyDict_Check(equation_dict))
        {
            Py_DecRef(equation_dict);
            Py_DecRef(eq_pylist);
            throw std::invalid_argument("Equations must be passed as Python list objects.")
        }

        // Looping over terms of the equation
        PyObject *tkey, *tdict;
        Py_ssize_t pos = 0;

        while (PyDict_Next(eq_pylist, &pos, &tkey, &tdict)) 
        {
            
        }
        


    }

}

static PyObject* solve(PyObject *self, PyObject *args) // PyListObject* equation, PyObject* grid, PyObject* conditions
{
    Py_Initialize();

    PyObject* sys = PyImport_ImportModule("sys");
    PyObject* sys_path = PyObject_GetAttrString(sys, "path");
    PyObject* folder_path = PyUnicode_FromString((const char*) "./src/python");
    PyList_Append(sys_path, folder_path);

    using G = long double;
    using T = std::complex<G>;
    PyObject *pyequation, *pygrid, *pyconditions;
    PyObject *numpy, *torch;
    char gridf; 
    PyObject* grid_format_lib;

    if (!PyArg_ParseTuple(args, "OOO", &pyequation, &pygrid, &pyconditions))
        return NULL;

    numpy = pyloaders::numpyInit();
    torch = pyloaders::torchInit();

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
        Py_DECREF(tensor_class); Py_DECREF(ndarray_class);
        Py_DECREF(torch); Py_DECREF(numpy);
        Py_DECREF(pyequation); Py_DECREF(pygrid); Py_DECREF(pyconditions);

        throw std::runtime_error("Grid object format is not supproted. Required list, np.ndarray or torch.tensor.");
    }
    
    array::Array<G> grid = pyloaders::arrayFromPyobj<G>(pygrid, gridf, grid_format_lib);



    // gridsize = static_cast<unsigned int>(PyLong_AsLong(PyObject_CallMethodNoArgs(pygrid, (const char*) "size")));


}

} // namespace gallite