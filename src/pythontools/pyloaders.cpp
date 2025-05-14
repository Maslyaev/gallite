#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>

#include <string>
#include <tuple>
#include <stdexcept>
#include <iostream>


#include "array/array.hpp"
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

namespace gallite::pyloaders
{

// PyObject* PyZero = PyLong_FromLong(0); // Where to implement Py_DecRef for these?
// PyObject* PyOne = PyLong_FromLong(1);

template <typename T>
void vectorFromPyList(std::pair<int, std::vector<T>>& res_vec, PyObject* pylist)
{
    // lib object is not used in this function
    Py_ssize_t psize;
    int size;
    T tempval;

    if (!PyList_Check(pylist))
    {
        res_vec = std::make_pair(0, std::vector<T>());
        return void();
    }

    psize = PyList_Size(pylist);
    size = static_cast <int> (psize);
    res_vec.second.clear();
    res_vec.second.reserve(size);

    PyObject *element;
    for (Py_ssize_t i = 0; i < psize; i++)
    {
        element = PyList_GetItem(pylist, i);
        if (!element) // TODO: add isinstance check to validate, if element is of correct type
        {
            Py_DecRef(pylist);
            Py_DecRef(element);
            res_vec = std::make_pair(0, std::vector<T>());
            return void();    
        }
        if (Py_IsNone(element))
            continue;
        tempval = static_cast<T> (PyLong_AsDouble(element));
        res_vec.second.push_back(tempval);
    }
    res_vec.second.shrink_to_fit();

    Py_DecRef(element);
}


template <typename T>
void arrayFromPyList(std::pair<int, array::Array<T>>& res_arr, PyObject* pylist, PyObject* lib_dict)
{
    std::pair<int, std::vector<T>> temp_vec;
    vectorFromPyList(temp_vec, pylist);
    res_arr.first = temp_vec.first; 
    res_arr.second = array::Array<T>(temp_vec.second.size()); res_arr.second.from_vector(temp_vec.second);
}


template <typename T>
void arrayFromNumpy(std::pair<int, array::Array<T>>& res_arr, PyObject* nparray, PyObject* lib_dict)
{
    if (!PyModule_Check(lib_dict))
    {
        res_arr = std::make_pair(0, array::Array<T>());
        return void();
    }
        // throw std::invalid_argument("Expected lib dictionary having pythonic dict type.");       

    Py_ssize_t psize;
    int size;
    T tempval;

    PyObject* ndarray_class = PyObject_GetAttrString(lib_dict, (const char *) "ndarray");
    if (!PyObject_IsInstance(nparray, ndarray_class))
    {
        res_arr = std::make_pair(0, array::Array<T>());        
        return void();
    }
    Py_DecRef(ndarray_class);    

    size = PyLong_AsLong(PyObject_GetAttrString(nparray, (const char*) "size"));

    res_arr.first = 1; res_arr.second = array::Array<T>(size);
    std::vector<T> output_vec;
    output_vec.reserve(size);

    PyObject *element;

    // std::cout << "Translated array:";
    for (int i = 0; i < size; i++)
    {
        element = PyObject_GetItem(nparray, PyLong_FromLong(i));
        if (!element) // TODO: add isinstance check to validate, if element is of correct type
        {
            Py_DecRef(element);
            res_arr = std::make_pair(0, array::Array<T>());
            return void();
        }

        if (PyLong_Check(element))
            tempval = static_cast<T> (PyLong_AsDouble(element));

        else 
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, long double>)
                tempval = T(PyFloat_AsDouble(element));
            else
                tempval = pythontools::pyComplex_AsTrueCComplex<T>(element);
        }
        // std::cout << tempval << ' ';
        output_vec.push_back(tempval);
    }
    // std::cout << '\n';
    Py_DecRef(element);
    res_arr.second.from_vector(output_vec);

}


template <typename T>
void arrayFromTorch(std::pair<int, array::Array<T>>& res_arr, PyObject* torch_array, PyObject* lib_dict)
{
    if (!PyModule_Check(lib_dict))
        throw std::invalid_argument("Expected lib dictionary having pythonic dict type.");

    PyObject* psize, *sizefunc;
    int size;
    T tempval;

    PyObject* tensor_class = PyObject_GetAttrString(lib_dict, (const char *) "tensor");
    if (!PyObject_IsInstance(torch_array, tensor_class))
    {
        res_arr = std::make_pair(0, array::Array<T>());        
        return void();
    }
    Py_DecRef(tensor_class);

    sizefunc = PyUnicode_FromString((const char *) "size");
    psize = PyObject_CallMethodNoArgs(torch_array, sizefunc);
    psize = PyObject_GetItem(psize, PyLong_FromLong(0));
    size = static_cast<int> (PyLong_AsLong(psize));
    Py_DecRef(psize); Py_DecRef(sizefunc);

    if (PyLong_AsLong(PyObject_GetAttrString(torch_array, (const char *) "ndim")) == 1)
        throw std::invalid_argument("Torch has to be 1D.");

    // psize = PyObject_CallMethod(torch_array);
    // size = static_cast <int> (psize);
    res_arr.first = 1;
    res_arr.second = array::Array<T>(size);
    std::vector<T> output_vec;
    output_vec.reserve(size);

    PyObject *element, *item_str;
    item_str = PyBytes_FromString((const char *) "item");
    for (int i = 0; i < size; i++)
    {
        element = PyObject_GetItem(torch_array, PyLong_FromLong(i));
        if (!element) // TODO: add isinstance check to validate, if element is of correct type
        {
            Py_DecRef(element);
            res_arr = std::make_pair(0, array::Array<T>());        
            return void();
        }

        element = PyObject_CallMethodNoArgs(element, item_str);

        if (PyLong_Check(element))
            tempval = static_cast<T> (PyLong_AsDouble(element));

        else 
        {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, long double>)
                tempval = T(PyFloat_AsDouble(element));
            else
                tempval = pythontools::pyComplex_AsTrueCComplex<T>(element);
        }

        output_vec.push_back(tempval);
    }

    Py_DecRef(element); Py_DecRef(item_str);
    res_arr.second.from_vector(output_vec);
}


/**
 * Create array
 * @param pyobj
 * @param mode type of objects, passed as pyobj: 'l' for list, 'n' for np.ndarray, 't' for torch.tensor
 * @param lib dictionary of pythonic library
 * @return constructed `array::Array` of template type T.
*/
template <typename T>
std::pair<int, array::Array<T>> arrayFromPyobj(PyObject* pyobj, const char mode, PyObject* lib)
{
    std::pair<int, array::Array<T>> output;
    
    if (mode == 'l')
    {
        arrayFromPyList(output, pyobj, lib);
        // std::cout << "List-formated pyobj parsed into array. Success flag: " << output.first << '\n';         
        return output;
    }
    else if (mode == 'n')
    {
        arrayFromNumpy(output, pyobj, lib);
        // std::cout << "Numpy-formated pyobj parsed into array. Success flag: " << output.first << '\n'; 
        return output;
    }
    else if (mode == 't')
    {
        arrayFromTorch(output, pyobj, lib);
        // std::cout << "Torch.tensor-formated pyobj parsed into array. Success flag: " << output.first << '\n';         
        return output;
    }
    else
    {
        std::cout << "Incorrect pyobj type key, expected 'f', 'n' or 't'.\n";
    }
    return std::make_pair(0, array::Array<T>());
}

/**
 * Create pythonic torch tensor from elements, passed in PyList object.
 *
 * @param arg_list
 * @param torch 
 * @return constructed `torch` tensor.
 */
PyObject* create_tensor(PyObject* arg_list, PyObject* torch) // torch_dict)
{
    PyObject *torch_dict, *torch_tensor_constructor, *output;

    if (!PyList_Check(arg_list))
        throw std::runtime_error("Tensors can be created only from a list object.");

    if (!PyModule_Check(torch))
        throw std::runtime_error("Incorrect torch module passed as the torch - argument.");

    torch_dict = PyModule_GetDict(torch);

    torch_tensor_constructor = PyDict_GetItemString(torch_dict, (const char *) "tensor");
    output = PyObject_CallFunctionObjArgs(torch_tensor_constructor, arg_list);   // Or "N"?
    
    Py_DecRef(torch_dict);
    Py_DecRef(torch_tensor_constructor);

    return output;
}

template <typename T>
std::vector<T> tensor_to_vector(PyObject* arg_tensor, const unsigned int output_count)
{
    // Assume, that arg_tensor is not detached & its
    PyObject *temp_pylist, *fname;
    Py_ssize_t psize(output_count);
    std::vector<T> result;
    T tempval;
    result.reserve(output_count);


    fname = PyUnicode_FromString((const char*) "tolist");
    temp_pylist = PyObject_CallMethodNoArgs(arg_tensor, fname);
    Py_DecRef(fname);

    if (!temp_pylist)
    {
        Py_DecRef(temp_pylist);
        throw std::runtime_error("Failed to load Python list object.");       
    }

    if (output_count == 1)
    {
        if (!PyLong_Check(temp_pylist))
            throw std::runtime_error("Expected output in a single element form.");

        result.at(0) = static_cast<T> (PyLong_AsDouble(temp_pylist));
    }
    else
    {
        if (!PyList_Check(temp_pylist))
            throw std::runtime_error("Expected output in a single element form.");

        PyObject *element;
        for (Py_ssize_t i = 0; i < psize; i++)
        {
            element = PyList_GetItem(temp_pylist, i);
            if (!element) // TODO: add isinstance check to validate, if element is of correct type
            {
                Py_DecRef(temp_pylist);
                throw std::runtime_error("Failed to load Python list object.");       
            }
            tempval = static_cast<T> (PyLong_AsDouble(element));
            result.push_back(tempval);
        }

        Py_DecRef(element);
    }

    Py_DecRef(temp_pylist);

    return result;
}

PyObject* torchInit() // const char* py_path
{

    PyObject *torch = PyImport_ImportModule("torch");

    if (torch != NULL)
    {
        // PyObject *torch_dict = PyModule_GetDict(torch);

        // if (!torch_dict) {
        //     std::cout << "Failed to load module dict from torch.\n";
        //     return nullptr;
        // }

        // PyTypeObject* type = torch_dict->ob_type;
        // const char* p = type->tp_name;
        // std::cout << "torch_dict type is " << p << std::endl;        
        
        return torch;
    }
    else
    {
        throw std::runtime_error("Failed to import pytorch library.");
        return nullptr;
    }
}

/*
* Numpy is loaded as a standard python lib, not via the direct interface
*/
PyObject* numpyInit() // const char* py_path
{

    PyObject *numpy = PyImport_ImportModule("numpy");

    if (numpy != NULL)
    {
        // PyObject *numpy_dict = PyModule_GetDict(numpy);

        // if (!numpy_dict) {
        //     std::cout << "Failed to load module dict from numpy.\n";            
        //     return nullptr;
        // }
        
        // PyTypeObject* type = numpy_dict->ob_type;
        // const char* p = type->tp_name;
        // std::cout << "numpy_dict type is " << p << std::endl;        

        return numpy;
    }
    else
    {
        throw std::runtime_error("Failed to import numpy library.");
        return nullptr;
    }
}

// TODO: do similar "Py_ssize_t" treatment for pyonfunc

/*
Return is in form of tuple as <variable (as char), location (as type G), value (as type T), 
condition type (as char, 'd' for Diriclet, 'n' for von Neumann)>.
*/
template <typename T, typename G>
std::tuple<int, G, T, char> parseBC(PyObject* pyobj)
{
    if (!PyTuple_Check(pyobj))
    {
        Py_DecRef(pyobj);
        throw std::invalid_argument("Each boundary condition has to be passed as pythonic tuple.");
    }

    PyObject* temp;
    int var; 
    G loc;
    T value;
    char bc_type;

    // TODO: implement necessary checks

    temp = PyList_GetItem(pyobj, 0);
    // temp = PyObject_Repr(temp);
    var = PyLong_AsLong(temp);
    // var = strdup(PyBytes_AS_STRING(PyUnicode_AsEncodedString(temp, "utf-8", "ERROR"))); // TODO: Check correctness

    temp = PyList_GetItem(pyobj, 1);
    loc = static_cast <G> (PyFloat_AsDouble(temp));

    temp = PyList_GetItem(pyobj, 2);
    value = static_cast <T> (PyFloat_AsDouble(temp));

    temp = PyList_GetItem(pyobj, 4);
    temp = PyObject_Repr(temp);
    bc_type = *strdup(PyBytes_AS_STRING(PyUnicode_AsEncodedString(temp, "utf-8", "ERROR"))); // TODO: Check correctness

    return std::make_tuple(var, loc, value, bc_type);
}

// Explicit instantations

// vectorFromPyList

template void vectorFromPyList<int>(std::pair<int, std::vector<int>>& res_vec, PyObject* pylist);

template void vectorFromPyList<float>(std::pair<int, std::vector<float>>& res_vec, PyObject* pylist);

template void vectorFromPyList<complexf>(std::pair<int, std::vector<complexf>>& res_vec, PyObject* pylist);

template void vectorFromPyList<double>(std::pair<int, std::vector<double>>& res_vec, PyObject* pylist);

template void vectorFromPyList<complexd>(std::pair<int, std::vector<complexd>>& res_vec, PyObject* pylist);

template void vectorFromPyList<long double>(std::pair<int, std::vector<long double>>& res_vec, PyObject* pylist);

template void vectorFromPyList<complexdd>(std::pair<int, std::vector<complexdd>>& res_vec, PyObject* pylist);


// arrayFromPyList

template void arrayFromPyList<float>(std::pair<int, array::Array<float>>& res_arr, 
                                     PyObject* pylist, PyObject* lib_dict);

template void arrayFromPyList<complexf>(std::pair<int, array::Array<complexf>>& res_arr, 
                                        PyObject* pylist, PyObject* lib_dict);

template void arrayFromPyList<double>(std::pair<int, array::Array<double>>& res_arr,
                                      PyObject* pylist, PyObject* lib_dict);

template void arrayFromPyList<complexd>(std::pair<int, array::Array<complexd>>& res_arr,
                                        PyObject* pylist, PyObject* lib_dict);

template void arrayFromPyList<long double>(std::pair<int, array::Array<long double>>& res_arr,
                                           PyObject* pylist, PyObject* lib_dict);

template void arrayFromPyList<complexdd>(std::pair<int, array::Array<complexdd>>& res_arr,
                                         PyObject* pylist, PyObject* lib_dict);

// arrayFromNumpy

template void arrayFromNumpy<float>(std::pair<int, array::Array<float>>& res_arr,
                                    PyObject* nparray, PyObject* lib_dict);

template void arrayFromNumpy<complexf>(std::pair<int, array::Array<complexf>>& res_arr,
                                       PyObject* nparray, PyObject* lib_dict);

template void arrayFromNumpy<double>(std::pair<int, array::Array<double>>& res_arr,
                                     PyObject* nparray, PyObject* lib_dict);

template void arrayFromNumpy<complexd>(std::pair<int, array::Array<complexd>>& res_arr,
                                       PyObject* nparray, PyObject* lib_dict);

template void arrayFromNumpy<long double>(std::pair<int, array::Array<long double>>& res_arr,
                                          PyObject* nparray, PyObject* lib_dict);

template void arrayFromNumpy<complexdd>(std::pair<int, array::Array<complexdd>>& res_arr,
                                        PyObject* nparray, PyObject* lib_dict);

// arrayFromTorch

template void arrayFromTorch<float>(std::pair<int, array::Array<float>>& res_arr,
                                    PyObject* torch_array, PyObject* lib_dict);

template void arrayFromTorch<complexf>(std::pair<int, array::Array<complexf>>& res_arr,
                                       PyObject* torch_array, PyObject* lib_dict);

template void arrayFromTorch<double>(std::pair<int, array::Array<double>>& res_arr,
                                     PyObject* torch_array, PyObject* lib_dict);

template void arrayFromTorch<complexd>(std::pair<int, array::Array<complexd>>& res_arr,
                                       PyObject* torch_array, PyObject* lib_dict);

template void arrayFromTorch<long double>(std::pair<int, array::Array<long double>>& res_arr,
                                          PyObject* torch_array, PyObject* lib_dict);

template void arrayFromTorch<complexdd>(std::pair<int, array::Array<complexdd>>& res_arr,
                                        PyObject* torch_array, PyObject* lib_dict);

// arrayFromPyobj

template std::pair<int, array::Array<float>> arrayFromPyobj<float>(PyObject* pyobj, const char mode, PyObject* lib);

template std::pair<int, array::Array<complexf>> arrayFromPyobj<complexf>(PyObject* pyobj, const char mode, PyObject* lib);

template std::pair<int, array::Array<double>> arrayFromPyobj<double>(PyObject* pyobj, const char mode, PyObject* lib);

template std::pair<int, array::Array<complexd>> arrayFromPyobj<complexd>(PyObject* pyobj, const char mode, PyObject* lib);

template std::pair<int, array::Array<long double>> arrayFromPyobj<long double>(PyObject* pyobj, const char mode, PyObject* lib);

template std::pair<int, array::Array<complexdd>> arrayFromPyobj<complexdd>(PyObject* pyobj, const char mode, PyObject* lib);

// tensor_to_vector

template std::vector<float> tensor_to_vector<float>(PyObject* arg_tensor, const unsigned int output_count);

template std::vector<complexf> tensor_to_vector<complexf>(PyObject* arg_tensor, const unsigned int output_count);

template std::vector<double> tensor_to_vector<double>(PyObject* arg_tensor, const unsigned int output_count);

template std::vector<complexd> tensor_to_vector<complexd>(PyObject* arg_tensor, const unsigned int output_count);

template std::vector<long double> tensor_to_vector<long double>(PyObject* arg_tensor, const unsigned int output_count);

template std::vector<complexdd> tensor_to_vector<complexdd>(PyObject* arg_tensor, const unsigned int output_count);

// parseBC

template std::tuple<int, float, complexf, char> parseBC<complexf, float>(PyObject* pyobj);

template std::tuple<int, complexf, complexf, char> parseBC<complexf, complexf>(PyObject* pyobj);

template std::tuple<int, double, complexd, char> parseBC<complexd, double>(PyObject* pyobj);

template std::tuple<int, complexd, complexd, char> parseBC<complexd, complexd>(PyObject* pyobj);

template std::tuple<int, long double, complexdd, char> parseBC<complexdd, long double>(PyObject* pyobj);

template std::tuple<int, complexdd, complexdd, char> parseBC<complexdd, complexdd>(PyObject* pyobj);


} // namespace gallite::pyloaders