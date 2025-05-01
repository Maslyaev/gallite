#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <string>
#include <tuple>
#include <stdexcept>

#include <Python.h>

#include "array/array.hpp"
#include "pythontools/pyloaders.hpp"


namespace gallite::pyloaders
{

static const PyObject* PyZero = PyLong_FromLong(0);
static const PyObject* PyOne = PyLong_FromLong(1);

template <typename T>
void arrayFromPyList(array::Array<T> res_arr, const PyObject* pylist, const PyObject* lib_dict)
{
    if (lib_dict)
        throw std::invalid_argument("Library should be empty for array from pyList.");

    // lib object is not used in this function
    Py_ssize_t psize;
    int size;
    T tempval;

    if (!PyList_Check(pylist))
        throw std::invalid_argument("Expected pythonic object to have list types.");        

    psize = PyList_Size(pylist);
    size = static_cast <int> (psize);
    res_arr = array::Array<T>(size);
    std::vector<T> output_vec;
    output_vec.reserve(size);

    PyObject *element;
    for (Py_ssize_t i = 0; i < psize; i++)
    {
        element = PyList_GetItemRef(pylist, i);
        if (!element) // TODO: add isinstance check to validate, if element is of correct type
        {
            Py_DecRef(pylist);
            Py_DecRef(element);
            Py_DecRef(lib_dict);
            throw std::runtime_error("Failed to load Python list object.");       
        }
        tempval = static_cast<T> (PyLong_AsDouble(element));
        output_vec.push_back(tempval);
    }

    Py_DecRef(element);
    res_arr.from_vector(output_vec);
}


template <typename T>
void arrayFromNumpy(array::Array<T> res_arr, const PyObject* nparray, const PyObject* lib_dict)
{
    if (!PyDict_Check(lib_dict))
        throw std::invalid_argument("Expected lib dictionary having pythonic dict type.");       

    Py_ssize_t psize;
    int size;
    T tempval;

    PyObject* ndarray_class = PyObject_GetAttrString(lib_dict, (const char *) "ndarray");
    if (!PyObject_IsInstance(nparray, ndarray_class))
        throw std::invalid_argument("Expected pythonic object to have np.ndarray types.");       
    Py_DecRef(ndarray_class);    

    psize = PyList_Size(pylist);
    size = static_cast <int> (psize);
    res_arr = array::Array<T>(size);
    std::vector<T> output_vec;
    output_vec.reserve(size);

    PyObject *element;
    for (Py_ssize_t i = 0; i < psize; i++)
    {
        element = PyObject_GetItem(nparray, i);
        if (!element) // TODO: add isinstance check to validate, if element is of correct type
        {
            Py_DecRef(element);
            Py_DecRef(nparray);
            Py_DecRef(lib_dict);
            throw std::runtime_error("Failed to load Python list object.");       
        }
        tempval = static_cast<T> (PyLong_AsDouble(element));
        output_vec.push_back(tempval);
    }

    Py_DecRef(element);
    res_arr.from_vector(output_vec);
}


template <typename T>
void arrayFromTorch(array::Array<T> res_arr, const PyObject* torch_array, const PyObject* lib_dict)
{
    if (!PyDict_Check(lib_dict))
        throw std::invalid_argument("Expected lib dictionary having pythonic dict type.");

    Py_ssize_t psize;
    int size;
    T tempval;

    PyObject* tensor_class = PyObject_GetAttrString(lib_dict, (const char *) "tensor");
    if (!PyObject_IsInstance(torch_array, tensor_class))
        throw std::invalid_argument("Expected pythonic object to have np.ndarray types.");
    Py_DecRef(tensor_class);

    size = static_cast<int> (PyLong_AsLong(PyObject_GetAttrString(torch_array, (const char *) "size")));

    if (PyLong_AsLong(PyObject_GetAttrString(torch_array, (const char *) "ndim")) == 1)
        throw std::invalid_argument("Torch has to be 1D.");

    psize = PyList_Size(pylist);
    size = static_cast <int> (psize);
    res_arr = array::Array<T>(size);
    std::vector<T> output_vec;
    output_vec.reserve(size);


    PyObject *element;
    for (Py_ssize_t i = 0; i < psize; i++)
    {
        element = PyObject_GetItem(torch_array, i);
        if (!element) // TODO: add isinstance check to validate, if element is of correct type
        {
            Py_DecRef(element);
            Py_DecRef(torch_array);
            Py_DecRef(lib_dict);
            throw std::runtime_error("Failed to load Python list object.");       
        }
        tempval = static_cast<T> (PyLong_AsDouble(PyObject_CallMethodNoArgs(element, (const char *) "item")));
        output_vec.push_back(tempval);
    }

    Py_DecRef(element);
    res_arr.from_vector(output_vec);
}


/**
 * Create array
 * @param pyobj
 * @param mode type of objects, passed as pyobj: 'l' for list, 'n' for np.ndarray, 't' for torch.tensor
 * @param lib dictionary of pythonic library
 * @return constructed `array::Array` of template type T.
*/
template <typename T>
array::Array<T> arrayFromPyobj(PyObject* pyobj, char mode, PyObject* lib)
{
    array::Array<T> output;
    
    if (mode == 'l')
    {
        arrayFromPyList(output, pyobj, lib);
    }
    else if (mode == 'n')
    {
        arrayFromNumpy(output, pyobj, lib);
    }
    else if (mode == 't')
    {
        arrayFromTorch(output, pyobj, lib);
    }
    else
        throw std::invalid_argument("Incorrect pyobj type key, expected 'f', 'n' or 't'.")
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
std::vector<T> tensor_to_vector(PyObject* arg_tensor, int output_count = 0)
{
    // Assume, that arg_tensor is not detached & its
    PyObject *temp_pylist;
    Py_ssize_t psize(output_count);
    std::vector<T> result;
    T tempval;
    result.reserve(output_count);

    temp_pylist = PyObject_CallMethodNoArgs(arg_tensor, (const char*) "tolist");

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
            element = PyList_GetItemRef(temp_pylist, i);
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
        PyObject *torch_dict = PyModule_GetDict(torch);

        if (!torch_dict) {
            return nullptr;
        }
        
        return torch_dict;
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
        PyObject *numpy_dict = PyModule_GetDict(numpy);

        if (!numpy_dict) {
            return nullptr;
        }
        
        return numpy_dict;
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

    temp = PyList_GetItemRef(pyobj, 0);
    temp = PyObject_Repr(temp);
    var = strdup(PyBytes_AS_STRING(PyUnicode_AsEncodedString(temp, "utf-8", "ERROR"))); // TODO: Check correctness

    temp = PyList_GetItemRef(pyobj, 1);
    loc = static_cast <G> (PyFloat_AsDouble(temp));

    temp = PyList_GetItemRef(pyobj, 2);
    value = static_cast <T> (PyFloat_AsDouble(temp));

    temp = PyList_GetItemRef(pyobj, 4);
    temp = PyObject_Repr(temp);
    bc_type = strdup(PyBytes_AS_STRING(PyUnicode_AsEncodedString(temp, "utf-8", "ERROR"))); // TODO: Check correctness

    return std::make_tuple(var, loc, value, bc_type);
}




} // namespace gallite::pythontools