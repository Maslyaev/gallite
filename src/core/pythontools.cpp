#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <stdexcept>
#include <algorithm>

#include "array/array.hpp"
#include "core/pythontools.hpp"

namespace gallite::pythontools
{

static const PyObject* PyZero = PyLong_FromLong(0);
static const PyObject* PyOne = PyLong_FromLong(0);

/**
 * Create pythonic torch tensor from elements, passed in PyList object.
 *
 * @param arg_list .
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
        for (int i = 0; i < output_count; i++)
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

PyObject* torchInit(const char* py_path)
{
    Py_Initialize();

    auto sys = PyImport_ImportModule("sys");
    auto sys_path = PyObject_GetAttrString(sys, "path");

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

template <typename T>
TorchNNFunc<T>::TorchNNFunc(PyObject* torch_nn, PyObject* torch_module, int input_count, int output_count)
: torch_nn(torch_nn), torch_module(torch_module), input_count(input_count), output_count() {}

template <typename T>
TorchNNFunc<T>::~TorchNNFunc()
{
    // Py_DecRef(torch_module); // Switch off or switch on?
    
    Py_DecRef(torch_nn);
}

template <typename T>
void TorchNNFunc<T>::call_single_sample(PyObject* target, PyObject* ann_inputs,
                                        const std::vector<T> arg, bool arg_enable_grad) const
{
    unsigned int input_count(arg.size());
    PyObject *elem_val;  //, *nn_result *nn_inputs,; 

    // TODO: Consider separating into its own function

    ann_inputs = PyList_New(input_count);
    for (int idx = 0; idx < input_count; idx++)
    {
        elem_val = PyFloat_FromDouble(arg[idx]);
        if (!elem_val)
        {
            Py_DecRef(this->torch_module);
        }
        
        PyList_SetItem(ann_inputs, idx, elem_val);
    }
    Py_DecRef(elem_val);    

    ann_inputs = create_tensor(ann_inputs, this->torch_module);
    
    if (arg_enable_grad)
    {
        PyObject_SetAttr(ann_inputs, (const char *) "requires_grad", Py_False);
    }

    target = PyObject_CallObject(this->torch_nn, ann_inputs); // result = torch_nn(nn_inputs)

    // unsigned int nn_output_count(PyLong_AsLong(PyObject_CallFunction(result, "s", size))); // CORRECT ME!
    // if (!PyObject_CallFunction(torch_tensor_constructor, "s", arg_list))

    // result.detach().numpy()[0]? tolist is better with the assertion, that ANN returns single-valued prediction!
} 

template <typename T>
void TorchNNFunc<T>::call_vector_sample(PyObject* target, PyObject* ann_inputs,
                                        const std::vector<array::Array<T>> arg, bool arg_enable_grad) const // maybe change to void?
{
    unsigned int input_count(arg.size());
    PyObject *elem_val, *component, *torch_stack; // *nn_inputs, , *cur_func_name; 
    std::vector<T> nn_outputs;

    ann_inputs = PyList_New(input_count);    

    for (int idx = 0; arg.size(); idx++)
    {
        component = PyList_New(arg.at(idx).size());

        for (int arr_idx = 0; arr_idx < input_count; arr_idx++)
        {
            elem_val = PyFloat_FromDouble(arg[arr_idx]);
            if (!elem_val)
            {
                Py_DecRef(component);
                Py_DecRef(this->torch_module);
            }
            
            PyList_SetItem(component, arr_idx, elem_val);
        }
        component = create_tensor(component, this->torch_module);
        
        PyList_SetItem(ann_inputs, idx, component);
    }

    Py_DecRef(component);
    Py_DecRef(elem_val);

    torch_stack = PyDict_GetItemString(this->torch_module, (const char *) "stack");
    ann_inputs = PyObject_CallFunction(torch_stack, "(Oi)", torch_stack, -1); // Or "Ni"?
    Py_DecRef(torch_stack);

    ann_inputs = create_tensor(ann_inputs, this->torch_module);

    if (arg_enable_grad)
    {
        PyObject_SetAttr(ann_inputs, (const char *) "requires_grad", Py_False);
    }

    target = PyObject_CallObject(this->torch_nn, ann_inputs);
}

template <typename T>
T TorchNNFunc<T>::operator()(const std::vector<T> arg, unsigned int output_idx) const
{
    PyObject *nn_pred, *nn_inputs;
    // std::vector<T> nn_outputs;
    T output;

    this->call_single_sample(nn_pred, nn_inputs, arg);
    
    // nn_outputs = tensor_to_vector(nn_pred, this->output_count);
    // nn_outputs.at(output_idx);

    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", 'i', output_idx);
    nn_pred = PyObject_CallMethodNoArgs(nn_pred, (const char*) "item");
    output = T(PyFloat_AsDouble(nn_pred)); 
    Py_DecRef(nn_pred);

    return output;
}

template <typename T>
array::Array<T> TorchNNFunc<T>::operator()(const std::vector<array::Array<T>> arg, unsigned int output_idx) const
{
    PyObject *nn_pred, *nn_inputs;
    std::vector<T> nn_outputs;

    this->call_vector_sample(nn_pred, nn_inputs, arg);

    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", 'i', output_idx); // GETITEM
    nn_outputs = tensor_to_vector(nn_pred, this->output_count);

    array::Array<T> res(nn_outputs.size());
    res.from_vector(nn_outputs); 
    return res;
}

template <typename T>
T TorchNNFunc<T>::grad(const std::vector<T> arg, int input_der_idx,
                       unsigned int output_idx = 0) const
{
// Pythonic code:
//   t_elem = torch.tensor([t_tensor[0],])
//   t_elem.requires_grad = True

//   pred_elem = ann(t_elem.reshape(-1, 1))

//   torch.autograd.grad(outputs = pred_elem.sum(dim = 0), inputs = t_elem, create_graph=True)

    // unsigned int input_count(arg.size());
    // PyObject *nn_inputs, *elem_val, *nn_result, *component, *torch_stack, *torch;
    // std::vector<T> nn_outputs;

    PyObject *nn_pred, *nn_inputs, *grad_eval, *grad_vals;
    std::vector<T> grad_outputs;

    this->call_single_sample(nn_pred, nn_inputs, arg, true);
    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", 'Oi', Py_Ellipsis, output_idx); // GETITEM    
    nn_pred = PyObject_CallMethodOneArg(nn_pred, (const char *) "sum", PyZero);

    grad_eval = PyDict_GetItemString(this->torch_module, (const char *) "autograd");
    grad_eval = PyDict_GetItemString(grad_eval, (const char *) "grad");

    grad_vals = PyObject_CallFunctionObjArgs(grad_eval, nn_pred, nn_inputs, Py_False, Py_True);
    grad_vals = PyObject_CallMethodOneArg(grad_vals, (const char*) "getitem", PyZero);
    grad_vals = PyObject_CallMethod(grad_vals, (const char*) "getitem", 'Oi', Py_Ellipsis, input_der_idx); // GETITEM

    grad_outputs = tensor_to_vector(grad_vals, this->output_count);

    array::Array<T> res(grad_outputs.size());
    res.from_vector(grad_outputs);
    return res;
}

template <typename T>
array::Array<T> TorchNNFunc<T>::grad(const std::vector<array::Array<T>> arg, int input_der_idx,
                                     unsigned int output_idx = 0) const
{
    PyObject *nn_pred, *nn_inputs, *grad_eval, *grad_vals;
    std::vector<T> grad_outputs;

    this->call_vector_sample(nn_pred, nn_inputs, arg, true);
    // nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", 'i', output_idx); // GETITEM
    
    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", 'Oi', Py_Ellipsis, output_idx); // GETITEM    
    nn_pred = PyObject_CallMethodOneArg(nn_pred, (const char *) "sum", PyZero);

    grad_eval = PyDict_GetItemString(this->torch_module, (const char *) "autograd");
    grad_eval = PyDict_GetItemString(grad_eval, (const char *) "grad");

    grad_vals = PyObject_CallFunctionObjArgs(grad_eval, nn_pred, nn_inputs, Py_False, Py_True);
    grad_vals = PyObject_CallMethodOneArg(grad_vals, (const char*) "getitem", PyZero);
    grad_vals = PyObject_CallMethod(grad_vals, (const char*) "getitem", 'Oi', Py_Ellipsis, input_der_idx); // GETITEM

    grad_outputs = tensor_to_vector(grad_vals, this->output_count);

    array::Array<T> res(grad_outputs.size());
    res.from_vector(grad_outputs); 
    return res;
}

// template <typename T, typename G>
// SolutionObj<T, G>::SolutionObj()



} // namespace gallite::pythontools