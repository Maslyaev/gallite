#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif

#include <Python.h>

#include "array/array.hpp"
#include "pythontools/pythonmisc.hpp"
#include "pythontools/pyonfunc.hpp"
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

namespace gallite::pyonfuncs
{

template <typename T>
TorchNNFunc<T>::TorchNNFunc() : input_count(0), output_count(0) {}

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
        elem_val = pythontools::floatOrComplexToPythoic<T>(arg[idx]);
        if (!elem_val)
        {
            Py_DecRef(this->torch_module);
        }
        
        PyList_SetItem(ann_inputs, idx, elem_val);
    }
    Py_DecRef(elem_val);    

    ann_inputs = pyloaders::create_tensor(ann_inputs, this->torch_module);
    
    if (arg_enable_grad)
    {
        PyObject_SetAttrString(ann_inputs, (const char *) "requires_grad", Py_False);
    }

    target = PyObject_CallObject(this->torch_nn, ann_inputs);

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
            elem_val = pythontools::floatOrComplexToPythoic<T>(arg[idx].at(arr_idx));
            if (!elem_val)
            {
                Py_DecRef(component);
                Py_DecRef(this->torch_module);
            }
            
            PyList_SetItem(component, arr_idx, elem_val);
        }
        component = pyloaders::create_tensor(component, this->torch_module);
        
        PyList_SetItem(ann_inputs, idx, component);
    }

    Py_DecRef(component);
    Py_DecRef(elem_val);

    torch_stack = PyDict_GetItemString(this->torch_module, (const char *) "stack");
    ann_inputs = PyObject_CallFunction(torch_stack, "(Oi)", torch_stack, -1); // Or "Ni"?
    Py_DecRef(torch_stack);

    ann_inputs = pyloaders::create_tensor(ann_inputs, this->torch_module);

    if (arg_enable_grad)
    {
        PyObject_SetAttrString(ann_inputs, (const char *) "requires_grad", Py_False);
    }

    target = PyObject_CallObject(this->torch_nn, ann_inputs);
}

template <typename T>
T TorchNNFunc<T>::operator()(const std::vector<T> arg, unsigned int output_idx) const // Make more lightweight!
{
    PyObject *nn_pred, *nn_inputs, *itemname;
    T output;

    this->call_single_sample(nn_pred, nn_inputs, arg);
    
    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", "i", output_idx);
    itemname = PyBytes_FromString((const char*) "item");
    nn_pred = PyObject_CallMethodNoArgs(nn_pred, itemname);
    Py_DecRef(itemname);

    output = T(PyFloat_AsDouble(nn_pred));

    Py_DecRef(nn_pred);
    Py_DecRef(nn_inputs);

    return output;
}

template <typename T>
array::Array<T> TorchNNFunc<T>::operator()(const std::vector<array::Array<T>> arg, unsigned int output_idx) const
{
    PyObject *nn_pred, *nn_inputs;
    std::vector<T> nn_outputs;

    this->call_vector_sample(nn_pred, nn_inputs, arg);

    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", "i", output_idx); // GETITEM
    nn_outputs = pyloaders::tensor_to_vector<T>(nn_pred, this->output_count);

    Py_DecRef(nn_pred);
    Py_DecRef(nn_inputs);

    array::Array<T> res(nn_outputs.size());
    res.from_vector(nn_outputs); 
    return res;
}

template <typename T>
T TorchNNFunc<T>::grad(const std::vector<T> arg, int input_der_idx,
                       unsigned int output_idx) const
{
// Pythonic code:
//   t_elem = torch.tensor([t_tensor[0],])
//   t_elem.requires_grad = True

//   pred_elem = ann(t_elem.reshape(-1, 1))

//   torch.autograd.grad(outputs = pred_elem.sum(dim = 0), inputs = t_elem, create_graph=True)

    PyObject *nn_pred, *nn_inputs, *grad_eval, *grad_vals, *itemname;
    PyObject* sumfunc, *getitemname; 
    T output;

    this->call_single_sample(nn_pred, nn_inputs, arg, true);
    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", (const char*) "Oi", Py_Ellipsis, output_idx); // GETITEM
    sumfunc = PyUnicode_FromString((const char *) "sum");
    nn_pred = PyObject_CallMethodOneArg(nn_pred, sumfunc, PyLong_FromLong(0));
    Py_DecRef(sumfunc);

    grad_eval = PyDict_GetItemString(this->torch_module, (const char *) "autograd");
    grad_eval = PyDict_GetItemString(grad_eval, (const char *) "grad");

    grad_vals = PyObject_CallFunctionObjArgs(grad_eval, nn_pred, nn_inputs, Py_False, Py_True);
    getitemname = PyDict_GetItemString(grad_eval, (const char *) "getitem");
    grad_vals = PyObject_CallMethodOneArg(grad_vals, getitemname, PyLong_FromLong(0));
    Py_DecRef(getitemname);

    grad_vals = PyObject_CallMethod(grad_vals, (const char*) "getitem", (const char*) "Oi", Py_Ellipsis, input_der_idx); // GETITEM

    itemname = PyUnicode_FromString((const char*) "item");
    // output = PyObject_CallMethodNoArgs(grad_vals, itemname);

    output = pythontools::pyComplex_AsTrueCComplex<T>(PyObject_CallMethodNoArgs(grad_vals, itemname));
    // TODO: Add transition from PyObject to T in output
    Py_DecRef(itemname);

    Py_DecRef(nn_pred);
    Py_DecRef(nn_inputs);
    Py_DecRef(grad_eval);
    Py_DecRef(grad_vals);
    
    // grad_outputs = tensor_to_vector(grad_vals, this->output_count);

    // array::Array<T> res(grad_outputs.size());
    // res.from_vector(grad_outputs);

    return output;
}

template <typename T>
array::Array<T> TorchNNFunc<T>::grad(const std::vector<array::Array<T>> arg, int input_der_idx,
                                     unsigned int output_idx) const
{
    PyObject* sumfunc, *getitemname;
    PyObject *nn_pred, *nn_inputs, *grad_eval, *grad_vals;
    std::vector<T> grad_outputs;

    this->call_vector_sample(nn_pred, nn_inputs, arg, true);
    
    nn_pred = PyObject_CallMethod(nn_pred, (const char*) "getitem", (const char*) "Oi", Py_Ellipsis, output_idx); // GETITEM    
    sumfunc = PyUnicode_FromString((const char *) "sum");
    nn_pred = PyObject_CallMethodOneArg(nn_pred, sumfunc, PyLong_FromLong(0));
    Py_DecRef(sumfunc);

    grad_eval = PyDict_GetItemString(this->torch_module, (const char *) "autograd");
    grad_eval = PyDict_GetItemString(grad_eval, (const char *) "grad");

    grad_vals = PyObject_CallFunctionObjArgs(grad_eval, nn_pred, nn_inputs, Py_False, Py_True);
    getitemname = PyDict_GetItemString(grad_eval, (const char *) "getitem");
    grad_vals = PyObject_CallMethodOneArg(grad_vals, getitemname, PyLong_FromLong(0));
    Py_DecRef(getitemname);

    grad_vals = PyObject_CallMethod(grad_vals, (const char*) "getitem", (const char*) "Oi", Py_Ellipsis, input_der_idx); // GETITEM

    grad_outputs = pyloaders::tensor_to_vector<T>(grad_vals, this->output_count);

    Py_DecRef(nn_pred);
    Py_DecRef(nn_inputs);
    Py_DecRef(grad_eval);
    Py_DecRef(grad_vals);

    array::Array<T> res(grad_outputs.size());
    res.from_vector(grad_outputs);
    return res;
}

// Explicit instantations

// TorchNNFunc

// template class TorchNNFunc<float>;

template class TorchNNFunc<complexf>;

// template class TorchNNFunc<double>;

template class TorchNNFunc<complexd>;

// template class TorchNNFunc<long double>;

template class TorchNNFunc<complexdd>;

} // namespace gallite::pyonfuncs