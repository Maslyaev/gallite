#include <cstdlib>
#include <cstddef>
#include <initializer_list>
#include <vector>

namespace gallite::array
{

template <typename T> 
struct Array{
    int dim
    std::vector<int> shape
    std::size_t dsize

    // public 
    Array(std::initializer_list<T>)
};

template <typename T> 
struct Array{
    int dim
    std::vector<int> shape
    std::size_t dsize    

    // public 
    Array(std::initializer_list<std::initializer_list<T>>)
    ~Array() = 0
};


} // namespace gallite::array