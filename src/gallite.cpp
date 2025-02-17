#include <string>

#include "core/equation.hpp"
#include "gallite.hpp"
// #include <array/array.hpp>

namespace gallite::interface{

Dummy::Dummy(std::string input_val)
: mock_value(input_val)
{
    times_changed = 0;
}

void Dummy::push_back(const char val)
{
    mock_value.push_back(val);
    times_changed++;
}

void Dummy::print()
{
    std::cout << mock_value << ' ' << times_changed << '\n';
}

}   // namespace gallite::base