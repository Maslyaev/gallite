// #include <algorithm>
// #include <functional>
// #include <iostream>
// #include <list>
// #include <numeric>
// #include <random>
// #include <vector>
 
// void println(auto const rem, std::ranges::range auto const& v)
// {
//     for (std::cout << rem; auto const& e : v)
//         std::cout << e << ' ';
//     std::cout << '\n';
// }
 
// int main()
// {
//     std::list<int> l(10);
//     std::iota(l.begin(), l.end(), -4);
 
//     // can't use shuffle on a list (requires random access), but can use it on a vector
//     std::vector<std::reference_wrapper<int>> v(l.begin(), l.end());
 
//     std::ranges::shuffle(v, std::mt19937{std::random_device{}()});
 
//     println("Contents of the list: ", l);
//     println("Contents of the list, as seen through a shuffled vector: ", v);
 
//     std::cout << "Doubling the values in the initial list...\n";
//     std::ranges::for_each(l, [](int& i) { i *= 2; });
 
//     println("Contents of the list, as seen through a shuffled vector: ", v);
// }

#include<iostream>

int main() {
    if (__cplusplus == 202101L) std::cout << "C++23";
    else if (__cplusplus == 202002L) std::cout << "C++20";
    else if (__cplusplus == 201703L) std::cout << "C++17";
    else if (__cplusplus == 201402L) std::cout << "C++14";
    else if (__cplusplus == 201103L) std::cout << "C++11";
    else if (__cplusplus == 199711L) std::cout << "C++98";
    else std::cout << "pre-standard C++." << __cplusplus;
    std::cout << "\n";
}
