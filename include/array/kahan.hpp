#pragma once

#if defined(__GNUC__) && !defined(__clang__)
  #define GALLITE_NO_FASTMATH_BEGIN \
      _Pragma("GCC push_options") \
      _Pragma("GCC optimize(\"no-fast-math\")")
  #define GALLITE_NO_FASTMATH_END \
      _Pragma("GCC pop_options")
#elif defined(__clang__)
  #define GALLITE_NO_FASTMATH_BEGIN \
      _Pragma("clang fp reassociate(off)")
  #define GALLITE_NO_FASTMATH_END
#else
  #define GALLITE_NO_FASTMATH_BEGIN
  #define GALLITE_NO_FASTMATH_END
#endif