#pragma once
//// (what stan/math/prim/prob/hypergeometric_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/hypergeometric_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (the operands hypergeometric_lpmf takes: each an int or a std::vector<int>, as Stan's scalar_seq_view reads them)
template <typename T>
struct is_an_int_or_ints_of_hypergeometric_lpmf {

      using D = std::decay_t<T>;
      static constexpr bool value = std::is_same<D, int>::value || std::is_same<D, std::vector<int>>::value;

};

template <bool propto, typename T_n, typename T_N, typename T_a, typename T_b>
double hypergeometric_lpmf_by_chunks(const T_n& n,
                                     const T_N& N,
                                     const T_a& a,
                                     const T_b& b);

}  // namespace chunked_functions
}  // namespace nico
