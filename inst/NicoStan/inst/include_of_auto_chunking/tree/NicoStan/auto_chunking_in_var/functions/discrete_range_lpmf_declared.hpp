#pragma once
//// (what stan/math/prim/prob/discrete_range_lpmf.hpp reads to run itself chunk by chunk; defined in
////  functions/discrete_range_lpmf.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_lower, typename T_upper>
double discrete_range_lpmf_by_chunks(const T_y& y,
                                     const T_lower& lower,
                                     const T_upper& upper);

}  // namespace chunked_functions
}  // namespace nico
