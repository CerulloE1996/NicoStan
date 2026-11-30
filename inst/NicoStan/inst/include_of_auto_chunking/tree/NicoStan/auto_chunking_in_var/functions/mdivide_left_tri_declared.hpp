#pragma once
//// (what stan/math/rev/fun/mdivide_left_tri.hpp reads to run mdivide_left_tri<Lower>(matrix of vars, column of vars)
////  chunk by chunk; defined in functions/mdivide_left_tri.hpp. Result: Stan's own return type, a column of vars that
////  holds no rows of its own, only the engine's handle onto the values and adjoints in the store of the evaluation)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

template <typename Result, typename TA, typename TB>
Result mdivide_left_tri_low_by_chunks(const TA& A,
                                      const TB& b);

}  // namespace chunked_functions
}  // namespace nico
