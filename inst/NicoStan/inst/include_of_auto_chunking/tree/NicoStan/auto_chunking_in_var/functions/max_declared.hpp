#pragma once
//// (what stan/math/prim/fun/max.hpp reads to run max of a column of vars chunk by chunk; defined in functions/max.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var max_by_chunks(const T_m& m);

}  // namespace chunked_functions
}  // namespace nico
