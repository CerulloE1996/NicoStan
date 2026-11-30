#pragma once
//// (what stan/math/prim/fun/mean.hpp reads; defined in functions/mean.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var mean_by_chunks(const T_m& m);

}  // namespace chunked_functions
}  // namespace nico
