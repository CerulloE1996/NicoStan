#pragma once
//// (what stan/math/rev/fun/variance.hpp reads to run itself chunk by chunk; defined in functions/variance.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_m>
stan::math::var variance_by_chunks(const T_m& m);
//// (cut SD1: what stan/math/rev/fun/sd.hpp reads to run a column of vars chunk by chunk, stock sd's one node)
template <typename T_m>
stan::math::var sd_by_chunks(const T_m& m);
//// (cut VR4 b: what the var_matrix overload of stan/math/rev/fun/variance.hpp reads, stock's lines on x's values)
template <typename Mat>
stan::math::var variance_of_a_var_matrix_by_chunks(const Mat& x);

}  // namespace chunked_functions
}  // namespace nico
