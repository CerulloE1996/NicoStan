#pragma once
//// (what stan/math/rev/fun/rep_matrix.hpp reads to run rep_matrix(var_value<Vec>, int n) chunk by chunk; defined in
////  functions/rep_matrix_var_vec.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

template <typename M, typename Vec>
stan::math::var_value<M> rep_var_vec_to_matrix_by_chunks(const Vec& x,
                                                         long n);

}  // namespace chunked_functions
}  // namespace nico
