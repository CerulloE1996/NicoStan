#pragma once
//// (what stan/math/rev/constraint/corr_matrix_constrain.hpp and stan/io/deserializer.hpp read to run
////  corr_matrix_constrain chunk by chunk; defined in functions/corr_matrix_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the (K (K - 1)) / 2 free values, a column of vars; lp: the log density the Jacobian terms are added into, when
////  Jacobian; x: the caller's K x K matrix of vars, filled in by reference with handles onto the two stores of the
////  evaluation, its values and its adjoints)
template <bool Jacobian, typename T, typename X>
void corr_matrix_constrain_by_chunks(const T& y,
                                     const long K,
                                     stan::math::var* lp,
                                     X& x);
//// (the same, x returned: for stan/math/rev/constraint/corr_matrix_constrain.hpp's entry)
template <bool Jacobian, typename T>
auto corr_matrix_constrain_returned_by_chunks(const T& y,
                                              const long K,
                                              stan::math::var* lp);
//// (corr_matrix_constrain runs chunk by chunk when y has its size, the K K elements of x are bigger than min(50,
////  chunk_size) and cut, and y is read by chunks)
template <typename T>
bool corr_matrix_runs_by_chunks(const T& y,
                                const long K);

}  // namespace chunked_functions
}  // namespace nico
