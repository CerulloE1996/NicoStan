#pragma once
//// (what stan/math/rev/constraint/cholesky_corr_constrain.hpp and stan/io/deserializer.hpp read to run
////  cholesky_corr_constrain chunk by chunk; defined in functions/cholesky_corr_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the (K (K - 1)) / 2 free values, a column of vars; lp: the log density the Jacobian terms are added into, when
////  Jacobian; x: the caller's K x K matrix of vars, filled in by reference with handles onto the two stores of the
////  evaluation, its values and its adjoints)
template <bool Jacobian, typename T, typename X>
void cholesky_corr_constrain_by_chunks(const T& y,
                                       const long K,
                                       stan::math::var* lp,
                                       X& x);
//// (the same, x returned: for stan/math/rev/constraint/cholesky_corr_constrain.hpp's entry)
template <bool Jacobian, typename T>
auto cholesky_corr_constrain_returned_by_chunks(const T& y,
                                                const long K,
                                                stan::math::var* lp);
//// (cholesky_corr_constrain runs chunk by chunk when y has its size, the K K elements of x are bigger than min(50,
////  chunk_size) and cut, and y is read by chunks)
template <typename T>
bool cholesky_corr_runs_by_chunks(const T& y,
                                  const long K);

}  // namespace chunked_functions
}  // namespace nico
