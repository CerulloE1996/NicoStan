#pragma once
//// (what stan/math/rev/constraint/cholesky_factor_constrain.hpp and stan/io/deserializer.hpp read to run
////  cholesky_factor_constrain chunk by chunk; defined in functions/cholesky_factor_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the (N (N + 1)) / 2 + (M - N) N free values, a column of vars; lp: the log density the Jacobian term, the sum
////  of the free values on the diagonal, is added into, when Jacobian; x: the caller's M x N matrix of vars, filled in
////  by reference with handles onto the two stores of the evaluation, its values and its adjoints)
template <bool Jacobian, typename T, typename X>
void cholesky_factor_constrain_by_chunks(const T& y,
                                         const long M,
                                         const long N,
                                         stan::math::var* lp,
                                         X& x);
//// (the same, x returned: for stan/math/rev/constraint/cholesky_factor_constrain.hpp's entry)
template <bool Jacobian, typename T>
auto cholesky_factor_constrain_returned_by_chunks(const T& y,
                                                  const long M,
                                                  const long N,
                                                  stan::math::var* lp);
//// (cholesky_factor_constrain runs chunk by chunk when M >= N >= 1, y has its size, the M N elements of x are bigger
////  than min(50, chunk_size) and cut, and y is read by chunks)
template <typename T>
bool cholesky_factor_runs_by_chunks(const T& y,
                                    const long M,
                                    const long N);

}  // namespace chunked_functions
}  // namespace nico
