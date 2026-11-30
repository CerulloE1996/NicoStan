#pragma once
//// (what stan/math/rev/constraint/stochastic_row_constrain.hpp and stan/io/deserializer.hpp's
////  read_constrain_stochastic_row read to run Stan's stochastic_row_constrain chunk by chunk; defined in
////  functions/stochastic_row_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the N x (K - 1) free values in their column-major order, a column of vars read as a model reads them, or a
////  plain matrix of vars of its own; lp: the log density the Jacobian term is added into, when Jacobian; x: the
////  caller's N x K matrix of vars, passed by reference and filled in: it holds no element of its own, its columns (or
////  its rows) are handles onto the engine's operations over the two stores of the evaluation, its values and its
////  adjoints)
template <bool Jacobian, typename T, typename X>
void stochastic_row_constrain_by_chunks(const T& y,
                                        const long rows_of_y,
                                        const long cols_of_y,
                                        stan::math::var* lp,
                                        X& x);
//// (it runs chunk by chunk when its N x K elements are bigger than min(50, chunk_size) and cut, and y is read by
////  chunks)
template <typename T>
bool stochastic_row_runs_by_chunks(const T& y,
                                   const long rows_of_y,
                                   const long cols_of_y);

}  // namespace chunked_functions
}  // namespace nico
