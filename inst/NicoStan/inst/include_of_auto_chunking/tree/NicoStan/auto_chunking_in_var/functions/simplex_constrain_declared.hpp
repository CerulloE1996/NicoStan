#pragma once
//// (what stan/math/rev/constraint/simplex_constrain.hpp reads to run itself chunk by chunk; defined in
////  functions/simplex_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the K - 1 free values, a column of vars; lp: the log density the Jacobian term is added into, when Jacobian;
////  the simplex returned holds no rows of its own: a handle onto the engine's operation over the two stores of the
////  evaluation, its values and its adjoints)
template <bool Jacobian, typename T>
stan::plain_type_t<T> simplex_constrain_by_chunks(const T& y,
                                                  stan::math::var* lp);
//// (the simplex runs chunk by chunk when its K rows are bigger than min(50, chunk_size) and cut, and y is read by
////  chunks)
template <typename T>
bool simplex_runs_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
