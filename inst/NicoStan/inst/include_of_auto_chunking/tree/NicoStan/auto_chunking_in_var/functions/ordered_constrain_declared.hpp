#pragma once
//// (what stan/math/rev/constraint/ordered_constrain.hpp and stan/io/deserializer.hpp read to run ordered_constrain chunk
////  by chunk; defined in functions/ordered_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the N free values, a column of vars; lp: the log density the Jacobian term, the sum of y's rows 1 to N - 1, is
////  added into, when Jacobian; the ordered x returned holds no rows of its own: a handle onto the engine's operation
////  over the two stores of the evaluation, its values and its adjoints)
template <bool Jacobian, typename T>
stan::plain_type_t<T> ordered_constrain_by_chunks(const T& y,
                                                  stan::math::var* lp);
//// (ordered_constrain runs chunk by chunk when its N rows are bigger than min(50, chunk_size) and cut, and y is read by
////  chunks)
template <typename T>
bool ordered_runs_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
