#pragma once
//// (what stan/math/rev/constraint/positive_ordered_constrain.hpp and stan/io/deserializer.hpp read to run
////  positive_ordered_constrain chunk by chunk; defined in functions/positive_ordered_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the N free values, a column of vars; lp: the log density the Jacobian term, the sum of y, is added into, when
////  Jacobian; the positive ordered x returned holds no rows of its own: a handle onto the engine's operation over the
////  two stores of the evaluation, its values and its adjoints)
template <bool Jacobian, typename T>
stan::plain_type_t<T> positive_ordered_constrain_by_chunks(const T& y,
                                                           stan::math::var* lp);
//// (positive_ordered_constrain runs chunk by chunk when its N rows are bigger than min(50, chunk_size) and cut, and y
////  is read by chunks)
template <typename T>
bool positive_ordered_runs_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
