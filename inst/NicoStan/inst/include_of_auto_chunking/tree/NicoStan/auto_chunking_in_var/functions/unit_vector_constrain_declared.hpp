#pragma once
//// (what stan/math/rev/constraint/unit_vector_constrain.hpp and stan/io/deserializer.hpp read to run
////  unit_vector_constrain chunk by chunk; defined in functions/unit_vector_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y: the K free values, a column of vars; lp: the log density the term -0.5 dot_self(y) is added into, when
////  Jacobian; the unit vector returned holds no rows of its own: a handle onto the engine's operation over the two
////  stores of the evaluation, its values and its adjoints)
template <bool Jacobian, typename T>
stan::plain_type_t<T> unit_vector_constrain_by_chunks(const T& y,
                                                      stan::math::var* lp);
//// (unit_vector_constrain runs chunk by chunk when its K rows are bigger than min(50, chunk_size) and cut, and y is read
////  by chunks)
template <typename T>
bool unit_vector_runs_by_chunks(const T& y);

}  // namespace chunked_functions
}  // namespace nico
