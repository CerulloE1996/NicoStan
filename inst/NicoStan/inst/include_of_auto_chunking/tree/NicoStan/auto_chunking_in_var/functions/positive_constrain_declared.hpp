#pragma once
//// (what stan/math/prim/constraint/positive_constrain.hpp reads to run positive_constrain chunk by chunk; defined in
////  functions/positive_constrain.hpp)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (y: a plain column of vars of more than min(50, chunk_size) rows, read by chunks; lp: the log density the Jacobian
////  term sum(y) is added into, when Jacobian; the result holds no rows of its own: a handle onto the engine's
////  operation over the two stores of the evaluation, its values and its adjoints)
template <bool Jacobian, typename T>
stan::plain_type_t<T> positive_constrain_by_chunks(const T& y,
                                                   stan::math::var* lp);

}  // namespace chunked_functions
}  // namespace nico
