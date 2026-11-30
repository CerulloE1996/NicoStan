#pragma once
//// (what stan/math/rev/fun/to_var_value.hpp reads to run itself chunk by chunk; defined in functions/to_var_value.hpp,
////  agent 088, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>
#include <stan/math/prim/meta/plain_type.hpp>
#include <stan/math/prim/meta/promote_scalar_type.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (the values' type of the result: stock's promote_scalar_t<double, T> of the plain operand, a type only)
template <typename T>
using values_of_to_var_value_t = stan::math::promote_scalar_t<double, stan::plain_type_t<std::decay_t<T>>>;
//// (a a plain column of vars read by chunks, or a plain matrix or row vector of vars, of more than min(50, chunk_size)
////  elements)
template <typename T>
bool to_var_value_runs_by_chunks(const T& a);
template <typename T>
stan::math::var_value<values_of_to_var_value_t<T>> to_var_value_by_chunks(const T& a);

}  // namespace chunked_functions
}  // namespace nico
