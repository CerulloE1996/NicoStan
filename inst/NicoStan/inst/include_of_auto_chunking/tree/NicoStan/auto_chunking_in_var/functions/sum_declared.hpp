#pragma once
//// (what stan/math/rev/fun/sum.hpp reads to run sum chunk by chunk; defined in functions/sum.hpp, agent 088, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (v a plain column of vars, or a std::vector of vars, of more than min(50, chunk_size) rows, read by chunks)
template <typename T_v>
stan::math::var sum_by_chunks(const T_v& v);
//// (x a var_value of a plain matrix or vector of more than min(50, chunk_size) elements: its own values and adjoints)
template <typename T>
stan::math::var sum_of_a_var_matrix_by_chunks(const T& x);
//// (x a matrix of vars the engine holds in columns or rows, of more than min(50, chunk_size) elements: read through the
////  held reader, never made whole; false for any other matrix)
template <typename T>
inline bool sum_of_a_held_matrix_by_chunks(const T& x,
                                           stan::math::var& result);

}  // namespace chunked_functions
}  // namespace nico
