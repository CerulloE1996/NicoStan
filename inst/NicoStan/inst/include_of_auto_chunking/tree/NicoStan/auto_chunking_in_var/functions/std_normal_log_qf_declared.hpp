#pragma once
//// (what stan/math/prim/prob/std_normal_log_qf.hpp reads to run itself chunk by chunk; defined in
////  functions/std_normal_log_qf.hpp, agent 088, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

//// (x a plain column of vars of more than min(50, chunk_size) rows, cut, read by chunks)
template <typename T>
bool std_normal_log_qf_runs_by_chunks(const T& x);
template <typename T>
stan::plain_type_t<T> std_normal_log_qf_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
