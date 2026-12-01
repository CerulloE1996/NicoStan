#pragma once
//// Declaration only (defined in functions/rows_dot_self.hpp, included through
//// functions/included_by_the_one_worker_agent_029.hpp): the var_value overload of rows_dot_self run by chunks.

namespace nico {
namespace chunked_functions {

//// (cut RDS2: the result's type itself, a var_value or a plain column of vars)
template <typename Result, typename T>
Result rows_dot_self_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
