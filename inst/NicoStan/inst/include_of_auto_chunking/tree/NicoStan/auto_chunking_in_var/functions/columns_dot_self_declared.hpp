#pragma once
//// Declaration only (defined in functions/columns_dot_self.hpp, included through
//// functions/included_by_the_one_worker_agent_029.hpp): the plain-Eigen overload of columns_dot_self run by chunks.

namespace nico {
namespace chunked_functions {

template <typename Result, typename T>
Result columns_dot_self_of_a_plain_matrix_by_chunks(const T& x);

}  // namespace chunked_functions
}  // namespace nico
