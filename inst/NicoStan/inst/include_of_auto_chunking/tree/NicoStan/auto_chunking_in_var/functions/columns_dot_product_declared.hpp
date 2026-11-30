#pragma once
//// Declaration only (defined in functions/columns_dot_product.hpp, included through
//// functions/included_by_the_one_worker_agent_029.hpp): the plain-Eigen overload of columns_dot_product run by chunks.

namespace nico {
namespace chunked_functions {

template <typename Result, typename T1, typename T2>
Result columns_dot_product_of_plain_matrices_by_chunks(const T1& v1,
                                                       const T2& v2);

}  // namespace chunked_functions
}  // namespace nico
