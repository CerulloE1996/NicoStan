#pragma once
//// Declaration only (defined in functions/rows_dot_product.hpp, included through
//// functions/included_by_the_one_worker_agent_029.hpp): the var_value overload of rows_dot_product run by chunks.

namespace nico {
namespace chunked_functions {

//// (cut RDP2: the result's type itself, a var_value or a plain column of vars)
template <typename Result, typename T1, typename T2>
Result rows_dot_product_by_chunks(const T1& v1,
                                  const T2& v2);

}  // namespace chunked_functions
}  // namespace nico
