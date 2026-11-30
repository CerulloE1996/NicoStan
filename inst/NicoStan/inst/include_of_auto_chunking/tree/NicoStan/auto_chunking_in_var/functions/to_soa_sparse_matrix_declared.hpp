#pragma once
//// (what stan/math/rev/fun/to_soa_sparse_matrix.hpp reads to run itself chunk by chunk; defined in
////  functions/to_soa_sparse_matrix.hpp, agent 088, 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace nico {
namespace chunked_functions {

//// (the call's operands: w a var_value of a dense vector, a plain column or matrix of vars, or a plain Eigen object of
////  numbers; u and v std::vectors of int; the call runs by chunks when an evaluation runs outside a chunk and one of
////  them is bigger than min(50, chunk_size))
template <typename W, typename Vec1, typename Vec2>
bool to_soa_sparse_matrix_runs_by_chunks(const W& w,
                                         const Vec1& u,
                                         const Vec2& v);
template <int Options, typename W, typename Vec1, typename Vec2>
stan::math::var_value<Eigen::SparseMatrix<double, Options>> to_soa_sparse_matrix_by_chunks(int m,
                                    int n,
                                    const W& w,
                                    const Vec1& u,
                                    const Vec2& v);

}  // namespace chunked_functions
}  // namespace nico
