#pragma once
//// (what stan/math/prim/fun/inv_inc_beta.hpp reads to run its vectorised form chunk by chunk; defined in
////  functions/inv_inc_beta.hpp, included after the engine)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (a, b, p: each a plain column of vars or numbers, or one number or one var (the operands of a function of a pair),
////  at least one a column, at least one with vars)
template <typename A, typename B, typename P>
constexpr bool is_an_inv_inc_beta_run_by_chunks() {

      return is_an_operand_of_a_function_of_a_pair<A>() && is_an_operand_of_a_function_of_a_pair<B>()
             && is_an_operand_of_a_function_of_a_pair<P>()
             && (stan::is_eigen_col_vector<std::decay_t<A>>::value || stan::is_eigen_col_vector<std::decay_t<B>>::value
                 || stan::is_eigen_col_vector<std::decay_t<P>>::value)
             && !stan::is_constant_all<A, B, P>::value;

}
//// (the plain column of vars Stan's call returns: the first column operand's shape, of vars)
template <typename A, typename B, typename P>
using result_of_an_inv_inc_beta_t = stan::math::promote_scalar_t<
    stan::math::var,
    stan::plain_type_t<std::conditional_t<
        stan::is_eigen_col_vector<std::decay_t<A>>::value, A,
        std::conditional_t<stan::is_eigen_col_vector<std::decay_t<B>>::value, B, P>>>>;
//// (true when the columns have the same rows, more than min(50, chunk_size), cut, and each is read by chunks)
template <typename A, typename B, typename P>
bool inv_inc_beta_runs_by_chunks(const A& a,
                                 const B& b,
                                 const P& p);
//// (Result: the plain column of vars Stan's own call returns)
template <typename Result, typename A, typename B, typename P>
Result inv_inc_beta_by_chunks(const A& a,
                              const B& b,
                              const P& p);

}  // namespace chunked_functions
}  // namespace nico
