#pragma once
//// (what stan/math/prim/fun/inc_beta.hpp reads to run its vectorised call chunk by chunk; defined in
////  functions/inc_beta.hpp. Each operand is read as functions/elementwise_function_of_a_pair_run_by_chunks.hpp reads
////  one: a plain column of numbers or of vars, or one number or one var)
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (a triple Stan's call can hand to the chunked form: each operand as above, at least one a column, at least one
////  with vars)
template <typename A, typename B, typename C>
constexpr bool is_a_triple_of_inc_beta_run_by_chunks() {

      return is_an_operand_of_a_function_of_a_pair<A>() && is_an_operand_of_a_function_of_a_pair<B>()
             && is_an_operand_of_a_function_of_a_pair<C>()
             && (stan::is_eigen_col_vector<std::decay_t<A>>::value || stan::is_eigen_col_vector<std::decay_t<B>>::value
                 || stan::is_eigen_col_vector<std::decay_t<C>>::value)
             && !stan::is_constant_all<A, B, C>::value;

}
//// (the plain column of vars Stan's call returns: the first column operand's shape, of vars)
template <typename A, typename B, typename C>
using result_of_inc_beta_t = stan::math::promote_scalar_t<
    stan::math::var,
    stan::plain_type_t<std::conditional_t<
        stan::is_eigen_col_vector<std::decay_t<A>>::value, A,
        std::conditional_t<stan::is_eigen_col_vector<std::decay_t<B>>::value, B, C>>>>;

template <typename A, typename B, typename C>
bool inc_beta_runs_by_chunks(const A& a,
                             const B& b,
                             const C& c);
template <typename Result, typename A, typename B, typename C>
Result inc_beta_by_chunks(const A& a,
                          const B& b,
                          const C& c);

}  // namespace chunked_functions
}  // namespace nico
