#pragma once
//// (what each vectorised binary scalar function's stan/math/prim/fun/<name>.hpp reads to run itself chunk by chunk;
////  defined in functions/elementwise_function_of_a_pair_run_by_chunks.hpp, each name's maths in functions/<name>.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (an operand of a function of a pair: a plain column of vars or numbers, or one number or one var)
template <typename T>
constexpr bool is_an_operand_of_a_function_of_a_pair() {

      using D = std::decay_t<T>;
      if constexpr (stan::is_stan_scalar<D>::value) {
            return std::is_arithmetic<D>::value || stan::is_var<D>::value;
      } else if constexpr (stan::is_eigen_col_vector<D>::value) {
            //// (a column of numbers is read in place as doubles, so only doubles or vars)
            using S = stan::value_type_t<D>;
            //// (or a data vector as stanc gives it, a member Eigen::Map<Eigen::Matrix<double,-1,1>>: one contiguous
            ////  column of doubles that lives as long as the model, read in place by operand_of as a plain column of
            ////  doubles is; without it, f(y, x) of a data y went on to the engine's operation pool. Only that exact
            ////  Map type)
            // return std::is_same<D, stan::plain_type_t<D>>::value
            //        && (std::is_same<S, double>::value || stan::is_var<S>::value);
            return (std::is_same<D, stan::plain_type_t<D>>::value
                    && (std::is_same<S, double>::value || stan::is_var<S>::value))
                   || std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                   //// (cut PT1, #3's catch: the const column Map a numbers row is read as (squared_distance, dot_product,
                   ////  elt_multiply); kind 3 takes its numbers into the store of the evaluation, so it is never read
                   ////  after the call)
                   || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value;
      } else {
            return false;
      }

}
//// (a pair Stan's call can hand to the chunked form: both operands as above, at least one a column, at least one
////  with vars)
template <typename A, typename B>
constexpr bool is_a_pair_run_by_chunks() {

      return is_an_operand_of_a_function_of_a_pair<A>() && is_an_operand_of_a_function_of_a_pair<B>()
             && (stan::is_eigen_col_vector<std::decay_t<A>>::value || stan::is_eigen_col_vector<std::decay_t<B>>::value)
             && !stan::is_constant_all<A, B>::value;

}
//// (the plain column of vars Stan's call returns: the column operand's shape, of vars)
template <typename A, typename B>
using result_of_a_pair_t = stan::math::promote_scalar_t<
    stan::math::var,
    stan::plain_type_t<std::conditional_t<stan::is_eigen_col_vector<std::decay_t<A>>::value, A, B>>>;

//// (a and b: each a plain column of vars or numbers, read by chunks, or one number or one var; at least one a column
////  of more than min(50, chunk_size) rows, cut, and at least one with vars)
template <typename A, typename B>
bool elementwise_of_a_pair_runs_by_chunks(const A& a,
                                          const B& b);
//// (Result: the plain column of vars Stan's own call returns)
template <typename Of, typename Result, typename A, typename B>
Result elementwise_of_a_pair_by_chunks(const A& a,
                                       const B& b);

}  // namespace chunked_functions
}  // namespace nico
