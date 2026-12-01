#pragma once
//// fmax of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/fmax.hpp, which returns one of its operands itself (so a partial of 1 for the one
//// returned, 0 for the other): both NaN gives NaN partials; a NaN gives b (partial of b 1); b NaN gives a (partial of
//// a 1); else a > b gives a, otherwise b. That is the var-var form exactly. The var-number form (a var, b a number)
//// returns a when a >= b, so at a tie a == b exactly it gives a the partial 1 where this file gives 0: the one place
//// this file and Stan's var-number form differ, a tie of a value with the number, which a continuous parameter meets
//// with probability 0. The number-var form (a > b ? a : b) is matched exactly. The value is Stan's own double fmax
//// (std::fmax), the same value in every case. Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/fmax.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

struct fmax_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::fmax(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (std::isnan(a)) return std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
            if (std::isnan(b)) return 1.0;
            return a > b ? 1.0 : 0.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (std::isnan(b)) return std::isnan(a) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
            if (std::isnan(a)) return 1.0;
            return a > b ? 0.0 : 1.0;

      }
      //// (both partials at once, Stan's tests made once: the pair driver's reverse calls this in place of the two
      ////  above, with the same numbers in every case)
      static inline void partials_of_a_and_b(const double a,
                                             const double b,
                                             const double value,
                                             double& pa,
                                             double& pb) {

            (void)value;
            if (std::isnan(a)) {
                  pa = std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : 0.0;
                  pb = std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : 1.0;
                  return;
            }
            if (std::isnan(b)) {
                  pa = 1.0;
                  pb = 0.0;
                  return;
            }
            pa = a > b ? 1.0 : 0.0;
            pb = 1.0 - pa;

      }

};

//// (cut FM1, dba69e16's design read GO 20:56: stock's fmax and fmin of vars make no node of their own,
////  rev/fun/fmax.hpp returns a or b itself (a > b for two vars, a >= b with a number, stan::math::var(b) when the
////  number wins, a callback node only for two NaNs). So each chunk runs stock's own scalar call on its elements and
////  keeps what it returns, as functions/diag_matrix.hpp:95-120 keeps v's own vars: no values, adjoints, node or
////  reverse of our own. They sit in the store of the evaluation; a held operand's vars of a chunk's rows come from the
////  engine's read at rows, never its data(). A pair this does not cover keeps the pair route.)
template <typename Result, typename Of, typename A, typename B, typename F>
Result pair_returning_stans_own_vars_by_chunks(const A& a,
                                               const B& b,
                                               const F& stans_own) {

      namespace ac = ::nico::auto_chunking;
      const std::uintptr_t a_operation = [&]() -> std::uintptr_t {
            if constexpr (std::is_same<std::decay_t<A>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  const auto& st = ac::storage_of(const_cast<std::decay_t<A>&>(a));
                  return st.nico_holds_an_operation() ? st.nico_operation() : 0;
            } else {
                  return 0;
            }
      }();
      const std::uintptr_t b_operation = [&]() -> std::uintptr_t {
            if constexpr (std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  const auto& st = ac::storage_of(const_cast<std::decay_t<B>&>(b));
                  return st.nico_holds_an_operation() ? st.nico_operation() : 0;
            } else {
                  return 0;
            }
      }();
      //// (two held columns would share the engine's one read at rows: the pair route keeps them)
      //// (an operand of numbers keeps the pair route too: where the number wins, stock makes a new leaf node,
      ////  stan::math::var(b), one a row on the main tape; the 22:1x ruling puts one node on the main tape, so only two
      ////  operands of vars, whose result is always one operand's own node, take this route)
      constexpr bool both_have_vars = stan::is_var<stan::scalar_type_t<std::decay_t<A>>>::value
                                      && stan::is_var<stan::scalar_type_t<std::decay_t<B>>>::value;
      if constexpr (!both_have_vars) {
            return elementwise_of_a_pair_by_chunks<Of, Result>(a, b);
      }
      const bool a_can_read = [&]() -> bool {
            if constexpr (stan::is_stan_scalar<std::decay_t<A>>::value) {
                  return true;
            } else if constexpr (std::is_same<std::decay_t<A>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  const auto& st = ac::storage_of(const_cast<std::decay_t<A>&>(a));
                  return st.nico_holds_an_operation() || !st.nico_is_a_nuisance();
            } else if constexpr (stan::is_eigen_col_vector<std::decay_t<A>>::value
                                 && std::is_arithmetic<stan::value_type_t<std::decay_t<A>>>::value) {
                  return true;
            } else {
                  return false;
            }
      }();
      const bool b_can_read = [&]() -> bool {
            if constexpr (stan::is_stan_scalar<std::decay_t<B>>::value) {
                  return true;
            } else if constexpr (std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                  const auto& st = ac::storage_of(const_cast<std::decay_t<B>&>(b));
                  return st.nico_holds_an_operation() || !st.nico_is_a_nuisance();
            } else if constexpr (stan::is_eigen_col_vector<std::decay_t<B>>::value
                                 && std::is_arithmetic<stan::value_type_t<std::decay_t<B>>>::value) {
                  return true;
            } else {
                  return false;
            }
      }();
      if (!a_can_read || !b_can_read || (a_operation != 0 && b_operation != 0)) {
            return elementwise_of_a_pair_by_chunks<Of, Result>(a, b);
      }
      const long ra = rows_of_an_operand_of_a_pair(a);
      const long R = ra >= 0 ? ra : rows_of_an_operand_of_a_pair(b);
      //// (the bytes of one row: the operands', and the result's stan::math::var, 8)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<A>() + bytes_of_a_row_of<B>() + 8);
      static_assert(sizeof(stan::math::var) == sizeof(double), "a stan::math::var is one node's pointer, one number");
      stan::math::var* const x = reinterpret_cast<stan::math::var*>(ac::numbers_of_the_evaluation(R));
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R, s + rows_of_a_chunk) - s;
            ac::inside_the_engine in_a_chunk;
            const stan::math::var* const a_vars = [&]() -> const stan::math::var* {
                  if constexpr (std::is_same<std::decay_t<A>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                        if (a_operation == 0) return a.data() + s;
                        long* const rows_of_the_chunk = ::nico::auto_chunking::rows_kept_for_a_read(n);
                        for (long i = 0; i < n; i++) rows_of_the_chunk[i] = s + i;
                        return ::nico::auto_chunking::vars_of_the_operation_at_rows(a_operation, rows_of_the_chunk, n);
                  } else {
                        return nullptr;
                  }
            }();
            const stan::math::var* const b_vars = [&]() -> const stan::math::var* {
                  if constexpr (std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                        if (b_operation == 0) return b.data() + s;
                        long* const rows_of_the_chunk = ::nico::auto_chunking::rows_kept_for_a_read(n);
                        for (long i = 0; i < n; i++) rows_of_the_chunk[i] = s + i;
                        return ::nico::auto_chunking::vars_of_the_operation_at_rows(b_operation, rows_of_the_chunk, n);
                  } else {
                        return nullptr;
                  }
            }();
            for (long i = 0; i < n; i++) {
                  new (&x[s + i]) stan::math::var(stans_own([&]() -> decltype(auto) {
                        if constexpr (stan::is_stan_scalar<std::decay_t<A>>::value) {
                              return (a);
                        } else if constexpr (std::is_same<std::decay_t<A>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                              return (a_vars[i]);
                        } else {
                              return static_cast<double>(a.coeff(s + i));
                        }
                  }(), [&]() -> decltype(auto) {
                        if constexpr (stan::is_stan_scalar<std::decay_t<B>>::value) {
                              return (b);
                        } else if constexpr (std::is_same<std::decay_t<B>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
                              return (b_vars[i]);
                        } else {
                              return static_cast<double>(b.coeff(s + i));
                        }
                  }()));
            }
      }
      Result result;
      ac::view_of_the_parameters(result, x, R);
      return result;

}
template <typename Result, typename A, typename B>
Result fmax_returning_stans_own_vars_by_chunks(const A& a,
                                               const B& b) {

      return pair_returning_stans_own_vars_by_chunks<Result, fmax_run_by_chunks>(a, b, [](const auto& u, const auto& v) {
            return stan::math::fmax(u, v);
      });

}

}  // namespace chunked_functions
}  // namespace nico
