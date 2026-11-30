#ifndef STAN_MATH_PRIM_FUN_BINARY_LOG_LOSS_HPP
#define STAN_MATH_PRIM_FUN_BINARY_LOG_LOSS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <algorithm>
namespace nico {
namespace chunked_functions {
struct binary_log_loss_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/minus.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <algorithm>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * Returns the log loss function for binary classification
 * with specified reference and response values.
 *
 * The log loss function for prediction \f$\hat{y} \in [0, 1]\f$
 * given outcome \f$y \in \{ 0, 1 \}\f$ is
 *
 * \f$\mbox{logloss}(1, \hat{y}) = -\log \hat{y} \f$, and
 *
 * \f$\mbox{logloss}(0, \hat{y}) = -\log (1 - \hat{y}) \f$.
 *
 * @tparam T value type
 * @param[in] y reference value, either 0 or 1
 * @param[in] y_hat response value in [0, 1]
 * @return Log loss for response given reference value
 */
template <typename T, require_arithmetic_t<T>* = nullptr>
inline T binary_log_loss(int y, const T& y_hat) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
  using std::log;
  return y ? -log(y_hat) : -log1m(y_hat);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_hat)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binary_log_loss>(y, y_hat)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binary_log_loss, false>(
          [](const auto&... nico_a) { return binary_log_loss(nico_a...); }, y, y_hat);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_hat)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binary_log_loss(nico_a...); }(y, y_hat));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the binary log loss function, when
 * the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return Binary log loss function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_not_var_matrix_t<T2>* = nullptr>
inline auto binary_log_loss(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own binary_log_loss chunk by
  ////  chunk, NicoStan/auto_chunking_in_var/functions/binary_log_loss.hpp; y only as one int)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::binary_log_loss_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  //// (y as an array of ints (Stan's binary_log_loss(array[] int, vector), the vectorised call reaching Stan's scalar
  ////  form of one int and one parameter, stan/math/rev/fun/binary_log_loss.hpp:52-62, one element at a time) and y_hat
  ////  a column of vars: the same pair route, the same maths of functions/binary_log_loss.hpp (value and partial of
  ////  rev/fun/binary_log_loss.hpp:54-55 and :58-59). The ints are read once, chunk by chunk, as numbers into the store
  ////  of the evaluation (numbers_of_the_evaluation, the blocks made once before sampling), which the pair's column of
  ////  numbers reads in place in the forward and again in the reverse; the Map is only a view on it)
  if constexpr (std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && ::nico::chunked_functions::is_a_pair_run_by_chunks<double, T2>()) {
    const long rows_of_y = static_cast<long>(a.size());
    if (rows_of_y == static_cast<long>(b.size())
        && ::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(0.0, b)) {
      double* const numbers_of_y = ::nico::auto_chunking::numbers_of_the_evaluation(rows_of_y);
      ::nico::auto_chunking::for_each_chunk(rows_of_y, [&](const long first, const long rows) {
        for (long k = first; k < first + rows; k++) {
          numbers_of_y[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
        }
      });
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::binary_log_loss_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<double, T2>>(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_y,
                                                                                                                  rows_of_y),
                                                                     b);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, moved in from in front of
    ////  the lambda; no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("binary_log_loss",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) {
    return binary_log_loss(c, d);
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()),
                    decltype(a),
                    decltype(b)>::value
                && !std::is_same<
                       typename std::decay<T1>::type,
                       std::vector<int>>::value
                && !std::is_same<
                       typename std::decay<T2>::type,
                       std::vector<int>>::value) {
    if (::nico::chunked_var::every_call_is_taken<
            ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>,
            ::nico::chunked_var::call::of_binary_log_loss>(
            a,
            b)) {
      return ::nico::chunked_var::every_call_taken<
          ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>,
          ::nico::chunked_var::call::of_binary_log_loss,
          false>(
          [](const auto&... nico_a) { return binary_log_loss(nico_a...); },
          a,
          b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<
                      decltype(a),
                      decltype(b)>::value) {
      return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
          [](const auto&... nico_a) { return binary_log_loss(nico_a...); }(
              a,
              b));
    } else {
      if constexpr (std::is_integral<typename std::decay<T1>::type>::value
                    && std::is_same<
                           return_type_t<T1, T2>,
                           stan::math::var_value<double>>::value) {
        if constexpr (std::is_same<
                          typename std::decay<T2>::type,
                          Eigen::Matrix<return_type_t<T1, T2>, -1, 1>>::value) {
          if (b.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            return a
                       ? stan::math::minus(stan::math::log(b))
                       : stan::math::minus(stan::math::log1m(b));
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T2>::type,
                                 Eigen::Matrix<return_type_t<T1, T2>, 1, -1>>::value) {
          if (b.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            return stan::math::transpose(
                a
                    ? stan::math::minus(
                          stan::math::log(
                              stan::math::to_vector(b)))
                    : stan::math::minus(
                          stan::math::log1m(
                              stan::math::to_vector(b))));
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T2>::type,
                                 std::vector<return_type_t<T1, T2>>>::value) {
          if (b.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(b.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))
              && (::nico::auto_chunking::is_a_held_op_array(b)
                  || ::nico::auto_chunking::is_a_nuisance_array(b))) {
            return stan::math::to_array_1d(
                a
                    ? stan::math::minus(
                          stan::math::log(
                              stan::math::to_vector(b)))
                    : stan::math::minus(
                          stan::math::log1m(
                              stan::math::to_vector(b))));
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T2>::type,
                                 Eigen::Matrix<return_type_t<T1, T2>, -1, -1>>::value) {
              const Eigen::Index n_rows = b.rows();
              const Eigen::Index n_cols = b.cols();
              const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>& b_st
                  = reinterpret_cast<
                        const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>&>(b);
              const bool b_in_cols = b_st.nico_in_columns();
              const bool b_in_rows = b_st.nico_in_rows();
              if (n_rows > 0
                  && n_cols > 0
                  && (b_in_cols || (!b_in_rows && n_rows >= n_cols))
                  && ::nico::auto_chunking::buffer_can_wait(n_rows)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
                    Eigen::Matrix<return_type_t<T1, T2>, -1, -1> out;
                    Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>& out_st
                        = reinterpret_cast<
                              Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>&>(out);
                    out_st.nico_wait(
                        n_rows,
                        n_cols);
                    bool all_held = true;
                    for (Eigen::Index col_idx = 0; col_idx < n_cols; col_idx++) {
                          const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> col_slice
                              = stan::math::col(
                                  b,
                                  static_cast<std::size_t>(col_idx + 1));
                          const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> col_out
                              = a
                                  ? stan::math::minus(
                                        stan::math::log(col_slice))
                                  : stan::math::minus(
                                        stan::math::log1m(col_slice));
                          const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>& out_col_st
                              = reinterpret_cast<
                                    const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>&>(
                                    col_out);
                          if (!out_col_st.nico_holds_an_operation()) {
                                all_held = false;
                                break;
                          }
                          const std::uintptr_t op_handle = out_col_st.nico_operation();
                          ::nico::auto_chunking::operation_is_shared(op_handle);
                          ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
                          out_st.nico_hold_the_column(
                              col_idx,
                              op_handle);
                    }
                    if (all_held) {
                          return out;
                    }
              } else if (n_rows > 0
                         && n_cols > 0
                         && (b_in_rows || (!b_in_cols && n_cols > n_rows))
                         && ::nico::auto_chunking::buffer_can_wait(n_cols)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
                    Eigen::Matrix<return_type_t<T1, T2>, -1, -1> out;
                    Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>& out_st
                        = reinterpret_cast<
                              Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>&>(out);
                    out_st.nico_wait_in_rows(
                        n_rows,
                        n_cols);
                    bool all_held = true;
                    for (Eigen::Index row_idx = 0; row_idx < n_rows; row_idx++) {
                          const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> row_slice
                              = stan::math::to_vector(
                                    stan::math::row(
                                        b,
                                        static_cast<std::size_t>(row_idx + 1)));
                          const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> row_out
                              = a
                                  ? stan::math::minus(
                                        stan::math::log(row_slice))
                                  : stan::math::minus(
                                        stan::math::log1m(row_slice));
                          const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>& out_row_st
                              = reinterpret_cast<
                                    const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>&>(
                                    row_out);
                          if (!out_row_st.nico_holds_an_operation()) {
                                all_held = false;
                                break;
                          }
                          const std::uintptr_t op_handle = out_row_st.nico_operation();
                          ::nico::auto_chunking::operation_is_shared(op_handle);
                          ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
                          out_st.nico_hold_the_row(
                              row_idx,
                              op_handle);
                    }
                    if (all_held) {
                          return out;
                    }
              } else if (n_rows > 0
                         && n_cols > 0
                         && b_in_rows
                         && ::nico::auto_chunking::buffer_can_wait(n_rows)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
                    const Eigen::Index s_len = std::max<Eigen::Index>(
                        65,
                        n_rows);
                    const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> z_seed
                        = stan::math::rep_vector(
                              return_type_t<T1, T2>(0.0),
                              static_cast<int>(s_len));
                    if (reinterpret_cast<
                            const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>&>(
                            z_seed).nico_holds_an_operation()) {
                          Eigen::Matrix<return_type_t<T1, T2>, -1, -1> out;
                          Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>& out_st
                              = reinterpret_cast<
                                    Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, -1, 0>&>(
                                    out);
                          out_st.nico_wait(
                              n_rows,
                              n_cols);
                          bool all_held = true;
                          for (Eigen::Index col_idx = 0; col_idx < n_cols; col_idx++) {
                                //// (column col_idx of b, its n_rows elements gathered into ONE block of the storage made once:
                                ////  each element read from the held operation b's table names for it, with no vector made for
                                ////  it; an element with no operation is read as before; the same vars the 50-var tiles held)
                                const stan::math::var* const gathered_column = ::nico::auto_chunking::vars_gathered_into_one_block(
                                    static_cast<long>(n_rows),
                                    [&](const long r, stan::math::var& var_of_r) {
                                          //// (b's table: an entry tagged 1 names the held operation of that element's row, as col does)
                                          const std::uintptr_t entry = b_st.nico_table()[static_cast<Eigen::Index>(r)];
                                          const std::uintptr_t h = entry >> 3;
                                          if ((entry & 7) == 1 && h > 0 && (h & (static_cast<std::uintptr_t>(1) << 50)) == 0) {
                                                ::nico::auto_chunking::operation_is_shared(h);
                                                var_of_r = ::nico::auto_chunking::row_of_an_operation(
                                                    static_cast<long>(h) - 1,
                                                    static_cast<long>(col_idx));
                                                return true;
                                          }
                                          const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> row_v
                                              = stan::math::to_vector(
                                                    stan::math::row(
                                                        b,
                                                        static_cast<std::size_t>(r + 1)));
                                          if (reinterpret_cast<
                                                  const Eigen::DenseStorage<
                                                      return_type_t<T1, T2>,
                                                      -1,
                                                      -1,
                                                      1,
                                                      0>&>(
                                                  row_v).nico_holds_an_operation()) {
                                                var_of_r = ::nico::auto_chunking::element_of_a_held_vector(
                                                    row_v,
                                                    col_idx);
                                          } else {
                                                var_of_r = row_v.coeff(col_idx);
                                          }
                                          return true;
                                    });
                                const Eigen::Map<const Eigen::Matrix<return_type_t<T1, T2>, -1, 1>> col_slice(
                                    gathered_column,
                                    n_rows);
                                const Eigen::Matrix<return_type_t<T1, T2>, -1, 1> col_out
                                    = a
                                          ? stan::math::minus(
                                                stan::math::log(col_slice))
                                          : stan::math::minus(
                                                stan::math::log1m(col_slice));
                                const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>&
                                    out_col_st = reinterpret_cast<
                                        const Eigen::DenseStorage<
                                            return_type_t<T1, T2>,
                                            -1,
                                            -1,
                                            1,
                                            0>&>(col_out);
                                if (!out_col_st.nico_holds_an_operation()) {
                                      all_held = false;
                                      break;
                                }
                                const std::uintptr_t op_handle = out_col_st.nico_operation();
                                ::nico::auto_chunking::operation_is_shared(op_handle);
                                ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
                                out_st.nico_hold_the_column(
                                    col_idx,
                                    op_handle);
                          }
                          if (all_held) {
                                return out;
                          }
                    }
              }
        }
      }
      return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
          ::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<
                      typename std::decay<T1>::type,
                      std::vector<int>>::value
                  && std::is_same<
                         return_type_t<T1, T2>,
                         stan::math::var_value<double>>::value
                  && (std::is_same<
                          typename std::decay<T2>::type,
                          Eigen::Matrix<return_type_t<T1, T2>, -1, 1>>::value
                      || std::is_same<
                             typename std::decay<T2>::type,
                             Eigen::Matrix<return_type_t<T1, T2>, 1, -1>>::value
                      || std::is_same<
                             typename std::decay<T2>::type,
                             std::vector<return_type_t<T1, T2>>>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(b.size());
      if (::nico::auto_chunking::more_than_one_chunk()
          && n > 0
          && static_cast<Eigen::Index>(a.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        auto run_vec
            = [&](const auto& bv) -> Eigen::Matrix<return_type_t<T1, T2>, -1, 1> {
          bool all_one = true;
          bool all_zero = true;
          for (Eigen::Index k = 0; k < n; k++) {
            if (a[static_cast<std::size_t>(k)] == 0) {
              all_one = false;
            } else {
              all_zero = false;
            }
          }
          if (all_one) {
            return stan::math::minus(stan::math::log(bv));
          }
          if (all_zero) {
            return stan::math::minus(stan::math::log1m(bv));
          }
          //// (the integers as two columns of numbers once, chunk by chunk, in the storage made once; then ONE call of
          ////  Stan's own expression on them, no pieces joined by append_row)
          double* const numbers_of_m = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          double* const numbers_of_om = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              const bool is1 = (a[static_cast<std::size_t>(k)] != 0);
              numbers_of_m[k] = is1 ? 1.0 : 0.0;
              numbers_of_om[k] = is1 ? 0.0 : 1.0;
            }
          });
          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> m(numbers_of_m, n);
          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> om(numbers_of_om, n);
          return stan::math::minus(
              stan::math::add(
                  stan::math::log(
                      stan::math::add(
                          stan::math::elt_multiply(
                              m,
                              bv),
                          om)),
                  stan::math::log1m(
                      stan::math::elt_multiply(
                          om,
                          bv))));
        };
        if constexpr (std::is_same<
                          typename std::decay<T2>::type,
                          Eigen::Matrix<return_type_t<T1, T2>, -1, 1>>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))
              || reinterpret_cast<
                     const Eigen::DenseStorage<return_type_t<T1, T2>, -1, -1, 1, 0>&>(b)
                     .nico_holds_an_operation()) {
            return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
                run_vec(b));
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T2>::type,
                                 Eigen::Matrix<return_type_t<T1, T2>, 1, -1>>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))
              || reinterpret_cast<
                     const Eigen::DenseStorage<return_type_t<T1, T2>, -1, 1, -1, 0>&>(b)
                     .nico_holds_an_operation()) {
            return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
                stan::math::transpose(
                    run_vec(
                        stan::math::to_vector(b))));
          }
        } else if constexpr (std::is_same<
                                 typename std::decay<T2>::type,
                                 std::vector<return_type_t<T1, T2>>>::value) {
          if (::nico::auto_chunking::is_a_held_op_array(b)
              || ::nico::auto_chunking::is_a_nuisance_array(b)) {
            return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
                stan::math::to_array_1d(
                    run_vec(
                        stan::math::to_vector(b))));
          }
        }
      }
    }
    return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
        ::nico::chunked_var::stans_own_body(nico_body_of_the_call));
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
