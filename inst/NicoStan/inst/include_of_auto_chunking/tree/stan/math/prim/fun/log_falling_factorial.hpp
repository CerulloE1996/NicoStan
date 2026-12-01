#ifndef STAN_MATH_PRIM_FUN_LOG_FALLING_FACTORIAL_HPP
#define STAN_MATH_PRIM_FUN_LOG_FALLING_FACTORIAL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log_falling_factorial_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
namespace stan {
namespace math {

/**
 *
 * Return the natural log of the falling factorial of the
 * specified arguments.
 *
   \f[
   \mbox{log\_falling\_factorial}(x, n) =
   \begin{cases}
     \textrm{error} & \mbox{if } x \leq 0\\
     \ln (x)_n & \mbox{if } x > 0 \textrm{ and } -\infty \leq n \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } n = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log\_falling\_factorial}(x, n)}{\partial x} =
   \begin{cases}
     \textrm{error} & \mbox{if } x \leq 0\\
     \Psi(x) & \mbox{if } x > 0 \textrm{ and } -\infty \leq n \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } n = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log\_falling\_factorial}(x, n)}{\partial n} =
   \begin{cases}
     \textrm{error} & \mbox{if } x \leq 0\\
     -\Psi(n) & \mbox{if } x > 0 \textrm{ and } -\infty \leq n \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } n = \textrm{NaN}
   \end{cases}
   \f]

 * @tparam T1 type of first argument
 * @tparam T2 type of second argument
 * @param[in] x First argument
 * @param[in] n Second argument
 * @return log of falling factorial of arguments
 * @throw std::domain_error if the first argument is not
 * positive
 */
template <typename T1, typename T2, require_all_arithmetic_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> log_falling_factorial(const T1 x, const T2 n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  if (is_any_nan(x, n)) {
    return NOT_A_NUMBER;
  }
  static constexpr const char* function = "log_falling_factorial";
  check_positive(function, "first argument", x);
  return lgamma(x + 1) - lgamma(x - n + 1);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_falling_factorial>(x, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_falling_factorial, false>(
          [](const auto&... nico_a) { return log_falling_factorial(nico_a...); }, x, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_falling_factorial(nico_a...); }(x, n));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the log_falling_factorial function,
 * when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return log_falling_factorial function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr>
inline auto log_falling_factorial(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF3: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return log_falling_factorial(c, d); });
  } else {
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own log_falling_factorial
  ////  chunk by chunk, NicoStan/auto_chunking_in_var/functions/log_falling_factorial.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::log_falling_factorial_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_falling_factorial",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) {
    return log_falling_factorial(c, d);
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_falling_factorial>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_falling_factorial, false>(
          [](const auto&... nico_a) { return log_falling_factorial(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_falling_factorial(nico_a...); }(a, b));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dmat_t = Eigen::Matrix<double, -1, -1>;
      using arr_t = std::vector<v_t>;
      using darr_t = std::vector<double>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      constexpr bool cv1 = std::is_same<d1_t, vec_t>::value || std::is_same<d1_t, dvec_t>::value;
      constexpr bool cv2 = std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, dvec_t>::value;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, drv_t>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, drv_t>::value;
      constexpr bool ar1 = std::is_same<d1_t, arr_t>::value || std::is_same<d1_t, darr_t>::value;
      constexpr bool ar2 = std::is_same<d2_t, arr_t>::value || std::is_same<d2_t, darr_t>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, dmat_t>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, dmat_t>::value;
      constexpr bool has_var = std::is_same<d1_t, v_t>::value || std::is_same<d2_t, v_t>::value
                               || std::is_same<d1_t, vec_t>::value || std::is_same<d2_t, vec_t>::value
                               || std::is_same<d1_t, rv_t>::value || std::is_same<d2_t, rv_t>::value
                               || std::is_same<d1_t, arr_t>::value || std::is_same<d2_t, arr_t>::value
                               || std::is_same<d1_t, mat_t>::value || std::is_same<d2_t, mat_t>::value;
      if constexpr (has_var) {
        if constexpr (cv1 && cv2) {
          if (a.size() == b.size() && a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            const double min_a = value_of(min(a));
            if (!std::isnan(min_a) && min_a > 0.0) {
              vec_t res = subtract(lgamma(add(a, 1.0)), lgamma(add(subtract(a, b), 1.0)));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return res;
            }
          }
        } else if constexpr (cv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            const double min_a = value_of(min(a));
            if (!std::isnan(min_a) && min_a > 0.0) {
              vec_t res = subtract(lgamma(add(a, 1.0)), lgamma(add(subtract(a, b), 1.0)));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return res;
            }
          }
        } else if constexpr (s1 && cv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            const double av = value_of(a);
            if (!std::isnan(av) && av > 0.0) {
              vec_t res = subtract(lgamma(a + 1.0), lgamma(add(subtract(a, b), 1.0)));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return res;
            }
          }
        } else if constexpr (rv1 && rv2) {
          if (a.size() == b.size() && a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) {
              return transpose(log_falling_factorial(to_vector(a), to_vector(b)));
            } else if constexpr (std::is_same<d1_t, rv_t>::value) {
              vec_t res = log_falling_factorial(to_vector(a), dvec_map_t(b.data(), b.size()));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            } else {
              vec_t res = log_falling_factorial(dvec_map_t(a.data(), a.size()), to_vector(b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (rv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, rv_t>::value) {
              return transpose(log_falling_factorial(to_vector(a), b));
            } else {
              vec_t res = log_falling_factorial(dvec_map_t(a.data(), a.size()), b);
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (s1 && rv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            if constexpr (std::is_same<d2_t, rv_t>::value) {
              return transpose(log_falling_factorial(a, to_vector(b)));
            } else {
              vec_t res = log_falling_factorial(a, dvec_map_t(b.data(), b.size()));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (ar1 && ar2) {
          if (a.size() == b.size() && a.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(a.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, arr_t>::value && std::is_same<d2_t, arr_t>::value) {
              if ((::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a))
                  && (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b))) {
                return to_array_1d(log_falling_factorial(to_vector(a), to_vector(b)));
              }
            } else if constexpr (std::is_same<d1_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
                vec_t res = log_falling_factorial(to_vector(a), dvec_map_t(b.data(), static_cast<Eigen::Index>(b.size())));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
              }
            } else {
              if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
                vec_t res = log_falling_factorial(dvec_map_t(a.data(), static_cast<Eigen::Index>(a.size())), to_vector(b));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
              }
            }
          }
        } else if constexpr (ar1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(a.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
                return to_array_1d(log_falling_factorial(to_vector(a), b));
              }
            } else {
              vec_t res = log_falling_factorial(dvec_map_t(a.data(), static_cast<Eigen::Index>(a.size())), b);
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
            }
          }
        } else if constexpr (s1 && ar2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(b.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            if constexpr (std::is_same<d2_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
                return to_array_1d(log_falling_factorial(a, to_vector(b)));
              }
            } else {
              vec_t res = log_falling_factorial(a, dvec_map_t(b.data(), static_cast<Eigen::Index>(b.size())));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
            }
          }
        } else if constexpr ((m1 && m2) || (m1 && s2) || (s1 && m2)) {
          Eigen::Index R = 0;
          Eigen::Index C = 0;
          bool dims_ok = true;
          if constexpr (m1 && m2) { R = a.rows(); C = a.cols(); dims_ok = (R == b.rows() && C == b.cols()); }
          else if constexpr (m1) { R = a.rows(); C = a.cols(); }
          else { R = b.rows(); C = b.cols(); }
          if (dims_ok && R > 0 && C > 0) {
            auto nico_is_mat_held = [](const auto& m_in) -> bool {
              if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                const auto& st = reinterpret_cast<const mat_st_t&>(m_in);
                return st.nico_in_columns();
              } else { return false; }
            };
            auto nico_is_mat_rows = [](const auto& m_in) -> bool {
            if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
              return reinterpret_cast<const mat_st_t&>(m_in).nico_in_rows();
            } else { return false; }
          };
          const bool nico_any_in_rows = nico_is_mat_rows(a) || nico_is_mat_rows(b);
          const bool nico_any_mat_held = nico_is_mat_held(a) || nico_is_mat_held(b);
            if (!nico_any_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_mat_held) && ::nico::auto_chunking::buffer_can_wait(R)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index j = 0; j < C; j++) {
                  vec_t col_j;
                if constexpr (m1 && m2) {
                  col_j = log_falling_factorial(col(a, static_cast<size_t>(j + 1)), col(b, static_cast<size_t>(j + 1)));
                } else if constexpr (m1) {
                  col_j = log_falling_factorial(col(a, static_cast<size_t>(j + 1)), b);
                } else {
                  col_j = log_falling_factorial(a, col(b, static_cast<size_t>(j + 1)));
                }
                  if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                    all_held = false;
                    break;
                  }
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  if (!nico_out_init) {
                    out_st.nico_wait(R, C);
                    nico_out_init = true;
                  }
                  const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_column(j, h);
                }
                if (all_held && nico_out_init) {
                  return out;
                }
              }
            }
          if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_in_rows) && ::nico::auto_chunking::buffer_can_wait(C)
                       && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
              auto prep_wide = [&](const auto& m_in, mat_t& buf) {
                if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                  buf = add(buf, m_in);
                }
              };
              auto get_row = [&](const auto& m_in, const mat_t& buf, const Eigen::Index i_in) {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return to_vector(row(m_in, static_cast<size_t>(i_in + 1)));
                } else {
                  return to_vector(row(buf, static_cast<size_t>(i_in + 1)));
                }
              };
              mat_t a_wbuf, b_wbuf;
              if constexpr (m1) prep_wide(a, a_wbuf);
              if constexpr (m2) prep_wide(b, b_wbuf);
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i;
                if constexpr (m1 && m2) {
                  row_i = log_falling_factorial(get_row(a, a_wbuf, i), get_row(b, b_wbuf, i));
                } else if constexpr (m1) {
                  row_i = log_falling_factorial(get_row(a, a_wbuf, i), b);
                } else {
                  row_i = log_falling_factorial(a, get_row(b, b_wbuf, i));
                }
                  if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                    all_held = false;
                    break;
                  }
                  auto& out_st = reinterpret_cast<mat_st_t&>(out);
                  if (!nico_out_init) {
                    out_st.nico_wait_in_rows(R, C);
                    nico_out_init = true;
                  }
                  const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_i).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(h);
                  ::nico::auto_chunking::a_vector_holds_the_operation(h);
                  out_st.nico_hold_the_row(i, h);
                }
                if (all_held && nico_out_init) {
                  return out;
                }
              }
            }
          }
        }
      }
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("log_falling_factorial", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    using nico_plain_fb = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    using d1_t = std::decay_t<T1>;
    using d2_t = std::decay_t<T2>;
    using v_t = return_type_t<T1, T2>;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using rv_t = Eigen::Matrix<v_t, 1, -1>;
    using arr_t = std::vector<v_t>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                  && std::is_same<d1_t, std::vector<int>>::value
                  && (std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, rv_t>::value
                      || std::is_same<d2_t, arr_t>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(b.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(a.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        auto run_vec = [&](const vec_t& bv) -> vec_t {
          bool all_same = true;
          const int a0 = a[0];
          for (Eigen::Index k = 1; k < n; k++) {
            if (a[static_cast<std::size_t>(k)] != a0) { all_same = false; break; }
          }
          if (all_same) return log_falling_factorial(static_cast<double>(a0), bv);
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
            }
          });
          return log_falling_factorial(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n), bv);
        };
        if constexpr (std::is_same<d2_t, vec_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(b).nico_holds_an_operation()) {
            return nico_plain_fb(run_vec(b));
          }
        } else if constexpr (std::is_same<d2_t, rv_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation()) {
            return nico_plain_fb(transpose(run_vec(to_vector(b))));
          }
        } else if constexpr (std::is_same<d2_t, arr_t>::value) {
          if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
            return nico_plain_fb(to_array_1d(run_vec(to_vector(b))));
          }
        }
      }
    } else if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                         && std::is_same<d2_t, std::vector<int>>::value
                         && (std::is_same<d1_t, vec_t>::value || std::is_same<d1_t, rv_t>::value
                             || std::is_same<d1_t, arr_t>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(a.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(b.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        auto run_vec = [&](const vec_t& av) -> vec_t {
          bool all_same = true;
          const int b0 = b[0];
          for (Eigen::Index k = 1; k < n; k++) {
            if (b[static_cast<std::size_t>(k)] != b0) { all_same = false; break; }
          }
          if (all_same) return log_falling_factorial(av, static_cast<double>(b0));
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(b[static_cast<std::size_t>(k)]);
            }
          });
          return log_falling_factorial(av, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n));
        };
        if constexpr (std::is_same<d1_t, vec_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(a).nico_holds_an_operation()) {
            return nico_plain_fb(run_vec(a));
          }
        } else if constexpr (std::is_same<d1_t, rv_t>::value) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(a).nico_holds_an_operation()) {
            return nico_plain_fb(transpose(run_vec(to_vector(a))));
          }
        } else if constexpr (std::is_same<d1_t, arr_t>::value) {
          if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
            return nico_plain_fb(to_array_1d(run_vec(to_vector(a))));
          }
        }
      }
    }
    return nico_plain_fb(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
