#ifndef STAN_MATH_PRIM_FUN_LOG_SUM_EXP_HPP
#define STAN_MATH_PRIM_FUN_LOG_SUM_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstring>
#include <stan/math/prim/fun/add.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#include <cmath>
#include <vector>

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
 * Calculates the log sum of exponentials without overflow.
 *
 * \f$\log (\exp(a) + \exp(b)) = m + \log(\exp(a-m) + \exp(b-m))\f$,
 *
 * where \f$m = max(a, b)\f$.
 *
   \f[
   \mbox{log\_sum\_exp}(x, y) =
   \begin{cases}
     \ln(\exp(x)+\exp(y)) & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log\_sum\_exp}(x, y)}{\partial x} =
   \begin{cases}
     \frac{\exp(x)}{\exp(x)+\exp(y)} & \mbox{if } -\infty\leq x, y \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log\_sum\_exp}(x, y)}{\partial y} =
   \begin{cases}
     \frac{\exp(y)}{\exp(x)+\exp(y)} & \mbox{if } -\infty\leq x, y \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T1 type of the first variable
 * @tparam T2 type of the second variable
 * @param a the first variable
 * @param b the second variable
 */
template <typename T1, typename T2, require_all_not_st_var<T1, T2>* = nullptr,
          require_all_stan_scalar_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> log_sum_exp(const T2& a, const T1& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  if (a == NEGATIVE_INFTY) {
    return b;
  }
  if (a == INFTY && b == INFTY) {
    return INFTY;
  }
  if (a > b) {
    return a + log1p_exp(b - a);
  }
  return b + log1p_exp(a - b);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp, false>(
          [](const auto&... nico_a) { return log_sum_exp(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_sum_exp(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the log of the sum of the exponentiated values of the specified
 * matrix of values.  The matrix may be a full matrix, a vector,
 * a row vector, or a container of these.
 *
 * The function is defined as follows to prevent overflow in exponential
 * calculations.
 *
 * \f$\log \sum_{n=1}^N \exp(x_n) = \max(x) + \log \sum_{n=1}^N \exp(x_n -
 * \max(x))\f$.
 *
 * @tparam T type of input vector or matrix
 * @param[in] x matrix of specified values
 * @return The log of the sum of the exponentiated vector values.
 */
template <typename T, require_container_st<std::is_arithmetic, T>* = nullptr>
inline auto log_sum_exp(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): a container of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_sum_exp", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return apply_vector_unary<T>::reduce(x, [&](const auto& v) {
    if (v.size() == 0) {
      return NEGATIVE_INFTY;
    }
    const auto& v_ref = to_ref(v);
    const double max = v_ref.maxCoeff();
    if (!std::isfinite(max)) {
      return max;
    }
    return max + std::log((v_ref.array() - max).exp().sum());
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp, false>(
          [](const auto&... nico_a) { return log_sum_exp(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_sum_exp(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the log_sum_exp function,
 * when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return log_sum_exp function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr>
inline auto log_sum_exp(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF1: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return log_sum_exp(c, d); });
  } else {
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4) b: apply_scalar_binary makes the whole result, so the larger operand's total is the count)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_sum_exp", std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                                       ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(
      a, b, [](const auto& c, const auto& d) { return log_sum_exp(c, d); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp, false>(
          [](const auto&... nico_a) { return log_sum_exp(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_sum_exp(nico_a...); }(a, b));
    } else {
      using v_t = return_type_t<T1, T2>;
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using dmat_t = Eigen::Matrix<double, -1, -1>;
      using darr_t = std::vector<double>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, drv_t>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, drv_t>::value;
      constexpr bool ar1 = std::is_same<d1_t, arr_t>::value || std::is_same<d1_t, darr_t>::value;
      constexpr bool ar2 = std::is_same<d2_t, arr_t>::value || std::is_same<d2_t, darr_t>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, dmat_t>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, dmat_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          if constexpr ((rv1 && rv2) || (rv1 && s2) || (s1 && rv2)) {
            const Eigen::Index sz = [&]() {
              if constexpr (rv1) return a.size();
              else return b.size();
            }();
            bool ok_sz = (sz > 0);
            if constexpr (rv1 && rv2) ok_sz = ok_sz && (a.size() == b.size());
            auto nico_is_rv_held = [](const auto& r_in) -> bool {
              if constexpr (std::is_same<std::decay_t<decltype(r_in)>, rv_t>::value) {
                return reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(r_in).nico_holds_an_operation();
              } else { return false; }
            };
            const bool nico_any_rv_held = nico_is_rv_held(a) || nico_is_rv_held(b);
            if (ok_sz && ::nico::auto_chunking::more_than_one_chunk()
                && (nico_any_rv_held
                    || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(sz)) && ::nico::auto_chunking::buffer_can_wait(sz)
                        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(sz))))) {
              auto as_col = [](const auto& x_in) {
                using tx_t = std::decay_t<decltype(x_in)>;
                if constexpr (std::is_same<tx_t, rv_t>::value) return to_vector(x_in);
                else if constexpr (std::is_same<tx_t, drv_t>::value) { const Eigen::Index _n = x_in.size(); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, x_in.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }
                else return x_in;
              };
              vec_t res = log_sum_exp(as_col(a), as_col(b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
                return nico_plain_of_the_call(transpose(res));
              }
            }
          } else if constexpr ((ar1 && ar2) || (ar1 && s2) || (s1 && ar2)) {
            const Eigen::Index sz = [&]() {
              if constexpr (ar1) return static_cast<Eigen::Index>(a.size());
              else return static_cast<Eigen::Index>(b.size());
            }();
            bool ok_sz = (sz > 0);
            if constexpr (ar1 && ar2) ok_sz = ok_sz && (a.size() == b.size());
            if (ok_sz && ::nico::auto_chunking::more_than_one_chunk()) {
              auto arr_held = [](const auto& x_in) -> bool {
                using tx_t = std::decay_t<decltype(x_in)>;
                if constexpr (std::is_same<tx_t, arr_t>::value) {
                  return ::nico::auto_chunking::is_a_held_op_array(x_in)
                         || ::nico::auto_chunking::is_a_nuisance_array(x_in);
                } else {
                  return true;
                }
              };
              if (arr_held(a) && arr_held(b)) {
                auto as_col = [](const auto& x_in) {
                  using tx_t = std::decay_t<decltype(x_in)>;
                  if constexpr (std::is_same<tx_t, arr_t>::value) return to_vector(x_in);
                  else if constexpr (std::is_same<tx_t, darr_t>::value) {
                    const Eigen::Index _n = static_cast<Eigen::Index>(x_in.size());
                    double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n);
                    std::memcpy(_b, x_in.data(), static_cast<std::size_t>(_n) * sizeof(double));
                    return dvec_map_t(_b, _n);
                  }
                  else return x_in;
                };
                vec_t res = log_sum_exp(as_col(a), as_col(b));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
                  return nico_plain_of_the_call(to_array_1d(res));
                }
              }
            }
          } else if constexpr ((m1 && m2) || (m1 && s2) || (s1 && m2)) {
            Eigen::Index R = 0;
            Eigen::Index C = 0;
            bool dims_ok = true;
            if constexpr (m1 && m2) {
              R = a.rows();
              C = a.cols();
              dims_ok = (R == b.rows() && C == b.cols());
            } else if constexpr (m1) {
              R = a.rows();
              C = a.cols();
            } else {
              R = b.rows();
              C = b.cols();
            }
            if (dims_ok && R > 0 && C > 0) {
              bool any_in_rows = false;
              if constexpr (std::is_same<d1_t, mat_t>::value) {
                any_in_rows = any_in_rows || reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
              }
              if constexpr (std::is_same<d2_t, mat_t>::value) {
                any_in_rows = any_in_rows || reinterpret_cast<const mat_st_t&>(b).nico_in_rows();
              }
              if (!any_in_rows
                  && ::nico::auto_chunking::buffer_can_wait(R)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
                auto get_col = [](const auto& m_in, const Eigen::Index j_in) {
                  using tm_t = std::decay_t<decltype(m_in)>;
                  if constexpr (std::is_same<tm_t, mat_t>::value) {
                    return col(m_in, static_cast<size_t>(j_in + 1));
                  } else if constexpr (std::is_same<tm_t, dmat_t>::value) {
                    return dvec_map_t(m_in.col(j_in).data(), m_in.rows());
                  } else {
                    return m_in;
                  }
                };
                if (true) {
                  mat_t out;
                  bool nico_out_init = false;
                  bool all_held = true;
                  for (Eigen::Index j = 0; j < C; j++) {
                  vec_t col_j = log_sum_exp(get_col(a, j), get_col(b, j));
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
                    return nico_plain_of_the_call(out);
                  }
                }
              }
          if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C))
                         || ([](const auto& x_in, const auto& y_in) -> bool {
                              bool h = false;
                              if constexpr (std::is_same<std::decay_t<decltype(x_in)>, mat_t>::value) {
                                const auto& st = reinterpret_cast<const mat_st_t&>(x_in);
                                h = h || st.nico_in_rows();
                              }
                              if constexpr (std::is_same<std::decay_t<decltype(y_in)>, mat_t>::value) {
                                const auto& st = reinterpret_cast<const mat_st_t&>(y_in);
                                h = h || st.nico_in_rows();
                              }
                              return h;
                            })(a, b))
                         && ::nico::auto_chunking::buffer_can_wait(C)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
                mat_t a_wide, b_wide;
                auto prep_wide = [&](const auto& m_in, mat_t& buf) -> bool {
                  using tm_t = std::decay_t<decltype(m_in)>;
                  if constexpr (std::is_same<tm_t, mat_t>::value) {
                    return true;
                  } else if constexpr (std::is_same<tm_t, dmat_t>::value) {
                    if (C > R
                        && ::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C)) {
                      buf = add(buf, m_in);
                      return reinterpret_cast<const mat_st_t&>(buf).nico_in_rows();
                    }
                    return false;
                  } else {
                    return true;
                  }
                };
                auto get_row = [](const auto& m_in, const mat_t& buf, const Eigen::Index i_in) {
                  using tm_t = std::decay_t<decltype(m_in)>;
                  if constexpr (std::is_same<tm_t, mat_t>::value) {
                    return to_vector(row(m_in, static_cast<size_t>(i_in + 1)));
                  } else if constexpr (std::is_same<tm_t, dmat_t>::value) {
                    return to_vector(row(buf, static_cast<size_t>(i_in + 1)));
                  } else {
                    return m_in;
                  }
                };
                if (prep_wide(a, a_wide) && prep_wide(b, b_wide)) {
                  mat_t out;
                  bool nico_out_init = false;
                  bool all_held = true;
                  for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i = log_sum_exp(get_row(a, a_wide, i), get_row(b, b_wide, i));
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
                    return nico_plain_of_the_call(out);
                  }
                }
              }
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_sum_exp", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(b)));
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
          if (all_same) return log_sum_exp(static_cast<double>(a0), bv);
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
            }
          });
          return log_sum_exp(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n), bv);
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
          if (all_same) return log_sum_exp(av, static_cast<double>(b0));
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(b[static_cast<std::size_t>(k)]);
            }
          });
          return log_sum_exp(av, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n));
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
