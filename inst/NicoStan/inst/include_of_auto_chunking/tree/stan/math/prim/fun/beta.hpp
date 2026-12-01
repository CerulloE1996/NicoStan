#ifndef STAN_MATH_PRIM_FUN_BETA_HPP
#define STAN_MATH_PRIM_FUN_BETA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <algorithm>
namespace nico {
namespace chunked_functions {
struct beta_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <stan/math/prim/fun/add.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>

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
 * Return the beta function applied to the specified
 * arguments.
 *
 * The beta function is defined for \f$a > 0\f$ and \f$b > 0\f$ by
 *
 * \f$\mbox{B}(a, b) = \frac{\Gamma(a) \Gamma(b)}{\Gamma(a+b)}\f$.
 *
   \f[
   \mbox{beta}(\alpha, \beta) =
   \begin{cases}
     \int_0^1 u^{\alpha - 1} (1 - u)^{\beta - 1} \, du & \mbox{if } \alpha,
 \beta>0 \\[6pt] \textrm{NaN} & \mbox{if } \alpha = \textrm{NaN or } \beta =
 \textrm{NaN} \end{cases} \f]

   \f[
   \frac{\partial\, \mbox{beta}(\alpha, \beta)}{\partial \alpha} =
   \begin{cases}
     \left(\psi(\alpha)-\psi(\alpha+\beta)\right)*\mbox{beta}(\alpha, \beta)
      & \mbox{if } \alpha, \beta>0 \\[6pt]
     \textrm{NaN} & \mbox{if } \alpha = \textrm{NaN or } \beta = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{beta}(\alpha, \beta)}{\partial \beta} =
   \begin{cases}
     \left(\psi(\beta)-\psi(\alpha+\beta)\right)*\mbox{beta}(\alpha, \beta)
      & \mbox{if } \alpha, \beta>0 \\[6pt]
     \textrm{NaN} & \mbox{if } \alpha = \textrm{NaN or } \beta = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T1 type of first value
 * @tparam T2 type of second value
 * @param a First value
 * @param b Second value
 * @return Beta function applied to the two values.
 */
template <typename T1, typename T2, require_all_arithmetic_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> beta(const T1 a, const T2 b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  using std::exp;
  return exp(lgamma(a) + lgamma(b) - lgamma(a + b));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta, false>(
          [](const auto&... nico_a) { return beta(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the beta function, when
 * the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return Beta function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_all_not_var_matrix_t<T1, T2>* = nullptr>
inline auto beta(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF2: numbers alone, no var: stock's own lazy expression, nothing made, as multiply_log ML_UAF1)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return beta(c, d); });
  } else {
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own beta chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/beta.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::beta_run_by_chunks, ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "beta", std::max(::nico::chunked_functions::elements_of_an_operand(a),
                       ::nico::chunked_functions::elements_of_an_operand(b)));
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_binary(
      a, b, [](const auto& c, const auto& d) { return beta(c, d); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_beta, false>(
          [](const auto&... nico_a) { return beta(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return beta(nico_a...); }(a, b));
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
        if constexpr ((cv1 && cv2) || (cv1 && s2) || (s1 && cv2)) {
          Eigen::Index sz = 0;
          bool ok = true;
          if constexpr (cv1 && cv2) { sz = a.size(); ok = (sz == b.size()); }
          else if constexpr (cv1) { sz = a.size(); }
          else { sz = b.size(); }
          auto nico_is_vec_held = [](const auto& v_in) -> bool {
            if constexpr (std::is_same<std::decay_t<decltype(v_in)>, vec_t>::value) {
              return reinterpret_cast<const col_st_t&>(v_in).nico_holds_an_operation();
            } else { return false; }
          };
          const bool nico_any_vec_held = nico_is_vec_held(a) || nico_is_vec_held(b);
          if (ok && sz > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(sz)) || nico_any_vec_held) && ::nico::auto_chunking::buffer_can_wait(sz)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(sz))) {
            vec_t res = exp(lbeta(a, b));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return res;
          }
        } else if constexpr (rv1 && rv2) {
          if (a.size() == b.size() && a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) {
              return transpose(exp(lbeta(to_vector(a), to_vector(b))));
            } else if constexpr (std::is_same<d1_t, rv_t>::value) {
              vec_t res = exp(lbeta(to_vector(a), dvec_map_t(b.data(), b.size())));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            } else {
              vec_t res = exp(lbeta(dvec_map_t(a.data(), a.size()), to_vector(b)));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (rv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, rv_t>::value) {
              return transpose(exp(lbeta(to_vector(a), b)));
            } else {
              vec_t res = exp(lbeta(dvec_map_t(a.data(), a.size()), b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (s1 && rv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            if constexpr (std::is_same<d2_t, rv_t>::value) {
              return transpose(exp(lbeta(a, to_vector(b))));
            } else {
              vec_t res = exp(lbeta(a, dvec_map_t(b.data(), b.size())));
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
                return to_array_1d(exp(lbeta(to_vector(a), to_vector(b))));
              }
            } else if constexpr (std::is_same<d1_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
                vec_t res = exp(lbeta(to_vector(a), dvec_map_t(b.data(), static_cast<Eigen::Index>(b.size()))));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
              }
            } else {
              if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
                vec_t res = exp(lbeta(dvec_map_t(a.data(), static_cast<Eigen::Index>(a.size())), to_vector(b)));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
              }
            }
          }
        } else if constexpr (ar1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(a.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
                return to_array_1d(exp(lbeta(to_vector(a), b)));
              }
            } else {
              vec_t res = exp(lbeta(dvec_map_t(a.data(), static_cast<Eigen::Index>(a.size())), b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
            }
          }
        } else if constexpr (s1 && ar2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(b.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            if constexpr (std::is_same<d2_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
                return to_array_1d(exp(lbeta(a, to_vector(b))));
              }
            } else {
              vec_t res = exp(lbeta(a, dvec_map_t(b.data(), static_cast<Eigen::Index>(b.size()))));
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
                  col_j = exp(lbeta(col(a, static_cast<size_t>(j + 1)), col(b, static_cast<size_t>(j + 1))));
                } else if constexpr (m1) {
                  col_j = exp(lbeta(col(a, static_cast<size_t>(j + 1)), b));
                } else {
                  col_j = exp(lbeta(a, col(b, static_cast<size_t>(j + 1))));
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
                  row_i = exp(lbeta(get_row(a, a_wbuf, i), get_row(b, b_wbuf, i)));
                } else if constexpr (m1) {
                  row_i = exp(lbeta(get_row(a, a_wbuf, i), b));
                } else {
                  row_i = exp(lbeta(a, get_row(b, b_wbuf, i)));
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
          if (all_same) return beta(static_cast<double>(a0), bv);
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
            }
          });
          return beta(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n), bv);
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
          if (all_same) return beta(av, static_cast<double>(b0));
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(b[static_cast<std::size_t>(k)]);
            }
          });
          return beta(av, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n));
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
