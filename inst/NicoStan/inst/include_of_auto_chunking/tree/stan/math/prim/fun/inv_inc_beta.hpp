#ifndef STAN_MATH_PRIM_FUN_INV_INC_BETA_HPP
#define STAN_MATH_PRIM_FUN_INV_INC_BETA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_inc_beta_declared.hpp>
#include <algorithm>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/boost_policy.hpp>
#include <boost/math/special_functions/beta.hpp>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
namespace stan {
namespace math {

/**
 * The inverse of the normalized incomplete beta function of a, b, with
 * probability p.
 *
 * Used to compute the inverse cumulative density function for the beta
 * distribution.
 *
 * @param a Shape parameter a >= 0; a and b can't both be 0
 * @param b Shape parameter b >= 0
 * @param p Random variate. 0 <= p <= 1
 * @throws if constraints are violated or if any argument is NaN
 * @return The inverse of the normalized incomplete beta function.
 */
inline double inv_inc_beta(double a, double b, double p) {
  check_not_nan("inv_inc_beta", "a", a);
  check_not_nan("inv_inc_beta", "b", b);
  check_not_nan("inv_inc_beta", "p", p);
  check_positive("inv_inc_beta", "a", a);
  check_positive("inv_inc_beta", "b", b);
  check_bounded("inv_inc_beta", "p", p, 0, 1);
  return boost::math::ibeta_inv(a, b, p, boost_policy_t<>());
}

/**
 * Enables the vectorized application of the inv_inc_beta function, when
 *  any arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @tparam T3 type of third input
 * @param a First input
 * @param b Second input
 * @param c Third input
 * @return Inverse of the incomplete Beta function applied to the three inputs.
 */
template <typename T1, typename T2, typename T3,
          require_any_container_t<T1, T2, T3>* = nullptr>
inline auto inv_inc_beta(const T1& a, const T2& b, const T3& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF3: pure-constant 3-arg container call returns Stock's lazy apply_scalar_ternary directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2, T3>::value) {
    return apply_scalar_ternary([](const auto& d, const auto& e, const auto& f) { return inv_inc_beta(d, e, f); }, a, b, c);
  } else {
  //// (columns of more than min(50, chunk_size) rows, read by chunks: Stan's own inv_inc_beta chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/inv_inc_beta.hpp)
  if constexpr (::nico::chunked_functions::is_an_inv_inc_beta_run_by_chunks<T1, T2, T3>()) {
    if (::nico::chunked_functions::inv_inc_beta_runs_by_chunks(a, b, c)) {
      return ::nico::chunked_functions::inv_inc_beta_by_chunks<
          ::nico::chunked_functions::result_of_an_inv_inc_beta_t<T1, T2, T3>>(a, b, c);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  if constexpr (!is_constant_all<T1, T2, T3>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "inv_inc_beta", std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                 std::max(::nico::chunked_functions::elements_of_an_operand(b),
                                          ::nico::chunked_functions::elements_of_an_operand(c))));
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_inc_beta",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           std::max(::nico::chunked_functions::elements_of_an_operand(b),
                                                                                    ::nico::chunked_functions::elements_of_an_operand(c))));
#endif
  return apply_scalar_ternary(
      [](const auto& d, const auto& e, const auto& f) {
        return inv_inc_beta(d, e, f);
      },
      a, b, c);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b), decltype(c)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T3>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_inc_beta>(a, b, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_inc_beta, false>(
          [](const auto&... nico_a) {
            auto nico_as_map = [](const auto& u) -> decltype(auto) {
              using u_t = std::decay_t<decltype(u)>;
              if constexpr (is_eigen<u_t>::value && !std::is_same<u_t, plain_type_t<u_t>>::value) {
                return Eigen::Map<const plain_type_t<u_t>>(u.data(), u.rows(), u.cols());
              } else {
                return (u);
              }
            };
            return inv_inc_beta(nico_as_map(nico_a)...);
          }, a, b, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_inc_beta(nico_a...); }(a, b, c));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using d3_t = std::decay_t<T3>;
      using v_t = return_type_t<T1, T2, T3>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      constexpr bool s3 = std::is_same<d3_t, v_t>::value || std::is_arithmetic<d3_t>::value;
      //// (cut DM4: stanc's data row, Eigen::Map<Eigen::Matrix<double, 1, -1>>, as the plain one; read by as_v1d's .data())
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value
                           || std::is_same<d1_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value
                           || std::is_same<d2_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool rv3 = std::is_same<d3_t, rv_t>::value || std::is_same<d3_t, Eigen::Matrix<double, 1, -1>>::value
                           || std::is_same<d3_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      constexpr bool a1 = std::is_same<d1_t, arr_t>::value || std::is_same<d1_t, std::vector<double>>::value;
      constexpr bool a2 = std::is_same<d2_t, arr_t>::value || std::is_same<d2_t, std::vector<double>>::value;
      constexpr bool a3 = std::is_same<d3_t, arr_t>::value || std::is_same<d3_t, std::vector<double>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m3 = std::is_same<d3_t, mat_t>::value || std::is_same<d3_t, Eigen::Matrix<double, -1, -1>>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        auto as_v1d = [&](const auto& u, const Eigen::Index R) -> decltype(auto) {
          using u_t = std::decay_t<decltype(u)>;
          if constexpr (std::is_arithmetic<u_t>::value || std::is_same<u_t, v_t>::value) return (u);
          else if constexpr (std::is_same<u_t, rv_t>::value || std::is_same<u_t, arr_t>::value) return to_vector(u);
          else return dvec_map_t(u.data(), R);
        };
        if constexpr ((rv1 || s1) && (rv2 || s2) && (rv3 || s3) && (rv1 || rv2 || rv3)) {
          Eigen::Index R = -1;
          bool ok = true;
          if constexpr (rv1) R = a.size();
          if constexpr (rv2) { if (R < 0) R = b.size(); else if (b.size() != R) ok = false; }
          if constexpr (rv3) { if (R < 0) R = c.size(); else if (c.size() != R) ok = false; }
          if (ok && R > 0 && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            vec_t res = inv_inc_beta(as_v1d(a, R), as_v1d(b, R), as_v1d(c, R));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr ((a1 || s1) && (a2 || s2) && (a3 || s3) && (a1 || a2 || a3)) {
          Eigen::Index R = -1;
          bool ok = true;
          auto arr_ready = [](const auto& u) -> bool {
            if constexpr (std::is_same<std::decay_t<decltype(u)>, arr_t>::value) {
              return ::nico::auto_chunking::is_a_held_op_array(u) || ::nico::auto_chunking::is_a_nuisance_array(u);
            } else {
              return true;
            }
          };
          if constexpr (a1) { R = static_cast<Eigen::Index>(a.size()); ok = ok && arr_ready(a); }
          if constexpr (a2) { if (R < 0) R = static_cast<Eigen::Index>(b.size()); else if (static_cast<Eigen::Index>(b.size()) != R) ok = false; ok = ok && arr_ready(b); }
          if constexpr (a3) { if (R < 0) R = static_cast<Eigen::Index>(c.size()); else if (static_cast<Eigen::Index>(c.size()) != R) ok = false; ok = ok && arr_ready(c); }
          if (ok && R > 0 && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            vec_t res = inv_inc_beta(as_v1d(a, R), as_v1d(b, R), as_v1d(c, R));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
          }
        } else if constexpr ((m1 || s1) && (m2 || s2) && (m3 || s3) && (m1 || m2 || m3)) {
          Eigen::Index R = -1, C = -1;
          bool ok = true;
          if constexpr (m1) { R = a.rows(); C = a.cols(); }
          if constexpr (m2) { if (R < 0) { R = b.rows(); C = b.cols(); } else if (b.rows() != R || b.cols() != C) ok = false; }
          if constexpr (m3) { if (R < 0) { R = c.rows(); C = c.cols(); } else if (c.rows() != R || c.cols() != C) ok = false; }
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
          const bool nico_any_in_rows = nico_is_mat_rows(a) || nico_is_mat_rows(b) || nico_is_mat_rows(c);
          const bool nico_any_mat_held = nico_is_mat_held(a) || nico_is_mat_held(b) || nico_is_mat_held(c);
          if (ok && R > 0 && C > 0 && !nico_any_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_mat_held) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            auto get_col = [&](const auto& u, const Eigen::Index j) -> decltype(auto) {
              using u_t = std::decay_t<decltype(u)>;
              if constexpr (std::is_arithmetic<u_t>::value || std::is_same<u_t, v_t>::value) return (u);
              else if constexpr (std::is_same<u_t, mat_t>::value) return col(u, static_cast<size_t>(j + 1));
              else return dvec_map_t(u.data() + j * R, R);
            };
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index j = 0; j < C; j++) {
              vec_t col_j = inv_inc_beta(get_col(a, j), get_col(b, j), get_col(c, j));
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
          if (ok && R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            bool w_ok = true;
            if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
            if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(b).nico_in_rows();
            if constexpr (std::is_same<d3_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(c).nico_in_rows();
            if (w_ok) {
              auto prep_wide = [&](const auto& m_in, mat_t& buf) {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, Eigen::Matrix<double, -1, -1>>::value) {
                  (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                  buf = add(buf, m_in);
                }
              };
              mat_t a_wbuf, b_wbuf, c_wbuf;
              prep_wide(a, a_wbuf);
              prep_wide(b, b_wbuf);
              prep_wide(c, c_wbuf);
              auto get_row = [&](const auto& u, const mat_t& buf, const Eigen::Index i) -> decltype(auto) {
                using u_t = std::decay_t<decltype(u)>;
                if constexpr (std::is_arithmetic<u_t>::value || std::is_same<u_t, v_t>::value) return (u);
                else if constexpr (std::is_same<u_t, mat_t>::value) return to_vector(row(u, static_cast<size_t>(i + 1)));
                else return to_vector(row(buf, static_cast<size_t>(i + 1)));
              };
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                vec_t row_i = inv_inc_beta(get_row(a, a_wbuf, i), get_row(b, b_wbuf, i), get_row(c, c_wbuf, i));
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
    auto nico_plain_fb = [&]() {
      return ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>(
          ::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    };
    using d1_t = std::decay_t<T1>;
    using d2_t = std::decay_t<T2>;
    using d3_t = std::decay_t<T3>;
    using v_t = return_type_t<T1, T2, T3>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                  && (std::is_same<d1_t, std::vector<int>>::value
                      || std::is_same<d2_t, std::vector<int>>::value
                      || std::is_same<d3_t, std::vector<int>>::value)) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using arr_t = std::vector<v_t>;
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using ret_t = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
      auto is_1d_ok = [](const auto& u) -> bool {
        using u_t = std::decay_t<decltype(u)>;
        return std::is_arithmetic<u_t>::value || std::is_same<u_t, v_t>::value
            || std::is_same<u_t, std::vector<int>>::value
            || std::is_same<u_t, std::vector<double>>::value
            || std::is_same<u_t, arr_t>::value
            || std::is_same<u_t, vec_t>::value
            || std::is_same<u_t, rv_t>::value
            || std::is_same<u_t, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<u_t, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<u_t, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<u_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      };
      if constexpr ((std::is_same<ret_t, arr_t>::value || std::is_same<ret_t, vec_t>::value || std::is_same<ret_t, rv_t>::value)) {
        if (is_1d_ok(a) && is_1d_ok(b) && is_1d_ok(c) && ::nico::auto_chunking::more_than_one_chunk()) {
          Eigen::Index N = -1;
          bool ok = true;
          auto check_len = [&](const auto& u) {
            using u_t = std::decay_t<decltype(u)>;
            if constexpr (!std::is_arithmetic<u_t>::value && !std::is_same<u_t, v_t>::value) {
              const Eigen::Index sz = static_cast<Eigen::Index>(u.size());
              if (N < 0) N = sz;
              else if (sz != N) ok = false;
              if constexpr (std::is_same<u_t, arr_t>::value) {
                if (!(::nico::auto_chunking::is_a_held_op_array(u) || ::nico::auto_chunking::is_a_nuisance_array(u))) ok = false;
              }
            }
          };
          check_len(a); check_len(b); check_len(c);
          if (ok && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            auto to_col_if_var = [&](const auto& u, vec_t& dst) -> bool {
              using u_t = std::decay_t<decltype(u)>;
              if constexpr (std::is_same<u_t, vec_t>::value) {
                dst = u;
                return reinterpret_cast<const col_st_t&>(dst).nico_holds_an_operation();
              } else if constexpr (std::is_same<u_t, rv_t>::value || std::is_same<u_t, arr_t>::value) {
                dst = to_vector(u);
                return reinterpret_cast<const col_st_t&>(dst).nico_holds_an_operation();
              } else {
                return true;
              }
            };
            vec_t va, vb, vc;
            if (to_col_if_var(a, va) && to_col_if_var(b, vb) && to_col_if_var(c, vc)) {
              //// (each argument whole: an integer array as numbers once, chunk by chunk, in the storage made once, numbers
              ////  as a Map of their own data, vars as they are; then ONE call of Stan's own function, no pieces joined by
              ////  append_row)
              auto whole_arg = [&](const auto& u, const vec_t& vu) -> decltype(auto) {
                using u_t = std::decay_t<decltype(u)>;
                if constexpr (std::is_arithmetic<u_t>::value || std::is_same<u_t, v_t>::value) {
                  return (u);
                } else if constexpr (std::is_same<u_t, std::vector<int>>::value) {
                  double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(N));
                  ::nico::auto_chunking::for_each_chunk(static_cast<long>(N), [&](const long first, const long rows) {
                    for (long k = first; k < first + rows; k++) {
                      numbers_of_the_integers[k] = static_cast<double>(u[static_cast<std::size_t>(k)]);
                    }
                  });
                  return Eigen::Map<const dvec_t>(numbers_of_the_integers, N);
                } else if constexpr (std::is_same<u_t, std::vector<double>>::value
                                      || std::is_same<u_t, Eigen::Matrix<double, -1, 1>>::value
                                      || std::is_same<u_t, Eigen::Matrix<double, 1, -1>>::value
                                      || std::is_same<u_t, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                                      || std::is_same<u_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
                  return Eigen::Map<const dvec_t>(u.data(), N);
                } else {
                  return (vu);
                }
              };
              vec_t acc = inv_inc_beta(whole_arg(a, va), whole_arg(b, vb), whole_arg(c, vc));
              if (reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation()) {
                if constexpr (std::is_same<ret_t, arr_t>::value) return to_array_1d(acc);
                else if constexpr (std::is_same<ret_t, rv_t>::value) return transpose(acc);
                else return acc;
              }
            }
          }
        }
      }
    }
    return nico_plain_fb();
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
