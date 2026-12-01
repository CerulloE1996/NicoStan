#ifndef STAN_MATH_PRIM_FUN_OWENS_T_HPP
#define STAN_MATH_PRIM_FUN_OWENS_T_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#include <boost/math/special_functions/owens_t.hpp>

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
 * Return the result of applying Owen's T function to the
 * specified arguments.
 *
 * Used to compute the cumulative density function for the skew normal
 * distribution.
 *
   \f[
   \mbox{owens\_t}(h, a) =
   \begin{cases}
     \mbox{owens\_t}(h, a) & \mbox{if } -\infty\leq h, a \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } h = \textrm{NaN or } a = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{owens\_t}(h, a)}{\partial h} =
   \begin{cases}
     \frac{\partial\, \mbox{owens\_t}(h, a)}{\partial h} & \mbox{if }
 -\infty\leq h, a\leq \infty \\[6pt] \textrm{NaN} & \mbox{if } h = \textrm{NaN
 or } a = \textrm{NaN} \end{cases} \f]

   \f[
   \frac{\partial\, \mbox{owens\_t}(h, a)}{\partial a} =
   \begin{cases}
     \frac{\partial\, \mbox{owens\_t}(h, a)}{\partial a} & \mbox{if }
 -\infty\leq h, a\leq \infty \\[6pt] \textrm{NaN} & \mbox{if } h = \textrm{NaN
 or } a = \textrm{NaN} \end{cases} \f]

   \f[
   \mbox{owens\_t}(h, a) = \frac{1}{2\pi} \int_0^a
 \frac{\exp(-\frac{1}{2}h^2(1+x^2))}{1+x^2}dx \f]

   \f[
   \frac{\partial \, \mbox{owens\_t}(h, a)}{\partial h} =
 -\frac{1}{2\sqrt{2\pi}} \operatorname{erf}\left(\frac{ha}{\sqrt{2}}\right)
   \exp\left(-\frac{h^2}{2}\right)
   \f]

   \f[
   \frac{\partial \, \mbox{owens\_t}(h, a)}{\partial a} =
 \frac{\exp\left(-\frac{1}{2}h^2(1+a^2)\right)}{2\pi (1+a^2)} \f]
 *
 * @param h First argument
 * @param a Second argument
 * @return Owen's T function applied to the arguments.
 */
inline double owens_t(double h, double a) { return boost::math::owens_t(h, a); }

/**
 * Enables the vectorized application of the owens_t
 * function, when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return owens_t function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_all_not_var_and_matrix_types<T1, T2>* = nullptr>
inline auto owens_t(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF1: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return owens_t(c, d); });
  } else {
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took a container of vars: Stan's own whole body never runs above min(50, chunk_size) elements)
  if constexpr (is_var<return_type_t<T1, T2>>::value) {
    const long nico_elements_of_a = ::nico::chunked_functions::elements_of_an_operand(a);
    const long nico_elements_of_b = ::nico::chunked_functions::elements_of_an_operand(b);
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "owens_t", nico_elements_of_a > nico_elements_of_b ? nico_elements_of_a : nico_elements_of_b);
  }
#endif
  return apply_scalar_binary(
      a, b, [](const auto& c, const auto& d) { return owens_t(c, d); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_owens_t, false>(
          [](const auto&... nico_a) { return owens_t(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return owens_t(nico_a...); }(a, b));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool a1 = std::is_same<d1_t, arr_t>::value || std::is_same<d1_t, std::vector<double>>::value;
      constexpr bool a2 = std::is_same<d2_t, arr_t>::value || std::is_same<d2_t, std::vector<double>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if constexpr (rv1 && rv2) {
          if (a.size() == b.size() && a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = owens_t(to_vector(a), to_vector(b));
            else if constexpr (std::is_same<d1_t, rv_t>::value) res = owens_t(to_vector(a), dvec_map_t(b.data(), b.size()));
            else res = owens_t(dvec_map_t(a.data(), a.size()), to_vector(b));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (rv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, rv_t>::value) res = owens_t(to_vector(a), b);
            else res = owens_t(dvec_map_t(a.data(), a.size()), b);
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (s1 && rv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            vec_t res;
            if constexpr (std::is_same<d2_t, rv_t>::value) res = owens_t(a, to_vector(b));
            else res = owens_t(a, dvec_map_t(b.data(), b.size()));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (a1 && a2) {
          const Eigen::Index N = static_cast<Eigen::Index>(a.size());
          if (a.size() == b.size() && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            bool ok1 = true, ok2 = true;
            if constexpr (std::is_same<d1_t, arr_t>::value) ok1 = ::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a);
            if constexpr (std::is_same<d2_t, arr_t>::value) ok2 = ::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b);
            if (ok1 && ok2) {
              vec_t res;
              if constexpr (std::is_same<d1_t, arr_t>::value && std::is_same<d2_t, arr_t>::value) res = owens_t(to_vector(a), to_vector(b));
              else if constexpr (std::is_same<d1_t, arr_t>::value) res = owens_t(to_vector(a), dvec_map_t(b.data(), N));
              else res = owens_t(dvec_map_t(a.data(), N), to_vector(b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
            }
          }
        } else if constexpr (a1 && s2) {
          const Eigen::Index N = static_cast<Eigen::Index>(a.size());
          bool ok1 = true;
          if constexpr (std::is_same<d1_t, arr_t>::value) ok1 = ::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a);
          if (ok1 && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, arr_t>::value) res = owens_t(to_vector(a), b);
            else res = owens_t(dvec_map_t(a.data(), N), b);
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
          }
        } else if constexpr (s1 && a2) {
          const Eigen::Index N = static_cast<Eigen::Index>(b.size());
          bool ok2 = true;
          if constexpr (std::is_same<d2_t, arr_t>::value) ok2 = ::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b);
          if (ok2 && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            vec_t res;
            if constexpr (std::is_same<d2_t, arr_t>::value) res = owens_t(a, to_vector(b));
            else res = owens_t(a, dvec_map_t(b.data(), N));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
          }
        } else if constexpr (m1 && (m2 || s2)) {
          const Eigen::Index R = a.rows();
          const Eigen::Index C = a.cols();
          bool dims_ok = true;
          if constexpr (m2) dims_ok = (b.rows() == R && b.cols() == C);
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
          if (dims_ok && R > 0 && C > 0 && !nico_any_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_mat_held) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index j = 0; j < C; j++) {
                vec_t col_j;
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return col(a, static_cast<size_t>(j + 1));
                else return dvec_map_t(a.data() + j * R, R);
              };
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return col(b, static_cast<size_t>(j + 1));
                  else return dvec_map_t(b.data() + j * R, R);
                };
                col_j = owens_t(get_c1(), get_c2());
              } else {
                col_j = owens_t(get_c1(), b);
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
          if (dims_ok && R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            bool w_ok = true;
            if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(a).nico_in_rows();
            if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(b).nico_in_rows();
            if (w_ok) {
              auto prep_wide = [&](const auto& m_in, mat_t& buf) {
                if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                  buf = add(buf, m_in);
                }
              };
              mat_t a_wbuf, b_wbuf;
              prep_wide(a, a_wbuf);
              if constexpr (m2) prep_wide(b, b_wbuf);
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i;
                auto get_r1 = [&]() {
                  if constexpr (std::is_same<d1_t, mat_t>::value) return to_vector(row(a, static_cast<size_t>(i + 1)));
                  else return to_vector(row(a_wbuf, static_cast<size_t>(i + 1)));
                };
                if constexpr (m2) {
                  auto get_r2 = [&]() {
                    if constexpr (std::is_same<d2_t, mat_t>::value) return to_vector(row(b, static_cast<size_t>(i + 1)));
                    else return to_vector(row(b_wbuf, static_cast<size_t>(i + 1)));
                  };
                  row_i = owens_t(get_r1(), get_r2());
                } else {
                  row_i = owens_t(get_r1(), b);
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
        } else if constexpr (s1 && m2) {
          const Eigen::Index R = b.rows();
          const Eigen::Index C = b.cols();
          const auto& nico_bst = reinterpret_cast<const mat_st_t&>(b);
          const bool nico_b_in_cols = nico_bst.nico_in_columns();
          const bool nico_b_in_rows = nico_bst.nico_in_rows();
          if (R > 0 && C > 0 && !nico_b_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_b_in_cols) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index j = 0; j < C; j++) {
                vec_t col_j;
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return col(b, static_cast<size_t>(j + 1));
                else return dvec_map_t(b.data() + j * R, R);
              };
              col_j = owens_t(a, get_c2());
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
          if (R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            bool w_ok = true;
            if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(b).nico_in_rows();
            if (w_ok) {
              mat_t b_wbuf;
              if constexpr (!std::is_same<d2_t, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(b_wbuf, v_t(0.0), R, C);
                b_wbuf = add(b_wbuf, b);
              }
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i;
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return to_vector(row(b, static_cast<size_t>(i + 1)));
                  else return to_vector(row(b_wbuf, static_cast<size_t>(i + 1)));
                };
                row_i = owens_t(a, get_r2());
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
    using v_t = return_type_t<T1, T2>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                  && (std::is_same<d1_t, std::vector<int>>::value
                      || std::is_same<d2_t, std::vector<int>>::value)) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using arr_t = std::vector<v_t>;
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using ret_t = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
      constexpr bool iv1 = std::is_same<d1_t, std::vector<int>>::value;
      constexpr bool iv2 = std::is_same<d2_t, std::vector<int>>::value;
      constexpr bool v1 = std::is_same<d1_t, vec_t>::value || std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, arr_t>::value;
      constexpr bool v2 = std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, arr_t>::value;
      if constexpr ((iv1 && v2) || (v1 && iv2)) {
        auto nico_tile_iv = [&](const std::vector<int>& iv, const auto& vx, const bool iv_first) -> vec_t {
          const Eigen::Index N = static_cast<Eigen::Index>(iv.size());
          if (N <= 0 || static_cast<Eigen::Index>(vx.size()) != N
              || !::nico::auto_chunking::more_than_one_chunk()
              || !::nico::auto_chunking::buffer_can_wait(N)
              || !::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            return vec_t();
          }
          vec_t v_col;
          if constexpr (std::is_same<std::decay_t<decltype(vx)>, vec_t>::value) {
            v_col = vx;
          } else if constexpr (std::is_same<std::decay_t<decltype(vx)>, rv_t>::value) {
            v_col = to_vector(vx);
          } else {
            if (!(::nico::auto_chunking::is_a_held_op_array(vx) || ::nico::auto_chunking::is_a_nuisance_array(vx))) return vec_t();
            v_col = to_vector(vx);
          }
          if (!reinterpret_cast<const col_st_t&>(v_col).nico_holds_an_operation()) return vec_t();
          bool all_eq = true;
          const int v0 = iv[0];
          for (Eigen::Index i = 1; i < N; i++) {
            if (iv[static_cast<std::size_t>(i)] != v0) { all_eq = false; break; }
          }
          if (all_eq) {
            vec_t r = iv_first ? owens_t(static_cast<double>(v0), v_col) : owens_t(v_col, static_cast<double>(v0));
            if (reinterpret_cast<const col_st_t&>(r).nico_holds_an_operation()) return r;
            return vec_t();
          }
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(N));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(N), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(iv[static_cast<std::size_t>(k)]);
            }
          });
          const Eigen::Map<const dvec_t> numbers_of_iv(numbers_of_the_integers, N);
          vec_t acc = iv_first ? owens_t(numbers_of_iv, v_col) : owens_t(v_col, numbers_of_iv);
          if (reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation()) return acc;
          return vec_t();
        };
        vec_t res;
        if constexpr (iv1) res = nico_tile_iv(a, b, true);
        else res = nico_tile_iv(b, a, false);
        if (res.size() > 0 && reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
          if constexpr (std::is_same<ret_t, arr_t>::value) return to_array_1d(res);
          else if constexpr (std::is_same<ret_t, rv_t>::value) return transpose(res);
          else return res;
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
