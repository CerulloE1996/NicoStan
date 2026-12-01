#ifndef STAN_MATH_PRIM_FUN_MODIFIED_BESSEL_FIRST_KIND_HPP
#define STAN_MATH_PRIM_FUN_MODIFIED_BESSEL_FIRST_KIND_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct modified_bessel_first_kind_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#include <boost/math/special_functions/bessel.hpp>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
namespace stan {
namespace math {

/**
 *
   \f[
   \mbox{modified\_bessel\_first\_kind}(v, z) =
   \begin{cases}
     I_v(z) & \mbox{if } -\infty\leq z \leq \infty \\[6pt]
     \textrm{error} & \mbox{if } z = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{modified\_bessel\_first\_kind}(v, z)}{\partial z} =
   \begin{cases}
     \frac{\partial\, I_v(z)}{\partial z} & \mbox{if } -\infty\leq z\leq \infty
 \\[6pt] \textrm{error} & \mbox{if } z = \textrm{NaN} \end{cases} \f]

   \f[
     {I_v}(z) = \left(\frac{1}{2}z\right)^v\sum_{k=0}^\infty
 \frac{\left(\frac{1}{4}z^2\right)^k}{k!\Gamma(v+k+1)} \f]

   \f[
   \frac{\partial \, I_v(z)}{\partial z} = I_{v-1}(z)-\frac{v}{z}I_v(z)
   \f]
 *
 */
template <typename T2, require_arithmetic_t<T2>* = nullptr>
inline T2 modified_bessel_first_kind(int v, const T2 z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T2 {
#endif
  check_not_nan("modified_bessel_first_kind", "z", z);

  return boost::math::cyl_bessel_i(v, z);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_modified_bessel_first_kind>(v, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_modified_bessel_first_kind, false>(
          [](const auto&... nico_a) { return modified_bessel_first_kind(nico_a...); }, v, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return modified_bessel_first_kind(nico_a...); }(v, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * This function exists because when z is of type integer,
 * cyl_bessel_i(v, z) returns an integer. This
 * results in overflow when the function value is large.
 */
inline double modified_bessel_first_kind(int v, int z) {
  check_not_nan("modified_bessel_first_kind", "z", z);

  return boost::math::cyl_bessel_i(v, static_cast<double>(z));
}

/**
 * Enables the vectorized application of the modified_bessel_first_kind
 * function, when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return modified_bessel_first_kind function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr>
inline auto modified_bessel_first_kind(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF2: numbers alone, no var: stock's own lazy expression, nothing made, as multiply_log ML_UAF1)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) { return modified_bessel_first_kind(c, d); });
  } else {
  //// (a pair with a column of min(49, chunk_size) rows or more, read by chunks, the int as one int: Stan's own
  ////  modified_bessel_first_kind chunk by chunk, NicoStan/auto_chunking_in_var/functions/modified_bessel_first_kind.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::modified_bessel_first_kind_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) {
    return modified_bessel_first_kind(c, d);
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_modified_bessel_first_kind>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_modified_bessel_first_kind, false>(
          [](const auto&... nico_a) { return modified_bessel_first_kind(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return modified_bessel_first_kind(nico_a...); }(a, b));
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
            if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = modified_bessel_first_kind(to_vector(a), to_vector(b));
            else if constexpr (std::is_same<d1_t, rv_t>::value) res = modified_bessel_first_kind(to_vector(a), dvec_map_t(b.data(), b.size()));
            else res = modified_bessel_first_kind(dvec_map_t(a.data(), a.size()), to_vector(b));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (rv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            vec_t res;
            if constexpr (std::is_same<d1_t, rv_t>::value) res = modified_bessel_first_kind(to_vector(a), b);
            else res = modified_bessel_first_kind(dvec_map_t(a.data(), a.size()), b);
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
          }
        } else if constexpr (s1 && rv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            vec_t res;
            if constexpr (std::is_same<d2_t, rv_t>::value) res = modified_bessel_first_kind(a, to_vector(b));
            else res = modified_bessel_first_kind(a, dvec_map_t(b.data(), b.size()));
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
              if constexpr (std::is_same<d1_t, arr_t>::value && std::is_same<d2_t, arr_t>::value) res = modified_bessel_first_kind(to_vector(a), to_vector(b));
              else if constexpr (std::is_same<d1_t, arr_t>::value) res = modified_bessel_first_kind(to_vector(a), dvec_map_t(b.data(), N));
              else res = modified_bessel_first_kind(dvec_map_t(a.data(), N), to_vector(b));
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
            if constexpr (std::is_same<d1_t, arr_t>::value) res = modified_bessel_first_kind(to_vector(a), b);
            else res = modified_bessel_first_kind(dvec_map_t(a.data(), N), b);
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
          }
        } else if constexpr (s1 && a2) {
          const Eigen::Index N = static_cast<Eigen::Index>(b.size());
          bool ok2 = true;
          if constexpr (std::is_same<d2_t, arr_t>::value) ok2 = ::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b);
          if (ok2 && N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
            vec_t res;
            if constexpr (std::is_same<d2_t, arr_t>::value) res = modified_bessel_first_kind(a, to_vector(b));
            else res = modified_bessel_first_kind(a, dvec_map_t(b.data(), N));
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
                col_j = modified_bessel_first_kind(get_c1(), get_c2());
              } else {
                col_j = modified_bessel_first_kind(get_c1(), b);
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
                  row_i = modified_bessel_first_kind(get_r1(), get_r2());
                } else {
                  row_i = modified_bessel_first_kind(get_r1(), b);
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
              col_j = modified_bessel_first_kind(a, get_c2());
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
                row_i = modified_bessel_first_kind(a, get_r2());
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
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("modified_bessel_first_kind", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(b)));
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
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    if constexpr (std::is_same<d1_t, std::vector<int>>::value
                  && std::is_same<v_t, stan::math::var_value<double>>::value
                  && (std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, rv_t>::value
                      || std::is_same<d2_t, arr_t>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(a.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(b.size()) == n) {
        bool all_same = true;
        const int a0 = a[0];
        for (Eigen::Index k = 1; k < n; k++) {
          if (a[static_cast<std::size_t>(k)] != a0) { all_same = false; break; }
        }
        if (all_same) {
          return nico_plain_fb(modified_bessel_first_kind(a0, b));
        }
        if (::nico::auto_chunking::buffer_can_wait(n)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          auto run_vec = [&](const vec_t& bv) -> vec_t {
            vec_t z_seed = rep_vector(v_t(0.0), static_cast<int>(n));
            if (!reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
              return vec_t();
            }
            vec_t acc = z_seed;
            //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena;
            ////  HV1 b: the call unqualified, so argument-dependent lookup finds the rev overload at instantiation)
            for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < n; pos += nico_piece) {
              const Eigen::Index blk = (n - pos < nico_piece) ? (n - pos) : nico_piece;
              Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
              ::nico::chunked_var::stans_own_body([&]() -> bool {
                for (Eigen::Index k = 0; k < blk; k++) {
                  const v_t bk = ::nico::auto_chunking::element_of_a_held_vector(bv, pos + k);
                  tile.coeffRef(k) = modified_bessel_first_kind(a[static_cast<std::size_t>(pos + k)], bk);
                }
                return true;
              });
              acc = stan::math::append_row(
                  acc,
                  tile);
            }
            return tail(acc, static_cast<int>(n));
          };
          if constexpr (std::is_same<d2_t, vec_t>::value) {
            if (reinterpret_cast<const col_st_t&>(b).nico_holds_an_operation()) {
              vec_t res = run_vec(b);
              if (res.size() == n) return nico_plain_fb(res);
            }
          } else if constexpr (std::is_same<d2_t, rv_t>::value) {
            if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation()) {
              vec_t res = run_vec(to_vector(b));
              if (res.size() == n) return nico_plain_fb(transpose(res));
            }
          } else if constexpr (std::is_same<d2_t, arr_t>::value) {
            if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
              vec_t res = run_vec(to_vector(b));
              if (res.size() == n) return nico_plain_fb(to_array_1d(res));
            }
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
