#ifndef STAN_MATH_PRIM_FUN_LMULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_LMULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct lmultiply_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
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
 * Return the first argument times the log of the second argument. The
 * result is 0 if both arguments are 0.  The funcgtion is defined by
 * `lmultiply(x, y) = x * log(y)` if `x` or `y` is non-zero and
 * `lmultiply(0, 0) = 0` otherwise.
 *
 * @tparam T1 type of the first argument
 * @tparam T2 type of the second argument
 * @param a first argument
 * @param b second argument
 * @return the first argument times the log of the second argument
 */
template <typename T1, typename T2, require_all_arithmetic_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> lmultiply(const T1 a, const T2 b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  using std::log;
  if (a == 0 && b == 0) {
    return 0;
  }
  return a * log(b);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply, false>(
          [](const auto&... nico_a) { return lmultiply(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmultiply(nico_a...); }(a, b));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("lmultiply", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the result of applying `lmultiply` to the arguments
 * elementwise, with broadcasting if one of the arguments is a scalar.
 * At least one of the arguments must be a container.
 *
 * @tparam T1 type of the first argument
 * @tparam T2 type of the second argument
 * @param a first argument
 * @param b second argument
 * @return result of applying `lmultiply` to the arguments
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_all_not_var_matrix_t<T1, T2>* = nullptr>
inline auto lmultiply(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF3: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return lmultiply(c, d); });
  } else {
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own lmultiply chunk by
  ////  chunk, NicoStan/auto_chunking_in_var/functions/lmultiply.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::lmultiply_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lmultiply",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(
      a, b, [&](const auto& c, const auto& d) { return lmultiply(c, d); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply, false>(
          [](const auto&... nico_a) { return lmultiply(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmultiply(nico_a...); }(a, b));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dmat_t = Eigen::Matrix<double, -1, -1>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using arr_t = std::vector<v_t>;
      using darr_t = std::vector<double>;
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
      constexpr bool has_var = std::is_same<v_t, stan::math::var_value<double>>::value && (std::is_same<d1_t, v_t>::value || std::is_same<d2_t, v_t>::value
                               || std::is_same<d1_t, rv_t>::value || std::is_same<d2_t, rv_t>::value
                               || std::is_same<d1_t, arr_t>::value || std::is_same<d2_t, arr_t>::value
                               || std::is_same<d1_t, mat_t>::value || std::is_same<d2_t, mat_t>::value);
      if constexpr (has_var) {
        if constexpr (rv1 && rv2) {
          if (a.size() == b.size() && a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) {
              return transpose(lmultiply(to_vector(a), to_vector(b)));
            } else if constexpr (std::is_same<d1_t, rv_t>::value) {
              vec_t res = lmultiply(to_vector(a), dvec_map_t(b.data(), b.size()));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            } else {
              vec_t res = lmultiply(dvec_map_t(a.data(), a.size()), to_vector(b));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (rv1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(a.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, rv_t>::value) {
              return transpose(lmultiply(to_vector(a), b));
            } else {
              vec_t res = lmultiply(dvec_map_t(a.data(), a.size()), b);
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
            }
          }
        } else if constexpr (s1 && rv2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(b.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            if constexpr (std::is_same<d2_t, rv_t>::value) {
              return transpose(lmultiply(a, to_vector(b)));
            } else {
              vec_t res = lmultiply(a, dvec_map_t(b.data(), b.size()));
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
                return to_array_1d(lmultiply(to_vector(a), to_vector(b)));
              }
            } else if constexpr (std::is_same<d1_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
                vec_t res = lmultiply(to_vector(a), dvec_map_t(b.data(), static_cast<Eigen::Index>(b.size())));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
              }
            } else {
              if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
                vec_t res = lmultiply(dvec_map_t(a.data(), static_cast<Eigen::Index>(a.size())), to_vector(b));
                if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
              }
            }
          }
        } else if constexpr (ar1 && s2) {
          if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(a.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
            if constexpr (std::is_same<d1_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a)) {
                return to_array_1d(lmultiply(to_vector(a), b));
              }
            } else {
              vec_t res = lmultiply(dvec_map_t(a.data(), static_cast<Eigen::Index>(a.size())), b);
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
            }
          }
        } else if constexpr (s1 && ar2) {
          if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(b.size()))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
            if constexpr (std::is_same<d2_t, arr_t>::value) {
              if (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b)) {
                return to_array_1d(lmultiply(a, to_vector(b)));
              }
            } else {
              vec_t res = lmultiply(a, dvec_map_t(b.data(), static_cast<Eigen::Index>(b.size())));
              if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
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
              auto get_col = [](const auto& m_in, const Eigen::Index j_in) {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return col(m_in, static_cast<size_t>(j_in + 1));
                } else {
                  return dvec_map_t(m_in.col(j_in).data(), m_in.rows());
                }
              };
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index j = 0; j < C; j++) {
                  vec_t col_j;
                if constexpr (m1 && m2) {
                  col_j = lmultiply(get_col(a, j), get_col(b, j));
                } else if constexpr (m1) {
                  col_j = lmultiply(get_col(a, j), b);
                } else {
                  col_j = lmultiply(a, get_col(b, j));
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
              mat_t a_wide, b_wide;
              auto prep_wide = [&](const auto& m_in, mat_t& buf) -> bool {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return true;
                } else if constexpr (std::is_same<std::decay_t<decltype(m_in)>, dmat_t>::value) {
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
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return to_vector(row(m_in, static_cast<size_t>(i_in + 1)));
                } else {
                  return to_vector(row(buf, static_cast<size_t>(i_in + 1)));
                }
              };
              if (prep_wide(a, a_wide) && prep_wide(b, b_wide)) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                  vec_t row_i;
                if constexpr (m1 && m2) {
                  row_i = lmultiply(get_row(a, a_wide, i), get_row(b, b_wide, i));
                } else if constexpr (m1) {
                  row_i = lmultiply(get_row(a, a_wide, i), b);
                } else {
                  row_i = lmultiply(a, get_row(b, b_wide, i));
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
        ncf::stop_if_stans_whole_body_would_run("lmultiply", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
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
          if (all_same) return lmultiply(static_cast<double>(a0), bv);
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
            }
          });
          return lmultiply(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n), bv);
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
          if (all_same) return lmultiply(av, static_cast<double>(b0));
          //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
          ////  function on them, no pieces joined by append_row)
          double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
          ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
            for (long k = first; k < first + rows; k++) {
              numbers_of_the_integers[k] = static_cast<double>(b[static_cast<std::size_t>(k)]);
            }
          });
          return lmultiply(av, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n));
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
