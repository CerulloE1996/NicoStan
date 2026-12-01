#ifndef STAN_MATH_PRIM_FUN_LDEXP_HPP
#define STAN_MATH_PRIM_FUN_LDEXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <algorithm>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct ldexp_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * Returns the product of a (the significand) and
 * 2 to power b (the exponent).
 *
 * @tparam T1 scalar type of significand
 * @param[in] a the significand
 * @param[in] b an integer that is the exponent
 * @return product of a times 2 to the power b
 */
template <typename T1, require_arithmetic_t<T1>* = nullptr>
inline double ldexp(T1 a, int b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif
  using std::ldexp;
  return ldexp(a, b);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ldexp>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ldexp, false>(
          [](const auto&... nico_a) { return ldexp(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ldexp(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the ldexp function,
 * when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return ldexp function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T1, T2>* = nullptr>
inline auto ldexp(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF3: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return ldexp(c, d); });
  } else {
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks, the int as one int: Stan's own
  ////  ldexp chunk by chunk, NicoStan/auto_chunking_in_var/functions/ldexp.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::ldexp_run_by_chunks, ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "ldexp", std::max(::nico::chunked_functions::elements_of_an_operand(a),
                        ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(
      a, b, [&](const auto& c, const auto& d) { return ldexp(c, d); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ldexp>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ldexp, false>(
          [](const auto&... nico_a) { return ldexp(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ldexp(nico_a...); }(a, b));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && std::is_integral<d2_t>::value) {
        const double scale = std::ldexp(1.0, static_cast<int>(b));
        if (std::isfinite(scale) && scale > 0.0) {
          if constexpr (std::is_same<d1_t, vec_t>::value) {
            const bool nico_a_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(a).nico_holds_an_operation();
            if (a.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.size())) || nico_a_held) && ::nico::auto_chunking::buffer_can_wait(a.size())
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
              return multiply(a, scale);
            }
          } else if constexpr (std::is_same<d1_t, rv_t>::value) {
            const bool nico_a_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(a).nico_holds_an_operation();
            if (a.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a.size())) || nico_a_held) && ::nico::auto_chunking::buffer_can_wait(a.size())
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))) {
              return transpose(multiply(to_vector(a), scale));
            }
          } else if constexpr (std::is_same<d1_t, arr_t>::value) {
            if (a.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(a.size()))
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(a.size()))
                && (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a))) {
              return to_array_1d(multiply(to_vector(a), scale));
            }
          } else if constexpr (std::is_same<d1_t, mat_t>::value) {
            using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
            using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
            const Eigen::Index R = a.rows();
            const Eigen::Index C = a.cols();
            const auto& nico_ast = reinterpret_cast<const mat_st_t&>(a);
            const bool nico_a_in_cols = nico_ast.nico_in_columns();
            const bool nico_a_in_rows = nico_ast.nico_in_rows();
            if (R > 0 && C > 0 && !nico_a_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_a_in_cols) && ::nico::auto_chunking::buffer_can_wait(R)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index j = 0; j < C; j++) {
                vec_t col_j = multiply(col(a, static_cast<size_t>(j + 1)), scale);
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
            if (R > 0 && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_a_in_rows) && ::nico::auto_chunking::buffer_can_wait(C)
                       && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                vec_t row_i = multiply(to_vector(row(a, static_cast<size_t>(i + 1))), scale);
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
    if constexpr (std::is_same<d2_t, std::vector<int>>::value
                  && std::is_same<v_t, stan::math::var_value<double>>::value
                  && (std::is_same<d1_t, vec_t>::value || std::is_same<d1_t, rv_t>::value
                      || std::is_same<d1_t, arr_t>::value)) {
      const Eigen::Index n = static_cast<Eigen::Index>(a.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(b.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        bool all_same = true, all_ok = true;
        const int b0 = b[0];
        for (Eigen::Index k = 0; k < n; k++) {
          const int bk = b[static_cast<std::size_t>(k)];
          if (bk != b0) all_same = false;
          const double sc = std::ldexp(1.0, bk);
          if (!std::isfinite(sc) || !(sc > 0.0)) { all_ok = false; break; }
        }
        if (all_ok) {
          auto run_vec = [&](const vec_t& av) -> vec_t {
            if (all_same) return multiply(av, std::ldexp(1.0, b0));
            //// (the integers as numbers once, chunk by chunk, in the storage made once; then ONE call of Stan's own
            ////  function on them, no pieces joined by append_row)
            double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
            ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
              for (long k = first; k < first + rows; k++) {
                numbers_of_the_integers[k] = std::ldexp(1.0, b[static_cast<std::size_t>(k)]);
              }
            });
            return elt_multiply(av, Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n));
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
    }
    return nico_plain_fb(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
