#ifndef STAN_MATH_PRIM_FUN_LMGAMMA_HPP
#define STAN_MATH_PRIM_FUN_LMGAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct lmgamma_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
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
 * Return the natural logarithm of the multivariate gamma function
 * with the specified dimensions and argument.
 *
 * <p>The multivariate gamma function \f$\Gamma_k(x)\f$ for
 * dimensionality \f$k\f$ and argument \f$x\f$ is defined by
 *
 * <p>\f$\Gamma_k(x) = \pi^{k(k-1)/4} \, \prod_{j=1}^k \Gamma(x + (1 - j)/2)\f$,
 *
 * where \f$\Gamma()\f$ is the gamma function.
 *
   \f[
   \mbox{lmgamma}(n, x) =
   \begin{cases}
     \textrm{error} & \mbox{if } x\in \{\dots, -3, -2, -1, 0\}\\
     \ln\Gamma_n(x) & \mbox{if } x\not\in \{\dots, -3, -2, -1, 0\}\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{lmgamma}(n, x)}{\partial x} =
   \begin{cases}
     \textrm{error} & \mbox{if } x\in \{\dots, -3, -2, -1, 0\}\\
     \frac{\partial\, \ln\Gamma_n(x)}{\partial x} & \mbox{if } x\not\in \{\dots,
 -3, -2, -1, 0\}\\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN} \end{cases}
   \f]

   \f[
   \ln\Gamma_n(x) = \pi^{n(n-1)/4} \, \prod_{j=1}^n \Gamma(x + (1 - j)/2)
   \f]

   \f[
   \frac{\partial \, \ln\Gamma_n(x)}{\partial x} = \sum_{j=1}^n \Psi(x + (1 - j)
 / 2) \f]
 *
 * @tparam T type of scalar
 * @param k Number of dimensions.
 * @param x Function argument.
 * @return Natural log of the multivariate gamma function.
 */
template <typename T, require_arithmetic_t<T>* = nullptr>
inline return_type_t<T> lmgamma(int k, T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T> {
#endif
  return_type_t<T> result = k * (k - 1) * LOG_PI_OVER_FOUR;

  return result + sum(lgamma(x + (1 - Eigen::Array<double, -1, 1>::LinSpaced(k, 1, k)) / 2));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(k), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmgamma>(k, x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmgamma, false>(
          [](const auto&... nico_a) { return lmgamma(nico_a...); }, k, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(k), decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmgamma(nico_a...); }(k, x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the natural log of the multivariate
 * gamma function, when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return Natural log of the multivariate gamma function applied to the two
 * inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr>
inline auto lmgamma(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF1: pure-constant container call returns Stock's lazy Eigen expression directly, zero heap temp, zero UAF)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [](const auto& c, const auto& d) { return lmgamma(c, d); });
  } else {
  //// (a pair with a column of more than min(49, chunk_size) rows, read by chunks, the int as one int: Stan's own
  ////  lmgamma chunk by chunk, NicoStan/auto_chunking_in_var/functions/lmgamma.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::lmgamma_run_by_chunks, ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_binary(
      a, b, [&](const auto& c, const auto& d) { return lmgamma(c, d); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmgamma>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmgamma, false>(
          [](const auto&... nico_a) { return lmgamma(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmgamma(nico_a...); }(a, b));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && std::is_integral<d1_t>::value) {
        const int k = static_cast<int>(a);
        if (k > 0 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(k))) {
          const double c_const = static_cast<double>(k) * static_cast<double>(k - 1) * LOG_PI_OVER_FOUR;
          auto eval_vec = [&](const vec_t& xv) -> vec_t {
            vec_t acc = add(lgamma(xv), c_const);
            for (int j = 2; j <= k; j++) {
              acc = add(acc, lgamma(add(xv, (1.0 - static_cast<double>(j)) * 0.5)));
            }
            return acc;
          };
          if constexpr (std::is_same<d2_t, vec_t>::value) {
            const bool nico_b_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(b).nico_holds_an_operation();
            if (b.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.size())) || nico_b_held) && ::nico::auto_chunking::buffer_can_wait(b.size())
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
              return eval_vec(b);
            }
          } else if constexpr (std::is_same<d2_t, rv_t>::value) {
            const bool nico_b_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation();
            if (b.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.size())) || nico_b_held) && ::nico::auto_chunking::buffer_can_wait(b.size())
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))) {
              return transpose(eval_vec(to_vector(b)));
            }
          } else if constexpr (std::is_same<d2_t, arr_t>::value) {
            if (b.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(b.size()))
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.size()))
                && (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b))) {
              return to_array_1d(eval_vec(to_vector(b)));
            }
          } else if constexpr (std::is_same<d2_t, mat_t>::value) {
            using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
            using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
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
                vec_t col_j = eval_vec(col(b, static_cast<size_t>(j + 1)));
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
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < R; i++) {
                vec_t row_i = eval_vec(to_vector(row(b, static_cast<size_t>(i + 1))));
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
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lmgamma", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(b)));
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
          return nico_plain_fb(lmgamma(a0, b));
        }
        if (::nico::auto_chunking::buffer_can_wait(n)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          auto run_vec = [&](const vec_t& bv) -> vec_t {
            vec_t z_seed = rep_vector(v_t(0.0), static_cast<int>(n));
            if (!reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
              return vec_t();
            }
            vec_t acc = z_seed;
            //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
            for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < n; pos += nico_piece) {
              const Eigen::Index blk = (n - pos < nico_piece) ? (n - pos) : nico_piece;
              Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
              ::nico::chunked_var::stans_own_body([&]() -> bool {
                for (Eigen::Index k = 0; k < blk; k++) {
                  const v_t bk = ::nico::auto_chunking::element_of_a_held_vector(bv, pos + k);
                  tile.coeffRef(k) = lmgamma(a[static_cast<std::size_t>(pos + k)], bk);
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
