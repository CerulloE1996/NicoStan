#ifndef STAN_MATH_REV_FUN_POW_HPP
#define STAN_MATH_REV_FUN_POW_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct pow_run_by_chunks;
//// (the functions Stan's own special exponents go to, each run by chunks in its own file)
struct sqrt_run_by_chunks;
struct square_run_by_chunks;
struct inv_square_run_by_chunks;
struct inv_run_by_chunks;
struct inv_sqrt_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/inv.hpp>
#include <stan/math/rev/fun/inv_sqrt.hpp>
#include <stan/math/rev/fun/inv_square.hpp>
#include <stan/math/rev/fun/is_nan.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/prim/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/copysign.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/isnan.hpp>
#include <stan/math/prim/fun/is_nan.hpp>
#include <stan/math/prim/fun/pow.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#endif

#include <cmath>
#include <complex>
#include <type_traits>

namespace stan {
namespace math {

/**
 * Return the base raised to the power of the exponent (cmath).
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial x} \mbox{pow}(x, y) = y x^{y-1}\f$, and
 *
 * \f$\frac{\partial}{\partial y} \mbox{pow}(x, y) = x^y \ \log x\f$.
 *
 *
   \f[
   \mbox{pow}(x, y) =
   \begin{cases}
     x^y & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{pow}(x, y)}{\partial x} =
   \begin{cases}
     yx^{y-1} & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{pow}(x, y)}{\partial y} =
   \begin{cases}
     x^y\ln x & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam Scal1 Either a `var`, `arithmetic`, or `complex` type with an inner
 `var` or `arithmetic` type.
 * @tparam Scal2 Either a `var`, `arithmetic`, or `complex` type with an inner
 `var` or `arithmetic` type.
 * @param base Base variable.
 * @param exponent Exponent variable.
 * @return Base raised to the exponent.
 */
template <typename Scal1, typename Scal2,
          require_any_var_t<base_type_t<Scal1>, base_type_t<Scal2>>* = nullptr,
          require_all_stan_scalar_t<Scal1, Scal2>* = nullptr>
inline auto pow(const Scal1& base, const Scal2& exponent) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr ((std::is_same<std::decay_t<Scal1>, stan::math::var>::value
                 || std::is_same<std::decay_t<Scal2>, stan::math::var>::value)
                && !is_complex<Scal1>::value && !is_complex<Scal2>::value) {
    //// (cut PW1: stock's six special exponents of a number exponent come first, stock rev/fun/pow.hpp :81-94, each its
    ////  own call with its own record, so a recorded pow is never taken where stock takes sqrt, the base itself,
    ////  square, inv_square, inv or inv_sqrt)
    if constexpr (is_constant<Scal2>::value) {
      if (exponent == 0.5) {
        return sqrt(base);
      } else if (exponent == 1.0) {
        return base;
      } else if (exponent == 2.0) {
        return square(base);
      } else if (exponent == -2.0) {
        return inv_square(base);
      } else if (exponent == -1.0) {
        return inv(base);
      } else if (exponent == -0.5) {
        return inv_sqrt(base);
      }
    }
    if (::nico::chunked_var::scalar_call_reads_a_handle(base, exponent)) {
      return ::nico::chunked_var::scalar_call_recorded<
          stan::math::var, ::nico::chunked_var::call::of_pow>(base, exponent);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  if constexpr (is_complex<Scal1>::value || is_complex<Scal2>::value) {
    return internal::complex_pow(base, exponent);
  } else {
    if constexpr (is_constant<Scal2>::value) {
      if (exponent == 0.5) {
        return sqrt(base);
      } else if (exponent == 1.0) {
        return base;
      } else if (exponent == 2.0) {
        return square(base);
      } else if (exponent == -2.0) {
        return inv_square(base);
      } else if (exponent == -1.0) {
        return inv(base);
      } else if (exponent == -0.5) {
        return inv_sqrt(base);
      }
    }
#ifdef NICOSTAN_AUTO_CHUNKING
    return make_callback_var(std::pow(value_of(base), value_of(exponent)),
                             [base, exponent](auto&& vi) mutable {
                               const double g = vi.adj();
                               const double bv = value_of(base);
                               if (g == 0.0 || bv == 0.0) {
                                 return;
                               }
                               const double vi_mul = g * vi.val();
                               if constexpr (!is_constant<Scal1>::value) {
                                 forward_as<stan::math::var>(base).adj()
                                     += vi_mul * value_of(exponent) / bv;
                               }
                               if constexpr (!is_constant<Scal2>::value) {
                                 forward_as<stan::math::var>(exponent).adj()
                                     += vi_mul * std::log(bv);
                               }
                             });
#else
    return make_callback_var(std::pow(value_of(base), value_of(exponent)),
                             [base, exponent](auto&& vi) mutable {
                               if (value_of(base) == 0.0) {
                                 return;  // partials zero, avoids 0 & log(0)
                               }
                               const double vi_mul = vi.adj() * vi.val();

                               if (!is_constant<Scal1>::value) {
                                 forward_as<var>(base).adj()
                                     += vi_mul * value_of(exponent)
                                        / value_of(base);
                               }
                               if (!is_constant<Scal2>::value) {
                                 forward_as<var>(exponent).adj()
                                     += vi_mul * std::log(value_of(base));
                               }
                             });
#endif
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(base), decltype(exponent)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow>(base, exponent)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow, false>(
          [](const auto&... nico_a) { return pow(nico_a...); }, base, exponent);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(base), decltype(exponent)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pow(nico_a...); }(base, exponent));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the base raised to the power of the exponent (cmath). For matrices
 * this is performed elementwise.
 * @tparam Mat1 An Eigen type deriving from Eigen::EigenBase, a standard vector,
 * or a `var_value` with inner Eigen type as defined above. The `scalar_type`
 *  must be a `var`.
 * @tparam Mat2 An Eigen type deriving from Eigen::EigenBase, a standard vector,
 * or a `var_value` with inner Eigen type as defined above. The `scalar_type`
 *  must be a `var`.
 * @param base Base variable.
 * @param exponent Exponent variable.
 * @return Base raised to the exponent.
 */
template <typename Mat1, typename Mat2,
          require_all_st_var_or_arithmetic<Mat1, Mat2>* = nullptr,
          require_any_matrix_st<is_var, Mat1, Mat2>* = nullptr,
          require_all_not_stan_scalar_t<Mat1, Mat2>* = nullptr>
inline auto pow(const Mat1& base, const Mat2& exponent) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column and a column, one of more than min(50, chunk_size) rows, read by chunks: Stan's own pow chunk by
  ////  chunk, NicoStan/auto_chunking_in_var/functions/pow.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Mat1, Mat2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(base, exponent)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::pow_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Mat1, Mat2>>(base, exponent);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  check_consistent_sizes("pow", "base", base, "exponent", exponent);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size), with a var_value matrix, a matrix of numbers or a column of
  ////  vars: Stan's own pow, functions/pow.hpp, chunk by chunk at the calculator's chunk size through the elementwise
  ////  route of a pair (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store
  ////  of the evaluation, before any whole arena copy of the operands; the old fixed 32-element block with its whole
  ////  arena results is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<Mat1>::value || is_var_matrix<Mat2>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(base, exponent)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::pow_run_by_chunks>(base, exponent);
    }
  }
  //// (operands bigger than min(50, chunk_size) which no route takes: stop naming the call, never Stan's whole-size body
  ////  during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(
          static_cast<long>(base.size() > exponent.size() ? base.size() : exponent.size()))) {
    throw std::domain_error(
        "auto-chunking: pow of matrices bigger than min(50, chunk_size) that no route takes cannot run by chunks yet");
  }
#endif
  using expr_type = decltype(as_array_or_scalar(value_of(base))
                                 .pow(as_array_or_scalar(value_of(exponent))));
  using val_type = std::conditional_t<
      math::disjunction<is_eigen_array<Mat1>, is_eigen_array<Mat2>>::value,
      decltype(std::declval<expr_type>().eval()),
      decltype(std::declval<expr_type>().matrix().eval())>;
  using ret_type = return_var_matrix_t<val_type, Mat1, Mat2>;
  using base_t = decltype(as_array_or_scalar(base));
  using exp_t = decltype(as_array_or_scalar(exponent));
  using base_arena_t = arena_t<base_t>;
  using exp_arena_t = arena_t<exp_t>;

  base_arena_t arena_base = as_array_or_scalar(base);
  exp_arena_t arena_exponent = as_array_or_scalar(exponent);
  arena_t<ret_type> ret
      = value_of(arena_base).pow(value_of(arena_exponent)).matrix();

  reverse_pass_callback([arena_base, arena_exponent, ret]() mutable {
    const auto& are_vals_zero = to_ref(value_of(arena_base) != 0.0);
    const auto& ret_mul = to_ref(ret.adj().array() * ret.val().array());
    if (!is_constant<Mat1>::value) {
      using base_var_arena_t = arena_t<promote_scalar_t<var, base_arena_t>>;
      forward_as<base_var_arena_t>(arena_base).adj()
          += (are_vals_zero)
                 .select(
                     ret_mul * value_of(arena_exponent) / value_of(arena_base),
                     0);
    }
    if (!is_constant<Mat2>::value) {
      using exp_var_arena_t = arena_t<promote_scalar_t<var, exp_arena_t>>;
      forward_as<exp_var_arena_t>(arena_exponent).adj()
          += (are_vals_zero).select(ret_mul * value_of(arena_base).log(), 0);
    }
  });
  return ret_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(base), decltype(exponent)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow>(base, exponent)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow, false>(
          [](const auto&... nico_a) { return pow(nico_a...); }, base, exponent);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(base), decltype(exponent)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pow(nico_a...); }(base, exponent));
    } else {
      using d1_t = std::decay_t<decltype(base)>;
      using d2_t = std::decay_t<decltype(exponent)>;
      using v_t = stan::math::var_value<double>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 1>;
      auto nico_held_arg = [](const auto& x) -> bool {
        using X = std::decay_t<decltype(x)>;
        if constexpr (std::is_same<X, rv_t>::value) {
          const auto& st = reinterpret_cast<const row_st_t&>(x);
          return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else if constexpr (std::is_same<X, mat_t>::value) {
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          return st.nico_in_columns() || st.nico_in_rows();
        } else {
          return false;
        }
      };
      const bool nico_any_held = nico_held_arg(base) || nico_held_arg(exponent);
      if constexpr (rv1 && rv2) {
        if (base.size() == exponent.size() && base.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(base.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(base.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(base.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), stan::math::to_vector(exponent));
          else if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), dvec_map_t(exponent.data(), exponent.size()));
          else res = stan::math::pow(dvec_map_t(base.data(), base.size()), stan::math::to_vector(exponent));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (rv1 && s2) {
        if (base.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(base.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(base.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(base.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), exponent);
          else res = stan::math::pow(dvec_map_t(base.data(), base.size()), exponent);
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (s1 && rv2) {
        if (exponent.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(exponent.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(exponent.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(exponent.size()))) {
          vec_t res;
          if constexpr (std::is_same<d2_t, rv_t>::value) res = stan::math::pow(base, stan::math::to_vector(exponent));
          else res = stan::math::pow(base, dvec_map_t(exponent.data(), exponent.size()));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (m1 && (m2 || s2)) {
        const Eigen::Index R = base.rows();
        const Eigen::Index C = base.cols();
        bool dims_ok = true;
        if constexpr (m2) dims_ok = (exponent.rows() == R && exponent.cols() == C);
        if (dims_ok && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(base).nico_in_columns();
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(exponent).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::col(base, static_cast<size_t>(j + 1));
                else return dvec_map_t(base.data() + j * R, R);
              };
              vec_t cj;
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(exponent, static_cast<size_t>(j + 1));
                  else return dvec_map_t(exponent.data() + j * R, R);
                };
                cj = stan::math::pow(get_c1(), get_c2());
              } else {
                cj = stan::math::pow(get_c1(), exponent);
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (dims_ok && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(base).nico_in_rows();
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(exponent).nico_in_rows();
          if (w_ok) {
            auto prep_wide = [&](const auto& m_in, mat_t& buf) {
              if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                buf = stan::math::add(buf, m_in);
              }
            };
            mat_t b_wbuf, e_wbuf;
            prep_wide(base, b_wbuf);
            if constexpr (m2) prep_wide(exponent, e_wbuf);
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::to_vector(stan::math::row(base, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(b_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri;
              if constexpr (m2) {
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(exponent, static_cast<size_t>(i + 1)));
                  else return stan::math::to_vector(stan::math::row(e_wbuf, static_cast<size_t>(i + 1)));
                };
                ri = stan::math::pow(get_r1(), get_r2());
              } else {
                ri = stan::math::pow(get_r1(), exponent);
              }
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      } else if constexpr (s1 && m2) {
        const Eigen::Index R = exponent.rows();
        const Eigen::Index C = exponent.cols();
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = reinterpret_cast<const mat_st_t&>(exponent).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(exponent, static_cast<size_t>(j + 1));
                else return dvec_map_t(exponent.data() + j * R, R);
              };
              vec_t cj = stan::math::pow(base, get_c2());
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(exponent).nico_in_rows();
          if (w_ok) {
            mat_t e_wbuf;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(e_wbuf, v_t(0.0), R, C);
              e_wbuf = stan::math::add(e_wbuf, exponent);
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(exponent, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(e_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri = stan::math::pow(base, get_r2());
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(base)>, std::decay_t<decltype(exponent)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pow", std::max(::nico::chunked_functions::elements_of_an_operand(base), ::nico::chunked_functions::elements_of_an_operand(exponent)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the base raised to the power of the exponent (cmath). For matrices
 * this is performed elementwise.
 * @tparam Mat1 An Eigen type deriving from Eigen::EigenBase or
 *  a `var_value` with inner Eigen type as defined above. The `scalar_type`
 *  must be a `var` or Arithmetic.
 * @tparam Scal1 An arithmetic type or a `var_value` with inner arithmetic type.
 * @param base Base variable.
 * @param exponent Exponent variable.
 * @return Base raised to the exponent.
 */
template <typename Mat1, typename Scal1,
          require_all_st_var_or_arithmetic<Mat1, Scal1>* = nullptr,
          require_all_matrix_st<is_var, Mat1>* = nullptr,
          require_stan_scalar_t<Scal1>* = nullptr>
inline auto pow(const Mat1& base, const Scal1& exponent) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of more than min(50, chunk_size) rows, read by chunks, and one number or one var: Stan's own pow chunk
  ////  by chunk, NicoStan/auto_chunking_in_var/functions/pow.hpp; Stan's own special exponents of a number, 0.5, 1, 2,
  ////  -2, -1, -0.5, keep Stan's route below: sqrt, the base, square, inv_square, inv, inv_sqrt, each run by chunks in
  ////  its own file)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Mat1, Scal1>()) {
    const bool stans_own_special_exponent
        = is_constant<Scal1>::value
          && (value_of(exponent) == 0.5 || value_of(exponent) == 1.0 || value_of(exponent) == 2.0
              || value_of(exponent) == -2.0 || value_of(exponent) == -1.0 || value_of(exponent) == -0.5);
    if (!stans_own_special_exponent
        && ::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(base, exponent)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::pow_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Mat1, Scal1>>(base, exponent);
    }
    //// (Stan's own special exponents, 0.5, 2, -2, -1, -0.5: the function Stan's route below goes to, sqrt, square,
    ////  inv_square, inv, inv_sqrt, run by chunks straight away; through Stan's route below it took 0.265 ms at
    ////  n = 10000 against square's own 0.028 ms (the laptop, 25 Nov). 1 keeps Stan's route, the base itself.)
    if constexpr (std::is_same<std::decay_t<Mat1>, plain_type_t<Mat1>>::value) {
      if (stans_own_special_exponent && value_of(exponent) != 1.0
          && ::nico::chunked_functions::elementwise_runs_by_chunks(base)) {
        using ret_type = promote_scalar_t<var, plain_type_t<Mat1>>;
        if (exponent == 0.5) {
          return ret_type(
              ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::sqrt_run_by_chunks>(base));
        } else if (exponent == 2.0) {
          return ret_type(
              ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::square_run_by_chunks>(base));
        } else if (exponent == -2.0) {
          return ret_type(::nico::chunked_functions::elementwise_by_chunks<
              ::nico::chunked_functions::inv_square_run_by_chunks>(base));
        } else if (exponent == -1.0) {
          return ret_type(
              ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::inv_run_by_chunks>(base));
        } else {
          return ret_type(::nico::chunked_functions::elementwise_by_chunks<
              ::nico::chunked_functions::inv_sqrt_run_by_chunks>(base));
        }
      }
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  using ret_type = promote_scalar_t<var, plain_type_t<Mat1>>;

  if (is_constant<Scal1>::value) {
    if (exponent == 0.5) {
      return ret_type(sqrt(base));
    } else if (exponent == 1.0) {
      return ret_type(base);
    } else if (exponent == 2.0) {
      return ret_type(square(base));
    } else if (exponent == -2.0) {
      return ret_type(inv_square(base));
    } else if (exponent == -1.0) {
      return ret_type(inv(base));
    } else if (exponent == -0.5) {
      return ret_type(inv_sqrt(base));
    }
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size) and a var or a number, after Stan's own special exponents
  ////  above: Stan's own pow, functions/pow.hpp, chunk by chunk at the calculator's chunk size through the elementwise
  ////  route of a pair (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store
  ////  of the evaluation, the var's partial summed over the elements; the old fixed 32-element block with its whole arena
  ////  results is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<Mat1>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(base, exponent)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::pow_run_by_chunks>(base, exponent);
    }
  }
  //// (a matrix bigger than min(50, chunk_size) which no route takes: stops naming the call, never Stan's whole-size
  ////  body during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(base.size()))) {
    throw std::domain_error(
        "auto-chunking: pow of a matrix bigger than min(50, chunk_size) that no route takes cannot run by chunks yet");
  }
#endif
  arena_t<plain_type_t<Mat1>> arena_base = base;
  arena_t<ret_type> ret
      = value_of(arena_base).array().pow(value_of(exponent)).matrix();

  reverse_pass_callback([arena_base, exponent, ret]() mutable {
    const auto& are_vals_zero = to_ref(value_of(arena_base).array() != 0.0);
    const auto& ret_mul = to_ref(ret.adj().array() * ret.val().array());
    if (!is_constant<Mat1>::value) {
      forward_as<ret_type>(arena_base).adj().array()
          += (are_vals_zero)
                 .select(ret_mul * value_of(exponent)
                             / value_of(arena_base).array(),
                         0);
    }
    if (!is_constant<Scal1>::value) {
      forward_as<var>(exponent).adj()
          += (are_vals_zero)
                 .select(ret_mul * value_of(arena_base).array().log(), 0)
                 .sum();
    }
  });

  return ret_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(base), decltype(exponent)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow>(base, exponent)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow, false>(
          [](const auto&... nico_a) { return pow(nico_a...); }, base, exponent);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(base), decltype(exponent)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pow(nico_a...); }(base, exponent));
    } else {
      using d1_t = std::decay_t<decltype(base)>;
      using d2_t = std::decay_t<decltype(exponent)>;
      using v_t = stan::math::var_value<double>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 1>;
      auto nico_held_arg = [](const auto& x) -> bool {
        using X = std::decay_t<decltype(x)>;
        if constexpr (std::is_same<X, rv_t>::value) {
          const auto& st = reinterpret_cast<const row_st_t&>(x);
          return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else if constexpr (std::is_same<X, mat_t>::value) {
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          return st.nico_in_columns() || st.nico_in_rows();
        } else {
          return false;
        }
      };
      const bool nico_any_held = nico_held_arg(base) || nico_held_arg(exponent);
      if constexpr (rv1 && rv2) {
        if (base.size() == exponent.size() && base.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(base.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(base.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(base.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), stan::math::to_vector(exponent));
          else if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), dvec_map_t(exponent.data(), exponent.size()));
          else res = stan::math::pow(dvec_map_t(base.data(), base.size()), stan::math::to_vector(exponent));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (rv1 && s2) {
        if (base.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(base.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(base.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(base.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), exponent);
          else res = stan::math::pow(dvec_map_t(base.data(), base.size()), exponent);
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (s1 && rv2) {
        if (exponent.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(exponent.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(exponent.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(exponent.size()))) {
          vec_t res;
          if constexpr (std::is_same<d2_t, rv_t>::value) res = stan::math::pow(base, stan::math::to_vector(exponent));
          else res = stan::math::pow(base, dvec_map_t(exponent.data(), exponent.size()));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (m1 && (m2 || s2)) {
        const Eigen::Index R = base.rows();
        const Eigen::Index C = base.cols();
        bool dims_ok = true;
        if constexpr (m2) dims_ok = (exponent.rows() == R && exponent.cols() == C);
        if (dims_ok && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(base).nico_in_columns();
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(exponent).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::col(base, static_cast<size_t>(j + 1));
                else return dvec_map_t(base.data() + j * R, R);
              };
              vec_t cj;
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(exponent, static_cast<size_t>(j + 1));
                  else return dvec_map_t(exponent.data() + j * R, R);
                };
                cj = stan::math::pow(get_c1(), get_c2());
              } else {
                cj = stan::math::pow(get_c1(), exponent);
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (dims_ok && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(base).nico_in_rows();
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(exponent).nico_in_rows();
          if (w_ok) {
            auto prep_wide = [&](const auto& m_in, mat_t& buf) {
              if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                buf = stan::math::add(buf, m_in);
              }
            };
            mat_t b_wbuf, e_wbuf;
            prep_wide(base, b_wbuf);
            if constexpr (m2) prep_wide(exponent, e_wbuf);
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::to_vector(stan::math::row(base, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(b_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri;
              if constexpr (m2) {
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(exponent, static_cast<size_t>(i + 1)));
                  else return stan::math::to_vector(stan::math::row(e_wbuf, static_cast<size_t>(i + 1)));
                };
                ri = stan::math::pow(get_r1(), get_r2());
              } else {
                ri = stan::math::pow(get_r1(), exponent);
              }
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      } else if constexpr (s1 && m2) {
        const Eigen::Index R = exponent.rows();
        const Eigen::Index C = exponent.cols();
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = reinterpret_cast<const mat_st_t&>(exponent).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(exponent, static_cast<size_t>(j + 1));
                else return dvec_map_t(exponent.data() + j * R, R);
              };
              vec_t cj = stan::math::pow(base, get_c2());
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(exponent).nico_in_rows();
          if (w_ok) {
            mat_t e_wbuf;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(e_wbuf, v_t(0.0), R, C);
              e_wbuf = stan::math::add(e_wbuf, exponent);
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(exponent, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(e_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri = stan::math::pow(base, get_r2());
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(base)>, std::decay_t<decltype(exponent)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pow", std::max(::nico::chunked_functions::elements_of_an_operand(base), ::nico::chunked_functions::elements_of_an_operand(exponent)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the base scalar raised to the power of the exponent
 * matrix elementwise.
 *
 * The derivative for the variable is
 *
 * \f$\frac{d}{d y} \mbox{pow}(c, y) = c^y \log c \f$.
 *
 *
 * @tparam Mat1 An Eigen type deriving from Eigen::EigenBase or
 *  a `var_value` with inner Eigen type as defined above. The `scalar_type`
 * must be a `var`.
 * @tparam Scal1 An arithmetic type or a `var_value` with inner arithmetic type.
 * @param base Base scalar.
 * @param exponent Exponent variable.
 * @return Base raised to the exponent.
 */
template <typename Scal1, typename Mat1,
          require_all_st_var_or_arithmetic<Scal1, Mat1>* = nullptr,
          require_stan_scalar_t<Scal1>* = nullptr,
          require_all_matrix_st<is_var, Mat1>* = nullptr>
inline auto pow(Scal1 base, const Mat1& exponent) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (one number or one var and a column of more than min(50, chunk_size) rows, read by chunks: Stan's own pow chunk
  ////  by chunk, NicoStan/auto_chunking_in_var/functions/pow.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<Scal1, Mat1>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(base, exponent)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::pow_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<Scal1, Mat1>>(base, exponent);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  using ret_type = promote_scalar_t<var, plain_type_t<Mat1>>;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var or a number and a var_value matrix bigger than min(50, chunk_size): Stan's own pow, functions/pow.hpp,
  ////  chunk by chunk at the calculator's chunk size through the elementwise route of a pair
  ////  (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store of the
  ////  evaluation, the var's partial summed over the elements; the old fixed 32-element block with its whole arena
  ////  results is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if constexpr (is_var_matrix<Mat1>::value) {
    if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(base, exponent)) {
      return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::pow_run_by_chunks>(base, exponent);
    }
  }
  //// (a matrix bigger than min(50, chunk_size) which no route takes: stops naming the call, never Stan's whole-size
  ////  body during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(exponent.size()))) {
    throw std::domain_error(
        "auto-chunking: pow of a matrix bigger than min(50, chunk_size) that no route takes cannot run by chunks yet");
  }
#endif
  arena_t<Mat1> arena_exponent = exponent;
  arena_t<ret_type> ret
      = Eigen::pow(value_of(base), value_of(arena_exponent).array());

  reverse_pass_callback([base, arena_exponent, ret]() mutable {
    if (unlikely(value_of(base) == 0.0)) {
      return;  // partials zero, avoids 0 & log(0)
    }
    const auto& ret_mul = to_ref(ret.adj().array() * ret.val().array());
    if (!is_constant<Scal1>::value) {
      forward_as<var>(base).adj()
          += (ret_mul * value_of(arena_exponent).array() / value_of(base))
                 .sum();
    }
    if (!is_constant<Mat1>::value) {
      forward_as<ret_type>(arena_exponent).adj().array()
          += ret_mul * std::log(value_of(base));
    }
  });
  return ret_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(base), decltype(exponent)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow>(base, exponent)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow, false>(
          [](const auto&... nico_a) { return pow(nico_a...); }, base, exponent);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(base), decltype(exponent)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pow(nico_a...); }(base, exponent));
    } else {
      using d1_t = std::decay_t<decltype(base)>;
      using d2_t = std::decay_t<decltype(exponent)>;
      using v_t = stan::math::var_value<double>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool m1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool m2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, Eigen::Matrix<double, -1, -1>>::value;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 1>;
      auto nico_held_arg = [](const auto& x) -> bool {
        using X = std::decay_t<decltype(x)>;
        if constexpr (std::is_same<X, rv_t>::value) {
          const auto& st = reinterpret_cast<const row_st_t&>(x);
          return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else if constexpr (std::is_same<X, mat_t>::value) {
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          return st.nico_in_columns() || st.nico_in_rows();
        } else {
          return false;
        }
      };
      const bool nico_any_held = nico_held_arg(base) || nico_held_arg(exponent);
      if constexpr (rv1 && rv2) {
        if (base.size() == exponent.size() && base.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(base.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(base.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(base.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value && std::is_same<d2_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), stan::math::to_vector(exponent));
          else if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), dvec_map_t(exponent.data(), exponent.size()));
          else res = stan::math::pow(dvec_map_t(base.data(), base.size()), stan::math::to_vector(exponent));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (rv1 && s2) {
        if (base.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(base.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(base.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(base.size()))) {
          vec_t res;
          if constexpr (std::is_same<d1_t, rv_t>::value) res = stan::math::pow(stan::math::to_vector(base), exponent);
          else res = stan::math::pow(dvec_map_t(base.data(), base.size()), exponent);
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (s1 && rv2) {
        if (exponent.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(exponent.size())) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(exponent.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(exponent.size()))) {
          vec_t res;
          if constexpr (std::is_same<d2_t, rv_t>::value) res = stan::math::pow(base, stan::math::to_vector(exponent));
          else res = stan::math::pow(base, dvec_map_t(exponent.data(), exponent.size()));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return stan::math::transpose(res);
        }
      } else if constexpr (m1 && (m2 || s2)) {
        const Eigen::Index R = base.rows();
        const Eigen::Index C = base.cols();
        bool dims_ok = true;
        if constexpr (m2) dims_ok = (exponent.rows() == R && exponent.cols() == C);
        if (dims_ok && R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(base).nico_in_columns();
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = c_ok && reinterpret_cast<const mat_st_t&>(exponent).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::col(base, static_cast<size_t>(j + 1));
                else return dvec_map_t(base.data() + j * R, R);
              };
              vec_t cj;
              if constexpr (m2) {
                auto get_c2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(exponent, static_cast<size_t>(j + 1));
                  else return dvec_map_t(exponent.data() + j * R, R);
                };
                cj = stan::math::pow(get_c1(), get_c2());
              } else {
                cj = stan::math::pow(get_c1(), exponent);
              }
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (dims_ok && R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d1_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(base).nico_in_rows();
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = w_ok && reinterpret_cast<const mat_st_t&>(exponent).nico_in_rows();
          if (w_ok) {
            auto prep_wide = [&](const auto& m_in, mat_t& buf) {
              if constexpr (!std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), R, C);
                buf = stan::math::add(buf, m_in);
              }
            };
            mat_t b_wbuf, e_wbuf;
            prep_wide(base, b_wbuf);
            if constexpr (m2) prep_wide(exponent, e_wbuf);
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r1 = [&]() {
                if constexpr (std::is_same<d1_t, mat_t>::value) return stan::math::to_vector(stan::math::row(base, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(b_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri;
              if constexpr (m2) {
                auto get_r2 = [&]() {
                  if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(exponent, static_cast<size_t>(i + 1)));
                  else return stan::math::to_vector(stan::math::row(e_wbuf, static_cast<size_t>(i + 1)));
                };
                ri = stan::math::pow(get_r1(), get_r2());
              } else {
                ri = stan::math::pow(get_r1(), exponent);
              }
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      } else if constexpr (s1 && m2) {
        const Eigen::Index R = exponent.rows();
        const Eigen::Index C = exponent.cols();
        if (R > 0 && C > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          bool c_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) c_ok = reinterpret_cast<const mat_st_t&>(exponent).nico_in_columns();
          if (c_ok) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              auto get_c2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::col(exponent, static_cast<size_t>(j + 1));
                else return dvec_map_t(exponent.data() + j * R, R);
              };
              vec_t cj = stan::math::pow(base, get_c2());
              const auto& cj_st = reinterpret_cast<const col_st_t&>(cj);
              if (!cj_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = cj_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_column(j, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
        if (R > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || nico_any_held) && C > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || nico_any_held) && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          bool w_ok = true;
          if constexpr (std::is_same<d2_t, mat_t>::value) w_ok = reinterpret_cast<const mat_st_t&>(exponent).nico_in_rows();
          if (w_ok) {
            mat_t e_wbuf;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(e_wbuf, v_t(0.0), R, C);
              e_wbuf = stan::math::add(e_wbuf, exponent);
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              auto get_r2 = [&]() {
                if constexpr (std::is_same<d2_t, mat_t>::value) return stan::math::to_vector(stan::math::row(exponent, static_cast<size_t>(i + 1)));
                else return stan::math::to_vector(stan::math::row(e_wbuf, static_cast<size_t>(i + 1)));
              };
              vec_t ri = stan::math::pow(base, get_r2());
              const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
              if (!ri_st.nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t hh = ri_st.nico_operation();
              ::nico::auto_chunking::operation_is_shared(hh);
              ::nico::auto_chunking::a_vector_holds_the_operation(hh);
              out_st.nico_hold_the_row(i, hh);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(base)>, std::decay_t<decltype(exponent)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pow", std::max(::nico::chunked_functions::elements_of_an_operand(base), ::nico::chunked_functions::elements_of_an_operand(exponent)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the elementwise raising of the first argument to the power of the
 * second argument.
 *
 * @tparam T1 type of first argument
 * @tparam T2 type of second argument
 * @param a first argument
 * @param b second argument
 * @return the elementwise raising of the first argument to the power of the
 * second argument.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_all_not_matrix_st<is_var, T1, T2>* = nullptr,
          require_any_var_t<base_type_t<T1>, base_type_t<T2>>* = nullptr>
inline auto pow(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return apply_scalar_binary(
      a, b, [](const auto& c, const auto& d) { return stan::math::pow(c, d); });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pow, false>(
          [](const auto&... nico_a) { return pow(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pow(nico_a...); }(a, b));
    } else {
      constexpr bool a_vrow = std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
      constexpr bool a_drow = std::is_same<std::decay_t<T1>, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool a_vvec = std::is_same<std::decay_t<T1>, std::vector<stan::math::var_value<double>>>::value;
      constexpr bool a_dvec = std::is_same<std::decay_t<T1>, std::vector<double>>::value;
      constexpr bool a_scal = std::is_same<std::decay_t<T1>, stan::math::var_value<double>>::value || std::is_arithmetic<std::decay_t<T1>>::value;
      constexpr bool b_vrow = std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
      constexpr bool b_drow = std::is_same<std::decay_t<T2>, Eigen::Matrix<double, 1, -1>>::value;
      constexpr bool b_vvec = std::is_same<std::decay_t<T2>, std::vector<stan::math::var_value<double>>>::value;
      constexpr bool b_dvec = std::is_same<std::decay_t<T2>, std::vector<double>>::value;
      constexpr bool b_scal = std::is_same<std::decay_t<T2>, stan::math::var_value<double>>::value || std::is_arithmetic<std::decay_t<T2>>::value;
      if constexpr (((a_vrow || a_drow) && (b_vrow || b_drow || b_scal))
                    || (a_scal && (b_vrow || b_drow))) {
        Eigen::Index n = 0;
        bool size_ok = true;
        if constexpr (a_vrow || a_drow) n = a.cols();
        else n = b.cols();
        if constexpr ((a_vrow || a_drow) && (b_vrow || b_drow)) size_ok = (a.cols() == b.cols());
        bool nico_rv_held = false;
        if constexpr (a_vrow) {
          const auto& st = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 1>&>(a);
          nico_rv_held = nico_rv_held || st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        }
        if constexpr (b_vrow) {
          const auto& st = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 1>&>(b);
          nico_rv_held = nico_rv_held || st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        }
        if (size_ok && n > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || nico_rv_held) && ::nico::auto_chunking::buffer_can_wait(n)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          auto to_col = [](const auto& v) {
            using V = std::decay_t<decltype(v)>;
            if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(v);
            } else if constexpr (std::is_same<V, Eigen::Matrix<double, 1, -1>>::value) {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), v.size());
            } else {
              return v;
            }
          };
          return stan::math::transpose(stan::math::pow(to_col(a), to_col(b)));
        }
      } else if constexpr (((a_vvec || a_dvec) && (b_vvec || b_dvec || b_scal))
                           || (a_scal && (b_vvec || b_dvec))) {
        std::size_t n = 0;
        bool size_ok = true;
        if constexpr (a_vvec || a_dvec) n = a.size();
        else n = b.size();
        if constexpr ((a_vvec || a_dvec) && (b_vvec || b_dvec)) size_ok = (a.size() == b.size());
        bool nico_sv_held = false;
        if constexpr (a_vvec) nico_sv_held = nico_sv_held || ::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a);
        if constexpr (b_vvec) nico_sv_held = nico_sv_held || ::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b);
        if (size_ok && n > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || nico_sv_held) && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(n))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          bool held_ok = true;
          if constexpr (a_vvec) held_ok = held_ok && (::nico::auto_chunking::is_a_held_op_array(a) || ::nico::auto_chunking::is_a_nuisance_array(a));
          if constexpr (b_vvec) held_ok = held_ok && (::nico::auto_chunking::is_a_held_op_array(b) || ::nico::auto_chunking::is_a_nuisance_array(b));
          if (held_ok) {
            auto to_col = [](const auto& v) {
              using V = std::decay_t<decltype(v)>;
              if constexpr (std::is_same<V, std::vector<stan::math::var_value<double>>>::value) {
                return stan::math::to_vector(v);
              } else if constexpr (std::is_same<V, std::vector<double>>::value) {
                return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(v.data(), static_cast<Eigen::Index>(v.size()));
              } else {
                return v;
              }
            };
            return stan::math::to_array_1d(stan::math::pow(to_col(a), to_col(b)));
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pow", std::max(::nico::chunked_functions::elements_of_an_operand(a), ::nico::chunked_functions::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
