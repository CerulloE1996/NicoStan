#ifndef STAN_MATH_REV_CORE_OPERATOR_DIVISION_HPP
#define STAN_MATH_REV_CORE_OPERATOR_DIVISION_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/core/operator_division.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/rev/core/var.hpp>
#include <stan/math/rev/core/std_complex.hpp>
#include <stan/math/rev/core/operator_addition.hpp>
#include <stan/math/rev/core/operator_multiplication.hpp>
#include <stan/math/rev/core/operator_subtraction.hpp>
#include <stan/math/rev/fun/to_arena.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <complex>
#include <type_traits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_division_declared.hpp>
#endif

namespace stan {
namespace math {

/**
 * Division operator for two variables (C++).
 *
 * The partial derivatives for the variables are
 *
 * \f$\frac{\partial}{\partial x} (x/y) = 1/y\f$, and
 *
 * \f$\frac{\partial}{\partial y} (x/y) = -x / y^2\f$.
 *
   \f[
   \mbox{operator/}(x, y) =
   \begin{cases}
     \frac{x}{y} & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{operator/}(x, y)}{\partial x} =
   \begin{cases}
     \frac{1}{y} & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{operator/}(x, y)}{\partial y} =
   \begin{cases}
     -\frac{x}{y^2} & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param dividend First variable operand.
 * @param divisor Second variable operand.
 * @return Variable result of dividing the first variable by the
 * second.
 */
__attribute__((always_inline)) inline var operator/(const var& dividend, const var& divisor) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(dividend, divisor)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_divide>(dividend,
                                                                                                divisor);
  }
  auto* const avi = dividend.vi_.plain();
  auto* const bvi = divisor.vi_.plain();
  return make_callback_var(
      avi->val_ / bvi->val_, [avi, bvi](auto&& vi) noexcept {
        const double bv = bvi->val_;
        avi->adj_ += vi.adj_ / bv;
        bvi->adj_ -= vi.adj_ * avi->val_ / (bv * bv);
      });
#else
  return make_callback_var(
      dividend.val() / divisor.val(), [dividend, divisor](auto&& vi) {
        dividend.adj() += vi.adj() / divisor.val();
        divisor.adj()
            -= vi.adj() * dividend.val() / (divisor.val() * divisor.val());
      });
#endif
}

/**
 * Division operator for dividing a variable by a scalar (C++).
 *
 * The derivative with respect to the variable is
 *
 * \f$\frac{\partial}{\partial x} (x/c) = 1/c\f$.
 *
 * @tparam Var value type of a var
 * @tparam Arith An arithmetic type
 * @param dividend Variable operand.
 * @param divisor Scalar operand.
 * @return Variable result of dividing the variable by the scalar.
 */
template <typename Arith, require_arithmetic_t<Arith>* = nullptr>
__attribute__((always_inline)) inline var operator/(const var& dividend, Arith divisor) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(dividend, divisor)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_divide>(dividend,
                                                                                                divisor);
  }
  if (divisor == 1.0) {
    return dividend;
  }
  auto* const avi = dividend.vi_.plain();
  return make_callback_var(
      avi->val_ / divisor,
      [avi, divisor](auto&& vi) noexcept { avi->adj_ += vi.adj_ / divisor; });
#else
  if (divisor == 1.0) {
    return dividend;
  }
  return make_callback_var(
      dividend.val() / divisor,
      [dividend, divisor](auto&& vi) { dividend.adj() += vi.adj() / divisor; });
#endif
}

/**
 * Division operator for dividing a scalar by a variable (C++).
 *
 * The derivative with respect to the variable is
 *
 * \f$\frac{d}{d y} (c/y) = -c / y^2\f$.
 *
 * @tparam Arith An arithmetic type
 * @param dividend Scalar operand.
 * @param divisor Variable operand.
 * @return Quotient of the dividend and divisor.
 */
template <typename Arith, require_arithmetic_t<Arith>* = nullptr>
__attribute__((always_inline)) inline var operator/(Arith dividend, const var& divisor) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(dividend, divisor)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_divide>(dividend,
                                                                                                divisor);
  }
  auto* const bvi = divisor.vi_.plain();
  return make_callback_var(
      dividend / bvi->val_, [dividend, bvi](auto&& vi) noexcept {
        const double bv = bvi->val_;
        bvi->adj_ -= vi.adj_ * dividend / (bv * bv);
      });
#else
  return make_callback_var(
      dividend / divisor.val(), [dividend, divisor](auto&& vi) {
        divisor.adj() -= vi.adj() * dividend / (divisor.val() * divisor.val());
      });
#endif
}

/**
 * Return matrix divided by scalar.
 *
 * @tparam Mat A type inheriting from `EigenBase` with an `Arithmetic` scalar
 * type.
 * @param[in] m specified matrix or expression
 * @param[in] c specified scalar
 * @return matrix divided by the scalar
 */
template <typename Scalar, typename Mat, require_matrix_t<Mat>* = nullptr,
          require_stan_scalar_t<Scalar>* = nullptr,
          require_all_st_var_or_arithmetic<Scalar, Mat>* = nullptr,
          require_any_st_var<Scalar, Mat>* = nullptr>
inline auto divide(const Mat& m, Scalar c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column over a scalar: chunk by chunk in its own file, functions/operator_division.hpp)
  if constexpr (::nico::chunked_functions::division_by_chunks_takes<Mat, Scalar>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)
        && ::nico::chunked_functions::rows_are_read_by_chunks(c)) {
      return ::nico::chunked_functions::divide_by_chunks<promote_scalar_t<var, Mat>>(m, c);
    }
  }
  //// (a var_value matrix over a scalar: Stan's own maths of this divide are elt_divide's, run chunk by chunk in
  ////  functions/elt_divide.hpp)
  if constexpr (::nico::chunked_functions::elementwise_of_var_values_takes<Mat, Scalar>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      return promote_scalar_t<var, Mat>(
          ::nico::chunked_functions::elt_divide_of_var_values<typename plain_type_t<Mat>::value_type>(m, c));
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("divide", ::nico::chunked_functions::elements_of_an_operand(m));
#endif

  if (!is_constant<Mat>::value && !is_constant<Scalar>::value) {
    arena_t<promote_scalar_t<var, Mat>> arena_m = m;
    var arena_c = c;
    auto inv_c = (1.0 / arena_c.val());
    arena_t<promote_scalar_t<var, Mat>> res = inv_c * arena_m.val();
    reverse_pass_callback([arena_c, inv_c, arena_m, res]() mutable {
      auto inv_times_adj = (inv_c * res.adj().array()).eval();
      arena_c.adj() -= (inv_times_adj * res.val().array()).sum();
      arena_m.adj().array() += inv_times_adj;
    });
    return promote_scalar_t<var, Mat>(res);
  } else if (!is_constant<Mat>::value) {
    arena_t<promote_scalar_t<var, Mat>> arena_m = m;
    auto inv_c = (1.0 / value_of(c));
    arena_t<promote_scalar_t<var, Mat>> res = inv_c * arena_m.val();
    reverse_pass_callback([inv_c, arena_m, res]() mutable {
      arena_m.adj().array() += inv_c * res.adj_op().array();
    });
    return promote_scalar_t<var, Mat>(res);
  } else {
    var arena_c = c;
    auto inv_c = (1.0 / arena_c.val());
    arena_t<promote_scalar_t<var, Mat>> res = inv_c * value_of(m).array();
    reverse_pass_callback([arena_c, inv_c, res]() mutable {
      arena_c.adj() -= inv_c * (res.adj().array() * res.val().array()).sum();
    });
    return promote_scalar_t<var, Mat>(res);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide>(m, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide, false>(
          [](const auto&... nico_a) { return divide(nico_a...); }, m, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return divide(nico_a...); }(m, c));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return scalar divided by matrix.
 *
 * @tparam Mat Either a type inheriting from `EigenBase` with a scalar type of
 * `var` or a `var_value<T>` with type `T` inheriting from `EigenBase`.
 * @param[in] m specified matrix or expression
 * @param[in] c specified scalar
 * @return matrix divided by the scalar
 */
template <typename Scalar, typename Mat, require_matrix_t<Mat>* = nullptr,
          require_stan_scalar_t<Scalar>* = nullptr,
          require_all_st_var_or_arithmetic<Scalar, Mat>* = nullptr,
          require_any_st_var<Scalar, Mat>* = nullptr>
inline auto divide(Scalar c, const Mat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a scalar over a column: chunk by chunk in its own file, functions/operator_division.hpp)
  if constexpr (::nico::chunked_functions::division_by_chunks_takes<Scalar, Mat>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(c)
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::divide_by_chunks<promote_scalar_t<var, Mat>>(c, m);
    }
  }
  //// (a scalar over a var_value matrix: elt_divide's maths, functions/elt_divide.hpp, as rev/fun/elt_divide.hpp:275)
  if constexpr (::nico::chunked_functions::elementwise_of_var_values_takes<Scalar, Mat>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      return promote_scalar_t<var, Mat>(
          ::nico::chunked_functions::elt_divide_of_var_values<typename plain_type_t<Mat>::value_type>(c, m));
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("divide", ::nico::chunked_functions::elements_of_an_operand(m));
#endif

  if (!is_constant<Scalar>::value && !is_constant<Mat>::value) {
    arena_t<promote_scalar_t<var, Mat>> arena_m = m;
    auto inv_m = to_arena(arena_m.val().array().inverse());
    var arena_c = c;
    arena_t<promote_scalar_t<var, Mat>> res = arena_c.val() * inv_m;
    reverse_pass_callback([arena_c, inv_m, arena_m, res]() mutable {
      auto inv_times_res = (inv_m * res.adj().array()).eval();
      arena_m.adj().array() -= inv_times_res * res.val().array();
      arena_c.adj() += (inv_times_res).sum();
    });
    return promote_scalar_t<var, Mat>(res);
  } else if (!is_constant<Mat>::value) {
    arena_t<promote_scalar_t<var, Mat>> arena_m = m;
    auto inv_m = to_arena(arena_m.val().array().inverse());
    arena_t<promote_scalar_t<var, Mat>> res = value_of(c) * inv_m;
    reverse_pass_callback([inv_m, arena_m, res]() mutable {
      arena_m.adj().array() -= inv_m * res.adj().array() * res.val().array();
    });
    return promote_scalar_t<var, Mat>(res);
  } else {
    auto inv_m = to_arena(value_of(m).array().inverse());
    var arena_c = c;
    arena_t<promote_scalar_t<var, Mat>> res = arena_c.val() * inv_m;
    reverse_pass_callback([arena_c, inv_m, res]() mutable {
      arena_c.adj() += (inv_m * res.adj().array()).sum();
    });
    return promote_scalar_t<var, Mat>(res);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(c), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide>(c, m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide, false>(
          [](const auto&... nico_a) { return divide(nico_a...); }, c, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(c), decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return divide(nico_a...); }(c, m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

///

/**
 * Return a matrix divided by a matrix elementwise.
 * @tparam Mat1 Either a type inheriting from `EigenBase` or a `var_value<T>`
 *  with type `T` inheriting from `EigenBase`.
 * @tparam Mat2 Either a type inheriting from `EigenBase` or a `var_value<T>`
 *  with type `T` inheriting from `EigenBase`.
 * @param[in] m1 specified matrix or expression
 * @param[in] m2 specified matrix or expression
 */
template <typename Mat1, typename Mat2,
          require_all_matrix_st<is_var_or_arithmetic, Mat1, Mat2>* = nullptr,
          require_any_matrix_st<is_var, Mat1, Mat2>* = nullptr>
inline auto divide(const Mat1& m1, const Mat2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (Stan's own return type of this divide, ret_type below: return_var_matrix_t of the plain values' type)
  using nico_ret_type = return_var_matrix_t<
      plain_type_t<decltype((value_of(m1).array() / value_of(m2).array()).matrix())>, Mat1, Mat2>;
  //// (two columns: chunk by chunk in its own file, functions/operator_division.hpp)
  if constexpr (::nico::chunked_functions::division_by_chunks_takes<Mat1, Mat2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m2.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m1)
        && ::nico::chunked_functions::rows_are_read_by_chunks(m2)) {
      return ::nico::chunked_functions::divide_by_chunks<nico_ret_type>(m1, m2);
    }
  }
  //// (var_value matrices: elt_divide's maths, functions/elt_divide.hpp, as rev/fun/elt_divide.hpp:55)
  if constexpr (::nico::chunked_functions::elementwise_of_var_values_takes<Mat1, Mat2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m2.size()))) {
      return nico_ret_type(::nico::chunked_functions::elt_divide_of_var_values<
                           plain_type_t<decltype((value_of(m1).array() / value_of(m2).array()).matrix())>>(m1, m2));
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("divide", ::nico::chunked_functions::elements_of_an_operand(m2));
#endif

  if (!is_constant<Mat1>::value && !is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_m1 = m1;
    arena_t<promote_scalar_t<var, Mat2>> arena_m2 = m2;
    auto inv_m2 = to_arena(arena_m2.val().array().inverse());
    using val_ret = decltype((inv_m2 * arena_m1.val().array()).matrix().eval());
    using ret_type = return_var_matrix_t<val_ret, Mat1, Mat2>;
    arena_t<ret_type> res = (inv_m2.array() * arena_m1.val().array()).matrix();
    reverse_pass_callback([inv_m2, arena_m1, arena_m2, res]() mutable {
      auto inv_times_res = (inv_m2 * res.adj().array()).eval();
      arena_m1.adj().array() += inv_times_res;
      arena_m2.adj().array() -= inv_times_res * res.val().array();
    });
    return ret_type(res);
  } else if (!is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<double, Mat1>> arena_m1 = value_of(m1);
    arena_t<promote_scalar_t<var, Mat2>> arena_m2 = m2;
    auto inv_m2 = to_arena(arena_m2.val().array().inverse());
    using val_ret = decltype((inv_m2 * arena_m1.array()).matrix().eval());
    using ret_type = return_var_matrix_t<val_ret, Mat1, Mat2>;
    arena_t<ret_type> res = (inv_m2.array() * arena_m1.array()).matrix();
    reverse_pass_callback([inv_m2, arena_m1, arena_m2, res]() mutable {
      arena_m2.adj().array() -= inv_m2 * res.adj().array() * res.val().array();
    });
    return ret_type(res);
  } else {
    arena_t<promote_scalar_t<var, Mat1>> arena_m1 = m1;
    arena_t<promote_scalar_t<double, Mat2>> arena_m2 = value_of(m2);
    auto inv_m2 = to_arena(arena_m2.array().inverse());
    using val_ret = decltype((inv_m2 * arena_m1.val().array()).matrix().eval());
    using ret_type = return_var_matrix_t<val_ret, Mat1, Mat2>;
    arena_t<ret_type> res = (inv_m2.array() * arena_m1.val().array()).matrix();
    reverse_pass_callback([inv_m2, arena_m1, arena_m2, res]() mutable {
      arena_m1.adj().array() += inv_m2 * res.adj().array();
    });
    return ret_type(res);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide, false>(
          [](const auto&... nico_a) { return divide(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return divide(nico_a...); }(m1, m2));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T1, typename T2, require_any_var_matrix_t<T1, T2>* = nullptr>
inline auto operator/(const T1& dividend, const T2& divisor) {
  return divide(dividend, divisor);
}

inline std::complex<var> operator/(const std::complex<var>& x1,
                                   const std::complex<var>& x2) {
  return internal::complex_divide(x1, x2);
}

}  // namespace math
}  // namespace stan
#endif
