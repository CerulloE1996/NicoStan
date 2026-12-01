#ifndef STAN_MATH_REV_FUN_ATAN2_HPP
#define STAN_MATH_REV_FUN_ATAN2_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <array>
#include <stdexcept>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/atan2.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the principal value of the arc tangent, in radians, of
 * the first variable divided by the second (cmath).
 *
 * The partial derivatives are defined by
 *
 * \f$ \frac{\partial}{\partial x} \arctan \frac{x}{y} = \frac{y}{x^2 + y^2}\f$,
 * and
 *
 * \f$ \frac{\partial}{\partial y} \arctan \frac{x}{y} = \frac{-x}{x^2 +
 * y^2}\f$.
 *
 * @param a Numerator variable.
 * @param b Denominator variable.
 * @return The arc tangent of the fraction, in radians.
 */
inline var atan2(const var& a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_atan2>(a, b);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; here
  ////  one element, a var and a var)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("atan2", 1);
  return make_callback_var(
      std::atan2(a.val(), b.val()), [a, b](const auto& vi) mutable {
        const double av = a.val();
        const double bv = b.val();
        const double scale = vi.adj_ / (av * av + bv * bv);
        a.adj() += scale * bv;
        b.adj() -= scale * av;
      });
#else
  return make_callback_var(
      std::atan2(a.val(), b.val()), [a, b](const auto& vi) mutable {
        double a_sq_plus_b_sq = (a.val() * a.val()) + (b.val() * b.val());
        a.adj() += vi.adj_ * b.val() / a_sq_plus_b_sq;
        b.adj() += -vi.adj_ * a.val() / a_sq_plus_b_sq;
      });
#endif
}

/**
 * Return the principal value of the arc tangent, in radians, of
 * the first variable divided by the second scalar (cmath).
 *
 * The derivative with respect to the variable is
 *
 * \f$ \frac{d}{d x} \arctan \frac{x}{c} = \frac{c}{x^2 + c^2}\f$.
 *
 * @param a Numerator variable.
 * @param b Denominator scalar.
 * @return The arc tangent of the fraction, in radians.
 */
inline var atan2(const var& a, double b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_atan2>(a, b);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; here
  ////  one element, a var and a number)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("atan2", 1);
  return make_callback_var(
      std::atan2(a.val(), b), [a, b](const auto& vi) mutable {
        const double av = a.val();
        a.adj() += vi.adj_ * b / (av * av + b * b);
      });
#else
  return make_callback_var(
      std::atan2(a.val(), b), [a, b](const auto& vi) mutable {
        double a_sq_plus_b_sq = (a.val() * a.val()) + (b * b);
        a.adj() += vi.adj_ * b / a_sq_plus_b_sq;
      });
#endif
}

/**
 * Return the principal value of the arc tangent, in radians, of
 * the first scalar divided by the second variable (cmath).
 *
 * The derivative with respect to the variable is
 *
 * \f$ \frac{\partial}{\partial y} \arctan \frac{c}{y} = \frac{-c}{c^2 +
 y^2}\f$.
 *
 *
   \f[
   \mbox{atan2}(x, y) =
   \begin{cases}
     \arctan\left(\frac{x}{y}\right) & \mbox{if } -\infty\leq x \leq \infty,
 -\infty\leq y \leq \infty \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or
 } y = \textrm{NaN} \end{cases} \f]

   \f[
   \frac{\partial\, \mbox{atan2}(x, y)}{\partial x} =
   \begin{cases}
     \frac{y}{x^2+y^2} & \mbox{if } -\infty\leq x\leq \infty, -\infty\leq y \leq
 \infty \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{atan2}(x, y)}{\partial y} =
   \begin{cases}
     -\frac{x}{x^2+y^2} & \mbox{if } -\infty\leq x\leq \infty, -\infty\leq y
 \leq \infty \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y =
 \textrm{NaN} \end{cases} \f]
 *
 * @param a Numerator scalar.
 * @param b Denominator variable.
 * @return The arc tangent of the fraction, in radians.
 */
inline var atan2(double a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_atan2>(a, b);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; here
  ////  one element, a number and a var)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("atan2", 1);
  return make_callback_var(
      std::atan2(a, b.val()), [a, b](const auto& vi) mutable {
        const double bv = b.val();
        b.adj() -= vi.adj_ * a / (a * a + bv * bv);
      });
#else
  return make_callback_var(
      std::atan2(a, b.val()), [a, b](const auto& vi) mutable {
        double a_sq_plus_b_sq = (a * a) + (b.val() * b.val());
        b.adj() += -vi.adj_ * a / a_sq_plus_b_sq;
      });
#endif
}

template <typename Mat1, typename Mat2,
          require_any_var_matrix_t<Mat1, Mat2>* = nullptr,
          require_all_matrix_t<Mat1, Mat2>* = nullptr>
inline auto atan2(const Mat1& a, const Mat2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    check_matching_dims("atan2", "a", a, "b", b);
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<::nico::chunked_functions::atan2_run_by_chunks>(a, b);
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("atan2",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the named stop before any arena_t copy of a whole operand below, Rule 0: nothing bigger than
  ////  min(50, chunk_size) is copied before the error)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a.size()))) {
    throw std::domain_error(
        "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  if (!is_constant<Mat1>::value && !is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_a = a;
    arena_t<promote_scalar_t<var, Mat2>> arena_b = b;
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never
    ////  Stan's whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole
    ////  arena results is gone (25 Nov), here and in the five branches below; the copy of this file before the edit is
    ////  in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_a.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto atan2_val = atan2(arena_a.val(), arena_b.val());
    auto a_sq_plus_b_sq
        = to_arena((arena_a.val().array() * arena_a.val().array())
                   + (arena_b.val().array() * arena_b.val().array()));
    return make_callback_var(
        atan2(arena_a.val(), arena_b.val()),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_a.adj().array()
              += vi.adj().array() * arena_b.val().array() / a_sq_plus_b_sq;
          arena_b.adj().array()
              += -vi.adj().array() * arena_a.val().array() / a_sq_plus_b_sq;
        });
  } else if (!is_constant<Mat1>::value) {
    arena_t<promote_scalar_t<var, Mat1>> arena_a = a;
    arena_t<promote_scalar_t<double, Mat2>> arena_b = value_of(b);
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_a.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto a_sq_plus_b_sq
        = to_arena((arena_a.val().array() * arena_a.val().array())
                   + (arena_b.array() * arena_b.array()));

    return make_callback_var(
        atan2(arena_a.val(), arena_b),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_a.adj().array()
              += vi.adj().array() * arena_b.array() / a_sq_plus_b_sq;
        });
  } else if (!is_constant<Mat2>::value) {
    arena_t<promote_scalar_t<double, Mat1>> arena_a = value_of(a);
    arena_t<promote_scalar_t<var, Mat2>> arena_b = b;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_b.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto a_sq_plus_b_sq
        = to_arena((arena_a.array() * arena_a.array())
                   + (arena_b.val().array() * arena_b.val().array()));

    return make_callback_var(
        atan2(arena_a, arena_b.val()),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_b.adj().array()
              += -vi.adj().array() * arena_a.array() / a_sq_plus_b_sq;
        });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atan2>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atan2, false>(
          [](const auto&... nico_a) { return atan2(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return atan2(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename Scalar, typename VarMat,
          require_var_matrix_t<VarMat>* = nullptr,
          require_stan_scalar_t<Scalar>* = nullptr>
inline auto atan2(const Scalar& a, const VarMat& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<::nico::chunked_functions::atan2_run_by_chunks>(a, b);
  }
  auto nico_body_of_the_call = [&]() {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the named stop before any arena_t copy of a whole operand below, Rule 0)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(b.size()))) {
    throw std::domain_error(
        "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  if (!is_constant<Scalar>::value && !is_constant<VarMat>::value) {
    var arena_a = a;
    arena_t<promote_scalar_t<var, VarMat>> arena_b = b;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_b.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto atan2_val = atan2(arena_a.val(), arena_b.val());
    auto a_sq_plus_b_sq
        = to_arena((arena_a.val() * arena_a.val())
                   + (arena_b.val().array() * arena_b.val().array()));
    return make_callback_var(
        atan2(arena_a.val(), arena_b.val()),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_a.adj()
              += (vi.adj().array() * arena_b.val().array() / a_sq_plus_b_sq)
                     .sum();
          arena_b.adj().array()
              += -vi.adj().array() * arena_a.val() / a_sq_plus_b_sq;
        });
  } else if (!is_constant<Scalar>::value) {
    var arena_a = a;
    arena_t<promote_scalar_t<double, VarMat>> arena_b = value_of(b);
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_b.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto a_sq_plus_b_sq = to_arena((arena_a.val() * arena_a.val())
                                   + (arena_b.array() * arena_b.array()));

    return make_callback_var(
        atan2(arena_a.val(), arena_b),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_a.adj()
              += (vi.adj().array() * arena_b.array() / a_sq_plus_b_sq).sum();
        });
  } else if (!is_constant<VarMat>::value) {
    double arena_a = value_of(a);
    arena_t<promote_scalar_t<var, VarMat>> arena_b = b;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_b.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto a_sq_plus_b_sq = to_arena(
        (arena_a * arena_a) + (arena_b.val().array() * arena_b.val().array()));

    return make_callback_var(
        atan2(arena_a, arena_b.val()),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_b.adj().array() += -vi.adj().array() * arena_a / a_sq_plus_b_sq;
        });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atan2>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atan2, false>(
          [](const auto&... nico_a) { return atan2(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return atan2(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename VarMat, typename Scalar,
          require_var_matrix_t<VarMat>* = nullptr,
          require_stan_scalar_t<Scalar>* = nullptr>
inline auto atan2(const VarMat& a, const Scalar& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<::nico::chunked_functions::atan2_run_by_chunks>(a, b);
  }
  auto nico_body_of_the_call = [&]() {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the named stop before any arena_t copy of a whole operand below, Rule 0)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a.size()))) {
    throw std::domain_error(
        "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif

  if (!is_constant<VarMat>::value && !is_constant<Scalar>::value) {
    arena_t<promote_scalar_t<var, VarMat>> arena_a = a;
    var arena_b = b;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_a.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto atan2_val = atan2(arena_a.val(), arena_b.val());
    auto a_sq_plus_b_sq
        = to_arena((arena_a.val().array() * arena_a.val().array())
                   + (arena_b.val() * arena_b.val()));
    return make_callback_var(
        atan2(arena_a.val(), arena_b.val()),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_a.adj().array()
              += vi.adj().array() * arena_b.val() / a_sq_plus_b_sq;
          arena_b.adj()
              += -(vi.adj().array() * arena_a.val().array() / a_sq_plus_b_sq)
                      .sum();
        });
  } else if (!is_constant<VarMat>::value) {
    arena_t<promote_scalar_t<var, VarMat>> arena_a = a;
    double arena_b = value_of(b);
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_a.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto a_sq_plus_b_sq = to_arena(
        (arena_a.val().array() * arena_a.val().array()) + (arena_b * arena_b));

    return make_callback_var(
        atan2(arena_a.val(), arena_b),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_a.adj().array() += vi.adj().array() * arena_b / a_sq_plus_b_sq;
        });
  } else if (!is_constant<Scalar>::value) {
    arena_t<promote_scalar_t<double, VarMat>> arena_a = value_of(a);
    var arena_b = b;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_a.size()))) {
      throw std::domain_error(
          "auto-chunking: atan2 of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    auto a_sq_plus_b_sq = to_arena((arena_a.array() * arena_a.array())
                                   + (arena_b.val() * arena_b.val()));

    return make_callback_var(
        atan2(arena_a, arena_b.val()),
        [arena_a, arena_b, a_sq_plus_b_sq](auto& vi) mutable {
          arena_b.adj()
              += -(vi.adj().array() * arena_a.array() / a_sq_plus_b_sq).sum();
        });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atan2>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_atan2, false>(
          [](const auto&... nico_a) { return atan2(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return atan2(nico_a...); }(a, b));
    } else {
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
