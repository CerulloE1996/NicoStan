#ifndef STAN_MATH_REV_CORE_OPERATOR_MULTIPLICATION_HPP
#define STAN_MATH_REV_CORE_OPERATOR_MULTIPLICATION_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/rev/core/var.hpp>
#include <stan/math/rev/core/operator_addition.hpp>
#include <stan/math/rev/core/operator_subtraction.hpp>
#include <stan/math/rev/core/operator_plus_equal.hpp>
#include <stan/math/rev/core/operator_minus_equal.hpp>
#include <stan/math/rev/core/vv_vari.hpp>
#include <stan/math/rev/core/vd_vari.hpp>
#include <stan/math/prim/core/operator_multiplication.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/isinf.hpp>
#include <stan/math/prim/fun/isnan.hpp>

namespace stan {
namespace math {

namespace internal {
class multiply_vv_vari final : public op_vv_vari {
 public:
  multiply_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(avi->val_ * bvi->val_, avi, bvi) {}
  void chain() {
    avi_->adj_ += bvi_->val_ * adj_;
    bvi_->adj_ += avi_->val_ * adj_;
  }
};

class multiply_vd_vari final : public op_vd_vari {
 public:
  multiply_vd_vari(vari* avi, double b) : op_vd_vari(avi->val_ * b, avi, b) {}
  void chain() { avi_->adj_ += adj_ * bd_; }
};
}  // namespace internal

/**
 * Multiplication operator for two variables (C++).
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial x} (x * y) = y\f$, and
 *
 * \f$\frac{\partial}{\partial y} (x * y) = x\f$.
 *
   \f[
   \mbox{operator*}(x, y) =
   \begin{cases}
     xy & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{operator*}(x, y)}{\partial x} =
   \begin{cases}
     y & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{operator*}(x, y)}{\partial y} =
   \begin{cases}
     x & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of multiplying operands.
 */
__attribute__((always_inline)) inline var operator*(const var& a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_multiply>(a, b);
  }
  return {new internal::multiply_vv_vari(a.vi_.plain(), b.vi_.plain())};
#else
  return {new internal::multiply_vv_vari(a.vi_, b.vi_)};
#endif
}

/**
 * Multiplication operator for a variable and a scalar (C++).
 *
 * The partial derivative for the variable is
 *
 * \f$\frac{\partial}{\partial x} (x * c) = c\f$, and
 *
 * @tparam Arith An arithmetic type
 * @param a Variable operand.
 * @param b Scalar operand.
 * @return Variable result of multiplying operands.
 */
template <typename Arith, require_arithmetic_t<Arith>* = nullptr>
__attribute__((always_inline)) inline var operator*(const var& a, Arith b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_multiply>(a, b);
  }
  if (b == 1.0) {
    return a;
  }
  return {new internal::multiply_vd_vari(a.vi_.plain(), b)};
#else
  if (b == 1.0) {
    return a;
  }
  return {new internal::multiply_vd_vari(a.vi_, b)};
#endif
}

/**
 * Multiplication operator for a scalar and a variable (C++).
 *
 * The partial derivative for the variable is
 *
 * \f$\frac{\partial}{\partial y} (c * y) = c\f$.
 *
 * @tparam Arith An arithmetic type
 * @param a Scalar operand.
 * @param b Variable operand.
 * @return Variable result of multiplying the operands.
 */
template <typename Arith, require_arithmetic_t<Arith>* = nullptr>
__attribute__((always_inline)) inline var operator*(Arith a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_multiply>(a, b);
  }
  if (a == 1.0) {
    return b;
  }
  return {new internal::multiply_vd_vari(b.vi_.plain(), a)};
#else
  if (a == 1.0) {
    return b;
  }
  return {new internal::multiply_vd_vari(b.vi_, a)};  // by symmetry
#endif
}

/**
 * Return the product of std::complex<var> arguments.
 *
 * @param[in] x first argument
 * @param[in] y second argument
 * @return product of arguments
 */
inline std::complex<stan::math::var> operator*(
    const std::complex<stan::math::var>& x,
    const std::complex<stan::math::var>& y) {
  return internal::complex_multiply(x, y);
}

/**
 * Return the product of std::complex<double> and
 * std::complex<var> arguments.
 *
 * @param[in] x first argument
 * @param[in] y second argument
 * @return product of arguments
 */
inline std::complex<stan::math::var> operator*(
    const std::complex<double>& x, const std::complex<stan::math::var>& y) {
  return internal::complex_multiply(x, y);
}

/**
 * Return the product of std::complex<double> and
 * std::complex<var> arguments.
 *
 * @param[in] x first argument
 * @param[in] y second argument
 * @return product of arguments
 */
inline std::complex<stan::math::var> operator*(
    const std::complex<stan::math::var>& x, const std::complex<double>& y) {
  return internal::complex_multiply(x, y);
}

}  // namespace math
}  // namespace stan
#endif
