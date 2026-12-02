#pragma once

#include <stan/math/prim/fun/acosh.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/prob/std_normal_log_qf.hpp>
#include <stan/math/prim/fun/logit.hpp>
#include <stan/math/prim/fun/Phi.hpp>
#include <stan/math/prim/fun/inv_Phi.hpp>
//// (cut GP1: stock's own gamma_p, gamma_q and their partials, rev/fun/gamma_p.hpp and rev/fun/gamma_q.hpp)
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_lower_inc_gamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/fun/is_inf.hpp>
#include <boost/math/special_functions/gamma.hpp>
//// (cut BF1: stock's own bessel_first_kind, bessel_second_kind, modified_bessel_first_kind, falling_factorial and
////  log_falling_factorial of numbers, and what their rev/fun partials call)
#include <stan/math/prim/fun/bessel_first_kind.hpp>
#include <stan/math/prim/fun/bessel_second_kind.hpp>
#include <stan/math/prim/fun/modified_bessel_first_kind.hpp>
#include <stan/math/prim/fun/falling_factorial.hpp>
#include <stan/math/prim/fun/log_falling_factorial.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
//// (cut MB2: stock's own lmultiply, modified_bessel_second_kind and rising_factorial of numbers)
#include <stan/math/prim/fun/lmultiply.hpp>
#include <stan/math/prim/fun/modified_bessel_second_kind.hpp>
#include <stan/math/prim/fun/rising_factorial.hpp>
//// (cut IB1: stock's own inc_beta and inv_inc_beta of numbers, and what their rev/fun partials call)
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv_inc_beta.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/hypergeometric_3F2.hpp>
//// (cut FM1: stock's own fdim, fmod, binary_log_loss and lmgamma of numbers, and digamma for lmgamma's partial)
#include <stan/math/prim/fun/fdim.hpp>
#include <stan/math/prim/fun/fmod.hpp>
#include <stan/math/prim/fun/binary_log_loss.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

//// -------------------------------------------------------------------------------------------------------------
//// The operations on numbers, one chunk at a time: forward into the operation's own values, reverse from its
//// own adjoints into its operands' (Stan's own functions on doubles and Stan's own derivatives, formula for
//// formula). Nothing is made here: every value goes into the operation's workspace, made once.
//// -------------------------------------------------------------------------------------------------------------

////
//// ---- Stan's functions on numbers (scalar Stan / std implementations on each element; hand-written SIMD
//// lives strictly in NicoSIMD behind nico_ calls) ---------------------------------------------------------------
////
namespace nico {
namespace chunked_var {
template <typename Unused>
struct kernel_nico_glm_packed_rm;
}  // namespace chunked_var
//// (cut SS3: the one calculator of a chunk's rows, functions/operands_of_a_function_run_by_chunks.hpp, declared here
////  for the GLM closings' tiles, which were a number of our own)
namespace chunked_functions {
__attribute__((noinline)) inline long rows_of_a_chunk_by_the_calculator(const long rows,
                                                                        const long bytes_of_a_row);
}  // namespace chunked_functions
}  // namespace nico

namespace nico {
namespace auto_chunking {
namespace each {

//// (Stan's log_sum_exp of two numbers; operations.hpp binaryExpr uses scalar functor)
struct log_sum_exp_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::log_sum_exp(a, b);

      }

};
//// (cut PW3: Stan's own hypot, multiply_log and log_inv_logit_diff of two numbers, the values of their two-operand
////  kernels, as log_sum_exp_of_two above)
struct hypot_of_two {

      double operator()(const double a,
                        const double b) const {

            return std::hypot(a, b);

      }

};
struct multiply_log_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::multiply_log(a, b);

      }

};
struct log_inv_logit_diff_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::log_inv_logit_diff(a, b);

      }

};
//// (cut PW4: Stan's own atan2 and lbeta of two numbers, as PW3's)
struct atan2_of_two {

      double operator()(const double a,
                        const double b) const {

            return std::atan2(a, b);

      }

};
struct lbeta_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::lbeta(a, b);

      }

};
//// (cut PW5: Stan's own log_diff_exp of two numbers)
struct log_diff_exp_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::log_diff_exp(a, b);

      }

};
//// (cut PW6: Stan's own log_rising_factorial and owens_t of two numbers)
struct log_rising_factorial_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::log_rising_factorial(a, b);

      }

};
struct owens_t_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::owens_t(a, b);

      }

};
//// (cut PW8: Stan's own beta of two numbers)
struct beta_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::beta(a, b);

      }

};
//// (cut GP1: Stan's own gamma_p and gamma_q of two numbers, and stock 2.6.2 rev/fun's own partials of each: gamma_p's
////  vv, vd and dv chains share one rule, NaN where a or b is infinite (stock sets NaN, adding NaN gives NaN), none
////  where |b / a| > 10, else grad_reg_lower_inc_gamma(a, b) in a and exp(-b + (a - 1) log b - lgamma(a)) in b;
////  gamma_q's, grad_reg_inc_gamma(a, b, tgamma(a), digamma(a)) in a and -gamma_p_derivative(a, b) in b)
struct gamma_p_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::gamma_p(a, b);

      }

};
struct gamma_q_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::gamma_q(a, b);

      }

};
struct gamma_p_partial_in_a {

      double operator()(const double a,
                        const double b) const {

            if (stan::math::is_inf(a) || stan::math::is_inf(b)) return stan::math::NOT_A_NUMBER;
            if (std::fabs(b / a) > 10) return 0.0;
            return stan::math::grad_reg_lower_inc_gamma(a, b);

      }

};
struct gamma_p_partial_in_b {

      double operator()(const double a,
                        const double b) const {

            if (stan::math::is_inf(a) || stan::math::is_inf(b)) return stan::math::NOT_A_NUMBER;
            if (std::fabs(b / a) > 10) return 0.0;
            return std::exp(-b + (a - 1.0) * std::log(b) - stan::math::lgamma(a));

      }

};
struct gamma_q_partial_in_a {

      double operator()(const double a,
                        const double b) const {

            return stan::math::grad_reg_inc_gamma(a, b, stan::math::tgamma(a), stan::math::digamma(a));

      }

};
struct gamma_q_partial_in_b {

      double operator()(const double a,
                        const double b) const {

            return -boost::math::gamma_p_derivative(a, b);

      }

};
//// (cut BF1: Stan's own value of each of the five of two numbers, an integer operand cast back to the exact int
////  column_of read it as; the extra call each stock rev/fun partial makes: J_{v+1}(z), Y_{v+1}(z), I_{v-1}(z); and
////  log_falling_factorial's partials, NaN where a or b is NaN (stock sets NaN, adding NaN gives NaN))
struct bessel_first_kind_of_two {

      double operator()(const double v,
                        const double z) const {

            return stan::math::bessel_first_kind(static_cast<int>(v), z);

      }

};
struct bessel_first_kind_of_v_plus_one {

      double operator()(const double v,
                        const double z) const {

            return stan::math::bessel_first_kind(static_cast<int>(v) + 1, z);

      }

};
struct bessel_second_kind_of_two {

      double operator()(const double v,
                        const double z) const {

            return stan::math::bessel_second_kind(static_cast<int>(v), z);

      }

};
struct bessel_second_kind_of_v_plus_one {

      double operator()(const double v,
                        const double z) const {

            return stan::math::bessel_second_kind(static_cast<int>(v) + 1, z);

      }

};
struct modified_bessel_first_kind_of_two {

      double operator()(const double v,
                        const double z) const {

            return stan::math::modified_bessel_first_kind(static_cast<int>(v), z);

      }

};
struct modified_bessel_first_kind_of_v_minus_one {

      double operator()(const double v,
                        const double z) const {

            return stan::math::modified_bessel_first_kind(static_cast<int>(v) - 1, z);

      }

};
struct falling_factorial_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::falling_factorial(a, static_cast<int>(b));

      }

};
struct log_falling_factorial_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::log_falling_factorial(a, b);

      }

};
struct log_falling_factorial_partial_in_a {

      double operator()(const double a,
                        const double b) const {

            if (stan::math::is_any_nan(a, b)) return stan::math::NOT_A_NUMBER;
            return stan::math::digamma(a + 1) - stan::math::digamma(a - b + 1);

      }

};
struct log_falling_factorial_partial_in_b {

      double operator()(const double a,
                        const double b) const {

            if (stan::math::is_any_nan(a, b)) return stan::math::NOT_A_NUMBER;
            return stan::math::digamma(a - b + 1);

      }

};
//// (cut MB2: Stan's own value of lmultiply, modified_bessel_second_kind and rising_factorial of two numbers, an int
////  operand cast back to the exact int; K_{v-1}(z), the extra call of stock's modified_bessel_second_kind partial)
struct lmultiply_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::lmultiply(a, b);

      }

};
struct modified_bessel_second_kind_of_two {

      double operator()(const double v,
                        const double z) const {

            return stan::math::modified_bessel_second_kind(static_cast<int>(v), z);

      }

};
struct modified_bessel_second_kind_of_v_minus_one {

      double operator()(const double v,
                        const double z) const {

            return stan::math::modified_bessel_second_kind(static_cast<int>(v) - 1, z);

      }

};
struct rising_factorial_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::rising_factorial(a, static_cast<int>(b));

      }

};
//// (cut FM1: Stan's own value of fdim, fmod, binary_log_loss and lmgamma of two numbers, an int operand cast back)
struct fdim_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::fdim(a, b);

      }

};
struct fmod_of_two {

      double operator()(const double a,
                        const double b) const {

            return stan::math::fmod(a, b);

      }

};
struct binary_log_loss_of_two {

      double operator()(const double y,
                        const double y_hat) const {

            return stan::math::binary_log_loss(static_cast<int>(y), y_hat);

      }

};
struct lmgamma_of_two {

      double operator()(const double k,
                        const double x) const {

            return stan::math::lmgamma(static_cast<int>(k), x);

      }

};
//// (cut FM2: forward value of Stock 2.6.2 prim/fun/binomial_coefficient_log.hpp)
struct binomial_coefficient_log_of_two {

      double operator()(const double n,
                        const double k) const {

            return stan::math::binomial_coefficient_log(n, k);

      }

};
//// (cut FM3: forward values of Stock 2.6.2 rev/fun/pow.hpp and rev/fun/ldexp.hpp)
struct pow_of_two {

      double operator()(const double base,
                        const double exponent) const {

            return std::pow(base, exponent);

      }

};
struct ldexp_of_two {

      double operator()(const double a,
                        const double b) const {

            return std::ldexp(a, static_cast<int>(b));

      }

};
//// (its derivative in a: inv_logit(a - b); with_one: 1 where a and b are both -inf)
template <bool with_one>
struct inv_logit_of_difference {

      double operator()(const double a,
                        const double b) const {

            if (with_one && a == stan::math::NEGATIVE_INFTY && b == stan::math::NEGATIVE_INFTY) return 1.0;
            return stan::math::inv_logit(a - b);

      }

};
//// (Stan's own check of log1p and log1m first: its own error at the first number outside the domain)
template <typename X>
inline auto log1p_checked(const X& x) {

      return x.unaryExpr([](const double v) {
            if (__builtin_expect(!(v >= -1.0), 0)) return stan::math::log1p(v);
            return std::log1p(v);
      });

}
template <typename X>
inline auto log1m_checked(const X& x) {

      if (!((x <= 1.0).all())) {
            for (long i = 0; i < x.size(); i++) (void)stan::math::log1m(x.coeff(i));
      }
      return x.unaryExpr([](const double v) { return stan::math::log1m(v); });

}
template <typename X>
inline auto acosh_checked(const X& x) {

      if (!((x >= 1.0).all())) {
            for (long i = 0; i < x.size(); i++) (void)stan::math::acosh(x.coeff(i));
      }
      return x.unaryExpr([](const double v) { return std::acosh(v); });

}
template <typename X>
inline auto atanh_checked(const X& x) {

      if (!(((x >= -1.0) && (x <= 1.0)).all())) {
            for (long i = 0; i < x.size(); i++) (void)stan::math::atanh(x.coeff(i));
      }
      return x.unaryExpr([](const double v) { return std::atanh(v); });

}

}  // namespace each

}  // namespace auto_chunking
}  // namespace nico

namespace nico {
namespace auto_chunking {

using values_t = Eigen::Map<Eigen::Array<double, -1, 1>>;

////
//// ---- One operand, its rows kept: exp, log, log1p, inv_logit, Phi, square, ... -----------------------------------
////
inline bool call_reverse_ignores_operand_0(const int name) {

      switch (static_cast<::nico::chunked_var::call>(name)) {
      case ::nico::chunked_var::call::of_minus:
      case ::nico::chunked_var::call::of_an_index:
      case ::nico::chunked_var::call::of_to_vector:
      case ::nico::chunked_var::call::of_exp:
      case ::nico::chunked_var::call::of_expm1:
      case ::nico::chunked_var::call::of_inv_logit:
      case ::nico::chunked_var::call::of_inv_Phi:
      case ::nico::chunked_var::call::of_tan:
      case ::nico::chunked_var::call::of_sqrt:
      case ::nico::chunked_var::call::of_inv:
      case ::nico::chunked_var::call::of_nico_exp:
      case ::nico::chunked_var::call::of_nico_expm1:
      case ::nico::chunked_var::call::of_nico_inv_logit:
      case ::nico::chunked_var::call::of_nico_inv_Phi:
      case ::nico::chunked_var::call::of_nico_tanh:
      case ::nico::chunked_var::call::of_nico_sqrt:
            return true;
      default:
            return false;
      }

}
template <typename Function>
struct kernel_of_one_operand {

      static constexpr bool exists = true;
      //// (each row of the result from the same row of the operand only)
      static constexpr bool pointwise_of_one = true;
      //// (its function: its values and adjoints of a column, read by a chain of arithmetic that ends in it)
      using function = Function;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return (is_a_column_of_var<Plain>::value
                    || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                    || std::is_same<Plain, std::vector<stan::math::var>>::value)
                   && n == 1 && is_cut(o[0]) && o[0].cols == 1;

      }
      static long choose(operation& op) {

            op.forward = &forward;
            op.reverse = &reverse;
            op.forward_is_pointwise_of_one = true;
            return 0;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const column_t x(column_of(op, 0, b, n, true), n);
            values_t y(op.values.data(), n);
            Function::values(x, y);

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            if (!adjoints_go_to(op, 0)) return;
            const double* const x_ptr
                = call_reverse_ignores_operand_0(op.name)
                  ? op.values.data()
                  : column_of(op, 0, b, n, false);
            const column_t x(x_ptr, n);
            const column_t y(op.values.data(), n);
            const column_t a(op.adjoints.data(), n);
            Function::adjoints(op, b, n, x, y, a);

      }

};

#define NICO_ONE_OPERAND(name, value_of_x, adjoint_of_x)                                                        \
      struct values_of_##name {                                                                                 \
            template <typename X, typename Y>                                                                   \
            static void values(const X& x,                                                                      \
                               Y& y) {                                                                          \
                  y = value_of_x;                                                                               \
            }                                                                                                   \
            static double scalar_adjoint(const double input,                                                  \
                                         const double output,                                                 \
                                         const double incoming) {                                             \
                  const column_t x(&input, 1);                                                                 \
                  const column_t y(&output, 1);                                                                \
                  const column_t a(&incoming, 1);                                                              \
                  (void)x; (void)y;                                                                           \
                  return (adjoint_of_x).coeff(0);                                                              \
            }                                                                                                 \
            static constexpr bool ends_a_chain = true;                                                          \
            template <typename X, typename Y, typename A, typename D>                                           \
            static void adjoint_into(const X& x,                                                                \
                                     const Y& y,                                                                \
                                     const A& a,                                                                \
                                     D& d) {                                                                    \
                  (void)x;                                                                                      \
                  (void)y;                                                                                      \
                  d = adjoint_of_x;                                                                             \
            }                                                                                                   \
            template <typename X, typename Y, typename A>                                                       \
            static void adjoints(operation& op,                                                                 \
                                 const long b,                                                                  \
                                 const long n,                                                                  \
                                 const X& x,                                                                    \
                                 const Y& y,                                                                    \
                                 const A& a) {                                                                  \
                  (void)x;                                                                                      \
                  (void)y;                                                                                      \
                  add_into_the_operand(op, 0, b, n, adjoint_of_x);                                              \
            }                                                                                                   \
      };                                                                                                        \
      template <>                                                                                               \
      struct kernel_of<::nico::chunked_var::call::of_##name> : kernel_of_one_operand<values_of_##name> {};

template <typename X>
inline auto each_exp(const X& x) {

      return x.unaryExpr([](const double v) { return std::exp(v); });

}
template <typename X>
inline auto each_log(const X& x) {

      return x.unaryExpr([](const double v) { return std::log(v); });

}

#define NICO_EACH(f) unaryExpr([](const double v) { return f; })

NICO_ONE_OPERAND(exp, each_exp(x), a * y)
NICO_ONE_OPERAND(log, each_log(x), a / x)
NICO_ONE_OPERAND(log1p, each::log1p_checked(x), a / (1.0 + x))
NICO_ONE_OPERAND(log1m, each::log1m_checked(x), -a / (1.0 - x))
NICO_ONE_OPERAND(log1m_exp, x.NICO_EACH(stan::math::log1m_exp(v)), -a / (-x).NICO_EACH(std::expm1(v)))
NICO_ONE_OPERAND(expm1, x.NICO_EACH(std::expm1(v)), a * (y + 1.0))
//// (cut PW1: stock 2.6.2 rev/fun/inv_cloglog.hpp :30-34, its value inv_cloglog(a.val()) and its partial precomp_exp =
////  exp(a.val() - exp(a.val())), times vi.adj(); rev/fun/exp2.hpp :40-41, std::exp2(a.val()) and vi.adj() * vi.val() *
////  LOG_TWO; rev/fun/log2.hpp :45-47, log2(a.val()) and vi.adj() / (LOG_TWO * a.val()). Before, these three ran
////  kernel_of_a_pointwise_function_by_stans_own_body, Stan's call on vars an element)
NICO_ONE_OPERAND(inv_cloglog, x.NICO_EACH(stan::math::inv_cloglog(v)), a * (x - x.NICO_EACH(std::exp(v))).NICO_EACH(std::exp(v)))
NICO_ONE_OPERAND(exp2, x.NICO_EACH(std::exp2(v)), a * y * stan::math::LOG_TWO)
NICO_ONE_OPERAND(log2, x.NICO_EACH(std::log2(v)), a / (stan::math::LOG_TWO * x))
//// (cut PW2: stock 2.6.2 rev/fun's own value and partial, as PW1: cbrt.hpp :39 vi.adj() / (3.0 * vi.val() * vi.val());
////  log10.hpp :50-51 vi.adj() / (LOG_TEN * a.val()); erf.hpp :49-51 vi.adj() * precomp_erf, precomp_erf =
////  TWO_OVER_SQRT_PI * exp(-a.val() * a.val()); digamma.hpp :21 vi.adj() * trigamma(a.val()); tgamma.hpp :50
////  vi.adj() * vi.val() * digamma(a.val()))
NICO_ONE_OPERAND(cbrt, x.NICO_EACH(stan::math::cbrt(v)), a / (3.0 * y * y))
NICO_ONE_OPERAND(log10, x.NICO_EACH(std::log10(v)), a / (stan::math::LOG_TEN * x))
NICO_ONE_OPERAND(erf, x.NICO_EACH(stan::math::erf(v)), a * (stan::math::TWO_OVER_SQRT_PI * each_exp(-x * x)))
NICO_ONE_OPERAND(digamma, x.NICO_EACH(stan::math::digamma(v)), a * x.NICO_EACH(stan::math::trigamma(v)))
NICO_ONE_OPERAND(tgamma, x.NICO_EACH(stan::math::tgamma(v)), a * y * x.NICO_EACH(stan::math::digamma(v)))
//// (cut PW7: stock 2.6.2 rev/fun's own value and partial: inv_erfc.hpp, a -= adj * exp(LOG_SQRT_PI - LOG_TWO +
////  square(value)); lambert_w.hpp, a += adj / (a + exp(value)) for lambert_w0 and lambert_wm1)
NICO_ONE_OPERAND(inv_erfc, x.NICO_EACH(stan::math::inv_erfc(v)),
                 -(a * (stan::math::LOG_SQRT_PI - stan::math::LOG_TWO + y * y).NICO_EACH(std::exp(v))))
NICO_ONE_OPERAND(lambert_w0, x.NICO_EACH(stan::math::lambert_w0(v)), a / (x + y.NICO_EACH(std::exp(v))))
NICO_ONE_OPERAND(lambert_wm1, x.NICO_EACH(stan::math::lambert_wm1(v)), a / (x + y.NICO_EACH(std::exp(v))))
NICO_ONE_OPERAND(inv_logit, x.NICO_EACH(stan::math::inv_logit(v)), a * y * (1.0 - y))
NICO_ONE_OPERAND(log_inv_logit, x.NICO_EACH(stan::math::log_inv_logit(v)),
                 a * (-x).NICO_EACH(stan::math::inv_logit(v)))
NICO_ONE_OPERAND(log1m_inv_logit, x.NICO_EACH(stan::math::log1m_inv_logit(v)),
                 -a * x.NICO_EACH(stan::math::inv_logit(v)))
NICO_ONE_OPERAND(log1p_exp, x.NICO_EACH(stan::math::log1p_exp(v)), a * x.NICO_EACH(stan::math::inv_logit(v)))
NICO_ONE_OPERAND(Phi, x.NICO_EACH(stan::math::Phi(v)),
                 a * stan::math::INV_SQRT_TWO_PI * each_exp(-0.5 * x.square()))
//// (cut OK1: Stan's rev Phi_approx, rev/fun/Phi_approx.hpp: its own value f = inv_logit(0.07056 a av_squared +
////  1.5976 a), av_squared = a a, and its adjoint adj * da, da = f (1 - f) (3.0 * 0.07056 * av_squared + 1.5976))
NICO_ONE_OPERAND(Phi_approx, x.NICO_EACH(stan::math::inv_logit(0.07056 * v * (v * v) + 1.5976 * v)),
                 a * (y * (1.0 - y) * (3.0 * 0.07056 * x.square() + 1.5976)))
NICO_ONE_OPERAND(erfc, x.NICO_EACH(stan::math::erfc(v)),
                 -a * (stan::math::TWO_OVER_SQRT_PI * each_exp(-x.square())))
//// (Stan's logit: log(u / (1 - u)); cut OK1: its rev adjoint adj * denom, denom = 1.0 / (u - square(u)))
NICO_ONE_OPERAND(logit, x.NICO_EACH(stan::math::logit(v)), a * (1.0 / (x - x.square())))
NICO_ONE_OPERAND(lgamma, x.NICO_EACH(stan::math::lgamma(v)), a * x.NICO_EACH(stan::math::digamma(v)))
NICO_ONE_OPERAND(square, x.square(), 2.0 * a * x)
//// (cut SQ1: rev/fun/sqrt.hpp :46-49 adds adj / (2 v) only where v != 0.0; (0.5 a) / y is that number, both exact
////  scalings)
#ifdef NICO_HAND_WRITTEN_SIMD
NICO_ONE_OPERAND(sqrt, x.sqrt(), (y != 0.0).select(0.5 * a / y, 0.0))
#else
NICO_ONE_OPERAND(sqrt, x.NICO_EACH(std::sqrt(v)), (y != 0.0).select(0.5 * a / y, 0.0))
#endif
//// (cut OK1: inv's rev adjoint -(adj / square(a)); inv_sqrt's -(0.5 adj / (a sqrt(a))). inv_square here is a container
////  call, prim's inv(square(x)), two nodes an element: the inverse's -(adj / (s s)) into s = x x, then square's
////  s.adj * 2.0 * x; a scalar call is the scalar backbone's own -(2 adj / (a a a)), operations_piece_05)
NICO_ONE_OPERAND(inv, x.inverse(), -a / x.square())
#ifdef NICO_HAND_WRITTEN_SIMD
NICO_ONE_OPERAND(inv_sqrt, x.sqrt().inverse(), -0.5 * a * y / x)
#else
NICO_ONE_OPERAND(inv_sqrt, x.NICO_EACH(1.0 / std::sqrt(v)), -0.5 * a / (x * x.NICO_EACH(std::sqrt(v))))
#endif
NICO_ONE_OPERAND(inv_square, x.square().inverse(), (-(a / (x.square() * x.square()))) * 2.0 * x)
//// (cut AB1: stock's fabs, rev/fun/fabs.hpp :52-61: adj for a > 0, -adj for a < 0, none for 0, NOT_A_NUMBER for a NaN;
////  Eigen's sign of a NaN is 0, so the scalar table's own form, piece_05's of_abs)
// NICO_ONE_OPERAND(abs, x.abs(), a * x.sign())
NICO_ONE_OPERAND(abs, x.abs(),
                 a * x.NICO_EACH(v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : (v == 0.0 ? 0.0 : stan::math::NOT_A_NUMBER))))
NICO_ONE_OPERAND(minus, -x, -a)
NICO_ONE_OPERAND(tanh, x.NICO_EACH(std::tanh(v)), a / x.NICO_EACH(std::cosh(v)).square())
NICO_ONE_OPERAND(sinh, x.NICO_EACH(std::sinh(v)), a * x.NICO_EACH(std::cosh(v)))
NICO_ONE_OPERAND(cosh, x.NICO_EACH(std::cosh(v)), a * x.NICO_EACH(std::sinh(v)))
#ifdef NICO_HAND_WRITTEN_SIMD
NICO_ONE_OPERAND(asinh, x.NICO_EACH(std::asinh(v)), a / (x.square() + 1.0).sqrt())
NICO_ONE_OPERAND(acosh, each::acosh_checked(x), a / (x.square() - 1.0).sqrt())
#else
//// (Stan's own reverse on a var: one std::sqrt an element)
NICO_ONE_OPERAND(asinh, x.NICO_EACH(std::asinh(v)), a / x.NICO_EACH(std::sqrt(v * v + 1.0)))
NICO_ONE_OPERAND(acosh, each::acosh_checked(x), a / x.NICO_EACH(std::sqrt(v * v - 1.0)))
#endif
NICO_ONE_OPERAND(atanh, each::atanh_checked(x), a / (1.0 - x.square()))
NICO_ONE_OPERAND(sin, x.NICO_EACH(std::sin(v)), a * x.NICO_EACH(std::cos(v)))
NICO_ONE_OPERAND(cos, x.NICO_EACH(std::cos(v)), -a * x.NICO_EACH(std::sin(v)))
NICO_ONE_OPERAND(tan, x.NICO_EACH(std::tan(v)), a * (1.0 + y.square()))
#ifdef NICO_HAND_WRITTEN_SIMD
NICO_ONE_OPERAND(asin, x.NICO_EACH(std::asin(v)), a / (1.0 - x.square()).sqrt())
NICO_ONE_OPERAND(acos, x.NICO_EACH(std::acos(v)), -a / (1.0 - x.square()).sqrt())
#else
//// (Stan's own reverse on a var: one std::sqrt an element)
NICO_ONE_OPERAND(asin, x.NICO_EACH(std::asin(v)), a / x.NICO_EACH(std::sqrt(1.0 - v * v)))
NICO_ONE_OPERAND(acos, x.NICO_EACH(std::acos(v)), -a / x.NICO_EACH(std::sqrt(1.0 - v * v)))
#endif
NICO_ONE_OPERAND(atan, x.NICO_EACH(std::atan(v)), a / (1.0 + x.square()))
NICO_ONE_OPERAND(inv_Phi, x.NICO_EACH(stan::math::inv_Phi(v)),
                 a * stan::math::SQRT_TWO_PI / each_exp(-0.5 * y.square()))
//// (cut ZS6 d: stock 2.6.2 has rev/prob/std_normal_log_qf.hpp, one callback, :24-30; the old note here said it had
////  none. This line is that callback an element, std::exp and std::log an element as stock's scalar callback on each
////  element of a column: vi_sign exp(log_p + log(adj vi_sign) - NEG_LOG_SQRT_TWO_PI + 0.5 square(res)). So it is A1 too)
NICO_ONE_OPERAND(std_normal_log_qf, x.NICO_EACH(stan::math::std_normal_log_qf(v)),
                 a.NICO_EACH(stan::math::sign(v))
                     * each_exp(x + each_log(a * a.NICO_EACH(stan::math::sign(v)))
                                - stan::math::NEG_LOG_SQRT_TWO_PI + 0.5 * y.square()))
//// (the rounding functions: piecewise constant, so their adjoints are 0)
NICO_ONE_OPERAND(ceil, x.NICO_EACH(std::ceil(v)), a.NICO_EACH(((void)v, 0.0)))
NICO_ONE_OPERAND(floor, x.NICO_EACH(std::floor(v)), a.NICO_EACH(((void)v, 0.0)))
NICO_ONE_OPERAND(round, x.NICO_EACH(std::round(v)), a.NICO_EACH(((void)v, 0.0)))
NICO_ONE_OPERAND(trunc, x.NICO_EACH(std::trunc(v)), a.NICO_EACH(((void)v, 0.0)))

template <typename Function>
struct function_adjoint_uses_output : std::true_type {};
template <typename Function>
struct function_adjoint_uses_input : std::true_type {};

#define NICO_ADJOINT_NO_OUTPUT(name)                                                                           \
      template <> struct function_adjoint_uses_output<values_of_##name> : std::false_type {};
#define NICO_ADJOINT_NO_INPUT(name)                                                                            \
      template <> struct function_adjoint_uses_input<values_of_##name> : std::false_type {};

NICO_ADJOINT_NO_OUTPUT(log)
NICO_ADJOINT_NO_OUTPUT(log1p)
NICO_ADJOINT_NO_OUTPUT(log1m)
NICO_ADJOINT_NO_OUTPUT(log1m_exp)
NICO_ADJOINT_NO_OUTPUT(log_inv_logit)
NICO_ADJOINT_NO_OUTPUT(log1m_inv_logit)
NICO_ADJOINT_NO_OUTPUT(log1p_exp)
NICO_ADJOINT_NO_OUTPUT(Phi)
NICO_ADJOINT_NO_OUTPUT(erfc)
NICO_ADJOINT_NO_OUTPUT(logit)
NICO_ADJOINT_NO_OUTPUT(lgamma)
NICO_ADJOINT_NO_OUTPUT(square)
NICO_ADJOINT_NO_OUTPUT(abs)
NICO_ADJOINT_NO_OUTPUT(minus)
NICO_ADJOINT_NO_OUTPUT(tanh)
NICO_ADJOINT_NO_OUTPUT(sinh)
NICO_ADJOINT_NO_OUTPUT(cosh)
NICO_ADJOINT_NO_OUTPUT(asinh)
NICO_ADJOINT_NO_OUTPUT(acosh)
NICO_ADJOINT_NO_OUTPUT(atanh)
NICO_ADJOINT_NO_OUTPUT(sin)
NICO_ADJOINT_NO_OUTPUT(cos)
NICO_ADJOINT_NO_OUTPUT(asin)
NICO_ADJOINT_NO_OUTPUT(acos)
NICO_ADJOINT_NO_OUTPUT(atan)
NICO_ADJOINT_NO_OUTPUT(ceil)
NICO_ADJOINT_NO_OUTPUT(floor)
NICO_ADJOINT_NO_OUTPUT(round)
NICO_ADJOINT_NO_OUTPUT(trunc)

NICO_ADJOINT_NO_INPUT(exp)
NICO_ADJOINT_NO_INPUT(expm1)
NICO_ADJOINT_NO_INPUT(inv_logit)
NICO_ADJOINT_NO_INPUT(sqrt)
NICO_ADJOINT_NO_INPUT(inv)
NICO_ADJOINT_NO_INPUT(minus)
NICO_ADJOINT_NO_INPUT(tan)
NICO_ADJOINT_NO_INPUT(inv_Phi)
NICO_ADJOINT_NO_INPUT(ceil)
NICO_ADJOINT_NO_INPUT(floor)
NICO_ADJOINT_NO_INPUT(round)
NICO_ADJOINT_NO_INPUT(trunc)

#undef NICO_ADJOINT_NO_OUTPUT
#undef NICO_ADJOINT_NO_INPUT
//// (Stan's v[idx]: operand 0 read at the rows of the index, its adjoints back to those rows)
NICO_ONE_OPERAND(an_index, x, a)
//// (the rows read gathered straight into its values, never into its workspace first and copied)
template <>
inline void kernel_of_one_operand<values_of_an_index>::forward(operation& op,
                                                               const long b,
                                                               const long n) {

      double* y = op.values.data();
      //// (each row of the source asked once: its values at those rows, then each of its own at its place)
      if (op.source_rows_given_once) {
            const long u = op.counts_of_the_sources[0];
            const double* const x = column_of_into(op, 0, b, u, true, op.gathered.col(0).data());
            const long* const rl = op.source_run_lengths;
            if (rl != nullptr) {
                  long pos = 0;
                  for (long k = 0; k < u; k++) {
                        const double v = x[k];
                        const long cnt = rl[k];
                        for (long t = 0; t < cnt; t++) y[pos++] = v;
                  }
                  return;
            }
            const long* const place = op.places_in_the_source;
            for (long i = 0; i < n; i++) y[i] = x[place[i]];
            return;
      }
      const double* x = column_of_into(op, 0, b, n, true, y);
      if (x != y) std::memcpy(y, x, n * sizeof(double));

}
//// (where a plan has it hold the adjoints of the vector it reads, they are that vector's own: marked written)
template <>
inline void kernel_of_one_operand<values_of_an_index>::reverse(operation& op,
                                                               const long b,
                                                               const long n) {

      //// (cut G12s: the shared-buffer path below marks its source's adjoints written without add_into_the_operand*:
      ////  the same stop in a loop chunk's seeded pass; cut G12c, a clone by its own index; cut G12p:
      ////  the record it marks, first, by its own place in its own list; the other path goes through add_into_the_operand)
      operation* const first = op.helds_in_the_plan[0];
      if (first != nullptr && first->adjoints.data() == op.adjoints.data()) {
            if (off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations) {
                  const long taken_at = first->index_in_its_list;
                  const long taken_before = first->in_the_clones ? off_tls_aux().c09_clones_at_open
                                                                 : off_tls_aux().c09_pool_at_open;
                  if (taken_at >= 0 && taken_at < taken_before) {
                        never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the chunk"
                                            " (its rows are not in the slot's table yet)",
                                            taken_at);
                  }
            }
            first->written = true;
            return;
      }
      if (!has_adjoints(op.operands[0])) return;
      //// (each row of the source asked once: the adjoints of its rows added at their places, then given)
      if (op.source_rows_given_once) {
            const long u = op.counts_of_the_sources[0];
            double* const sum = op.scratch.col(0).data();
            const double* const a = op.adjoints.data();
            const long* const rl = op.source_run_lengths;
            if (rl != nullptr) {
                  long pos = 0;
                  for (long k = 0; k < u; k++) {
                        double acc = 0.0;
                        const long cnt = rl[k];
                        for (long t = 0; t < cnt; t++) acc += a[pos++];
                        sum[k] = acc;
                  }
                  add_into_the_operand(op, 0, b, u, column_t(sum, u));
                  return;
            }
            const long* const place = op.places_in_the_source;
            std::fill(sum, sum + u, 0.0);
            for (long i = 0; i < n; i++) sum[place[i]] += a[i];
            add_into_the_operand(op, 0, b, u, column_t(sum, u));
            return;
      }
      add_into_the_operand(op, 0, b, n, column_t(op.adjoints.data(), n));

}

#undef NICO_ONE_OPERAND

////
//// ---- NicoSIMD's nico_ functions of one operand: NicoSIMD's own kernels on the chunk's numbers (forward into the
//// operation's values; reverse: dx = dy f'(x) into the first column of its scratch, then into the operand's) ----------
////
template <typename K>
struct values_of_a_kernel_of_NicoSIMD {

      template <typename X, typename Y>
      static void values(const X& x,
                         Y& y) {

            K::value(x.data(), y.data(), static_cast<int>(x.size()));

      }
      template <typename X, typename Y, typename A>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const X& x,
                           const Y& y,
                           const A& a) {

            //// (cut G12s: the two writes below go straight into a held operation's adjoints, not
            ////  through add_into_the_operand*: the same stop in a loop chunk's seeded pass; cut G12c, a clone by its own
            ////  index; cut G12p: the record WRITTEN, the plan's bind when there is one, else
            ////  held_by(o0), by its own place in its own list)
            operation* const in_the_plan = op.helds_in_the_plan[0] != nullptr
                ? op.helds_in_the_plan[0] : op.operands[0].held_in_the_plan;
            {
                  const operand& o = op.operands[0];
                  if (off_tls_aux().c09_seeded_pass_of_the_evaluation == state_of_this_thread().evaluations
                      && (in_the_plan != nullptr || o.kind == held_operation || o.kind == held_clone)) {
                        const operation& written = in_the_plan != nullptr ? *in_the_plan : held_by(o);
                        const long taken_at = written.index_in_its_list;
                        const long taken_before = written.in_the_clones ? off_tls_aux().c09_clones_at_open
                                                                        : off_tls_aux().c09_pool_at_open;
                        if (taken_at >= 0 && taken_at < taken_before) {
                              never_run_unchunked("a loop chunk's seeded pass adds into an operation taken before the"
                                                  " chunk (its rows are not in the slot's table yet)",
                                                  taken_at);
                        }
                  }
            }
            if (in_the_plan != nullptr && !in_the_plan->written && in_the_plan->adjoints.rows() >= n) {
                  K::derivative(x.data(), y.data(), a.data(), in_the_plan->adjoints.data(),
                                static_cast<int>(n));
                  in_the_plan->written = true;
                  return;
            }
            const operand& o0 = op.operands[0];
            if (in_the_plan == nullptr && (o0.kind == held_operation || o0.kind == held_clone)) {
                  operation& held = held_by(o0);
                  if (!held.once && !held.written && o0.positions != nullptr
                      && o0.column_in_the_plan != nullptr) {
                        const long pos0 = o0.positions[0];
                        if (pos0 >= 0 && pos0 + n <= held.requested_rows
                            && held.adjoints.rows() >= held.requested_rows) {
                              double* __restrict__ adj = held.adjoints.data();
                              if (pos0 > 0) {
                                    std::memset(adj, 0, static_cast<std::size_t>(pos0) * sizeof(double));
                              }
                              K::derivative(x.data(), y.data(), a.data(), adj + pos0,
                                            static_cast<int>(n));
                              const long tail = held.requested_rows - (pos0 + n);
                              if (tail > 0) {
                                    std::memset(adj + pos0 + n, 0, static_cast<std::size_t>(tail) * sizeof(double));
                              }
                              held.written = true;
                              return;
                        }
                  }
            }
            Eigen::Map<Eigen::Array<double, -1, 1>> dx(op.scratch.col(0).data(), n);
            K::derivative(x.data(), y.data(), a.data(), dx.data(), static_cast<int>(n));
            add_into_the_operand(op, 0, b, n, dx);

      }

};
#define NICO_KERNEL_OF_NICOSIMD(name)                                                                             \
      template <>                                                                                               \
      struct kernel_of<::nico::chunked_var::call::of_##name>                                                                         \
          : kernel_of_one_operand<values_of_a_kernel_of_NicoSIMD<::nico::chunked_var::kernel_##name>> {};
NICO_FUNCTIONS_OF_NICOSIMD_OF_ONE_OPERAND(NICO_KERNEL_OF_NICOSIMD)
#undef NICO_KERNEL_OF_NICOSIMD

//// (to_vector of a column: its rows as they are)
template <>
struct kernel_of<::nico::chunked_var::call::of_to_vector> : kernel_of_one_operand<values_of_an_index> {};

////
//// ---- A column and one number at one row (winning_row): append_row of the two (the number's row the last, or the
//// first), or the column with its row i written (v[i] = y) ----------------------------------------------------------
////
struct kernel_of_append_row {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!is_a_column_of_var<Plain>::value || n != 2) return false;
            return (is_cut(o[0]) && o[0].cols == 1 && is_one(o[1])) || (is_one(o[0]) && is_cut(o[1]) && o[1].cols == 1);

      }
      static long choose(operation& op) {

            op.source = is_one(op.operands[0]) ? 1 : 0;
            op.R += 1;
            op.one_piece = !rows_are_cut(op.R);
            op.winning_row = op.source == 0 ? op.R - 1 : 0;
            op.gathers = true;
            op.source_rows_of = &source_rows;
            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      //// (the column's row of each row of the result; the number's row reads the column's nearest, unused)
      static void source_rows(operation& op,
                              const long b,
                              const long n) {

            const long last = op.R - 2;
            op.rows_of_the_source = op.list_of_the_source;
            //// (in a chunk that follows a plan, its rows one after another and none of them the number's: the
            ////  column's rows follow one another, given by their first)
            if (rows_as_slices && op.rows == nullptr && n > 0 && b - op.source >= 0
                && b + n - 1 - op.source <= last) {
                  op.rows_of_the_source = nullptr;
                  op.first_of_the_source = b - op.source;
                  return;
            }
            for (long i = 0; i < n; i++) {
                  const long row = op.rows == nullptr ? b + i : op.rows[i];
                  op.rows_of_the_source[i] = std::min(std::max(row - op.source, 0L), last);
            }

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const column_t x(column_of(op, op.source, b, n, true), n);
            values_t y(op.values.data(), n);
            y = x;
            const long the_row = op.winning_row;
            const double t = number_of(op.operands[1 - op.source]);
            if (op.rows == nullptr) {
                  if (the_row >= b && the_row < b + n) y.coeffRef(the_row - b) = t;
                  return;
            }
            for (long i = 0; i < n; i++) {
                  if (op.rows[i] == the_row) y.coeffRef(i) = t;
            }

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            Eigen::Map<Eigen::Array<double, -1, 1>> a(op.adjoints.data(), n);
            const long the_row = op.winning_row;
            const operand& t = op.operands[1 - op.source];
            for (long i = 0; i < n; i++) {
                  const long row = op.rows == nullptr ? b + i : op.rows[i];
                  if (row != the_row) continue;
                  if (t.kind == one_var) t.node->adj_ += a.coeff(i);
                  a.coeffRef(i) = 0.0;
            }
            if (adjoints_go_to(op, op.source)) add_into_the_operand(op, op.source, b, n, a);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_append_row> : kernel_of_append_row {};

////
//// ---- Two operands, each a column or one number: add, subtract, elt_multiply, elt_divide, ... ---------------------
////
struct values_of_sum_of_two;
struct values_of_difference_of_two;
struct values_of_product_of_two;
struct values_of_quotient_of_two;
struct values_of_log_sum_exp_of_two;
//// (cut PW3: their numbers always come as columns, Constant for a one-number operand, as log_sum_exp_of_two's)
struct values_of_hypot_of_two;
struct values_of_multiply_log_of_two;
struct values_of_log_inv_logit_diff_of_two;
//// (cut PW4: the same)
struct values_of_atan2_of_two;
struct values_of_lbeta_of_two;
//// (cut PW5: the same)
struct values_of_log_diff_exp_of_two;
//// (cut PW6: the same)
struct values_of_log_rising_factorial_of_two;
struct values_of_owens_t_of_two;
//// (cut PW8: the same)
struct values_of_beta_of_two;
//// (cut GP1: the same)
struct values_of_gamma_p_of_two;
struct values_of_gamma_q_of_two;
//// (cut BF1: the same)
struct values_of_bessel_first_kind_of_two;
struct values_of_bessel_second_kind_of_two;
struct values_of_modified_bessel_first_kind_of_two;
struct values_of_falling_factorial_of_two;
struct values_of_log_falling_factorial_of_two;
//// (cut MB2: the same)
struct values_of_lmultiply_of_two;
struct values_of_modified_bessel_second_kind_of_two;
struct values_of_rising_factorial_of_two;
//// (cut FM1: the same)
struct values_of_fdim_of_two;
struct values_of_fmod_of_two;
struct values_of_binary_log_loss_of_two;
struct values_of_lmgamma_of_two;
//// (cut FM2: the same)
struct values_of_binomial_coefficient_log_of_two;
//// (cut FM3: the same)
struct values_of_pow_of_two;
struct values_of_ldexp_of_two;
template <int j, typename Body>
inline void with_single_operand(operation& op,
                                const long b,
                                const long n,
                                const bool gather,
                                const Body& body) {

      const double* const in_the_plan
          = j < operands_in_the_first_lines ? op.columns_in_the_plan[j] : nullptr;
      if (in_the_plan == nullptr && is_one(op.operands[j])) {
            body(Eigen::Array<double, -1, 1>::Constant(n, number_of(op.operands[j])));
      } else {
            body(column_t(in_the_plan != nullptr ? in_the_plan : column_of(op, j, b, n, gather), n));
      }

}
template <typename Function>
struct kernel_of_two_operands {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return (is_a_column_of_var<Plain>::value
                    || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                    || std::is_same<Plain, std::vector<stan::math::var>>::value)
                   && n == 2
                   && ((is_cut(o[0]) && o[0].cols == 1) || is_one(o[0]))
                   && ((is_cut(o[1]) && o[1].cols == 1) || is_one(o[1]));

      }
      static long choose(operation& op) {

            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            if constexpr (std::is_same<Function, values_of_quotient_of_two>::value) {
                  if (stan_calls_chunking_only()) {
                        //// (cut QD1: the values as stock makes them: divide(m, c), divide(c, m) and divide(m1, m2) of
                        ////  rev/core/operator_division.hpp by the reciprocal, inv_c x, c inv_m, inv_m2 x; elt_divide's
                        ////  x / z, rev/fun/elt_divide.hpp, its m ./ s being divide(m, s), its s ./ m prim's s / m)
                        const bool elementwise = op.name == static_cast<int>(::nico::chunked_var::call::of_elt_divide);
                        values_t y(op.values.data(), n);
                        if (is_one(op.operands[1])) {
                              const double inv_c = 1.0 / number_of(op.operands[1]);
                              with_single_operand<0>(op, b, n, true, [&](const auto& x) {
                                    y = inv_c * x;
                              });
                              return;
                        }
                        if (is_one(op.operands[0])) {
                              const double c = number_of(op.operands[0]);
                              with_single_operand<1>(op, b, n, true, [&](const auto& z) {
                                    if (elementwise) {
                                          y = c / z;
                                    } else {
                                          y = c * z.inverse();
                                    }
                              });
                              return;
                        }
                        with_the_operands<2>(op, b, n, true, [&](const auto& x, const auto& z) {
                              if (elementwise) {
                                    y = x / z;
                              } else {
                                    y = z.inverse() * x;
                              }
                        });
                        return;
                  }
            }
            const double* const c0 = op.columns_in_the_plan[0];
            const double* const c1 = op.columns_in_the_plan[1];
            if (c0 != nullptr && c1 != nullptr) {
                  values_t y(op.values.data(), n);
                  Function::values(column_t(c0, n), column_t(c1, n), y);
                  return;
            }
            if constexpr (!std::is_same<Function, values_of_log_sum_exp_of_two>::value
                          && !std::is_same<Function, values_of_hypot_of_two>::value
                          && !std::is_same<Function, values_of_multiply_log_of_two>::value
                          && !std::is_same<Function, values_of_log_inv_logit_diff_of_two>::value
                          && !std::is_same<Function, values_of_atan2_of_two>::value
                          && !std::is_same<Function, values_of_lbeta_of_two>::value
                          && !std::is_same<Function, values_of_log_diff_exp_of_two>::value
                          && !std::is_same<Function, values_of_log_rising_factorial_of_two>::value
                          && !std::is_same<Function, values_of_owens_t_of_two>::value
                          && !std::is_same<Function, values_of_beta_of_two>::value
                          && !std::is_same<Function, values_of_gamma_p_of_two>::value
                          && !std::is_same<Function, values_of_gamma_q_of_two>::value
                          && !std::is_same<Function, values_of_bessel_first_kind_of_two>::value
                          && !std::is_same<Function, values_of_bessel_second_kind_of_two>::value
                          && !std::is_same<Function, values_of_modified_bessel_first_kind_of_two>::value
                          && !std::is_same<Function, values_of_falling_factorial_of_two>::value
                          && !std::is_same<Function, values_of_log_falling_factorial_of_two>::value
                          && !std::is_same<Function, values_of_lmultiply_of_two>::value
                          && !std::is_same<Function, values_of_modified_bessel_second_kind_of_two>::value
                          && !std::is_same<Function, values_of_rising_factorial_of_two>::value
                          && !std::is_same<Function, values_of_fdim_of_two>::value
                          && !std::is_same<Function, values_of_fmod_of_two>::value
                          && !std::is_same<Function, values_of_binary_log_loss_of_two>::value
                          && !std::is_same<Function, values_of_lmgamma_of_two>::value
                          && !std::is_same<Function, values_of_binomial_coefficient_log_of_two>::value
                          && !std::is_same<Function, values_of_pow_of_two>::value
                          && !std::is_same<Function, values_of_ldexp_of_two>::value) {
                  const bool one0 = is_one(op.operands[0]);
                  const bool one1 = is_one(op.operands[1]);
                  if (!one0 && one1) {
                        const double* const col0 = c0 != nullptr ? c0 : column_of(op, 0, b, n, true);
                        const double s1 = number_of(op.operands[1]);
                        values_t y(op.values.data(), n);
                        if constexpr (std::is_same<Function, values_of_quotient_of_two>::value) {
                              if (!stan_calls_chunking_only()) {
                                    const double inv_s1 = 1.0 / s1;
                                    if (std::isfinite(inv_s1) && std::abs(inv_s1) >= 1e-300) {
                                          y = column_t(col0, n) * inv_s1;
                                          return;
                                    }
                              }
                        }
                        Function::values(column_t(col0, n), s1, y);
                        return;
                  }
                  if (one0 && !one1) {
                        const double* const col1 = c1 != nullptr ? c1 : column_of(op, 1, b, n, true);
                        values_t y(op.values.data(), n);
                        Function::values(number_of(op.operands[0]), column_t(col1, n), y);
                        return;
                  }
            }
            with_the_operands<2>(op, b, n, true, [&](const auto& x, const auto& z) {

                  values_t y(op.values.data(), n);
                  Function::values(x, z, y);

            });

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            const column_t a(op.adjoints.data(), n);
            if constexpr (std::is_same<Function, values_of_sum_of_two>::value) {
                  if (first) add_into_the_operand(op, 0, b, n, a);
                  if (second) add_into_the_operand(op, 1, b, n, a);
                  return;
            }
            if constexpr (std::is_same<Function, values_of_difference_of_two>::value) {
                  if (first) add_into_the_operand(op, 0, b, n, a);
                  if (second) add_into_the_operand(op, 1, b, n, -a);
                  return;
            }
            if constexpr (std::is_same<Function, values_of_quotient_of_two>::value) {
                  const column_t y(op.values.data(), n);
                  if (stan_calls_chunking_only()) {
                        //// (cut QD1: stock's partials of each division, a the result's adjoint, y its value. divide(m, c):
                        ////  t = inv_c a, c -= t y, m += t; only m, inv_c a; only c, inv_c (a y). divide(c, m): t = inv_m a,
                        ////  m -= t y, c += t. divide(m1, m2): t = inv_m2 a, m1 += t, m2 -= t y. elt_divide: r = a / z,
                        ////  x += r, z -= y r; only z, (y a) / z. prim's s ./ m, an operator/ node an element: s += a / z,
                        ////  z -= a s / (z z). A one-number operand's sum stays the engine's sum of a chunk)
                        const bool elementwise = op.name == static_cast<int>(::nico::chunked_var::call::of_elt_divide);
                        if (is_one(op.operands[1])) {
                              const double inv_c = 1.0 / number_of(op.operands[1]);
                              if (first && second) {
                                    add_into_the_operand(op, 1, b, n, -((inv_c * a) * y));
                                    add_into_the_operand(op, 0, b, n, inv_c * a);
                              } else if (first) {
                                    add_into_the_operand(op, 0, b, n, inv_c * a);
                              } else {
                                    add_into_the_operand(op, 1, b, n, -(inv_c * (a * y)));
                              }
                              return;
                        }
                        if (is_one(op.operands[0])) {
                              const double c = number_of(op.operands[0]);
                              with_single_operand<1>(op, b, n, false, [&](const auto& z) {
                                    if (elementwise) {
                                          if (first) add_into_the_operand(op, 0, b, n, a / z);
                                          if (second) add_into_the_operand(op, 1, b, n, -(a * c / (z * z)));
                                    } else {
                                          if (second) add_into_the_operand(op, 1, b, n, -((z.inverse() * a) * y));
                                          if (first) add_into_the_operand(op, 0, b, n, z.inverse() * a);
                                    }
                              });
                              return;
                        }
                        with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {
                              (void)x;
                              if (elementwise) {
                                    if (first && second) {
                                          add_into_the_operand(op, 0, b, n, a / z);
                                          add_into_the_operand(op, 1, b, n, -(y * (a / z)));
                                    } else if (first) {
                                          add_into_the_operand(op, 0, b, n, a / z);
                                    } else {
                                          add_into_the_operand(op, 1, b, n, -((y * a) / z));
                                    }
                              } else {
                                    if (first) add_into_the_operand(op, 0, b, n, z.inverse() * a);
                                    if (second) add_into_the_operand(op, 1, b, n, -((z.inverse() * a) * y));
                              }
                        });
                        return;
                  }
                  if (!first && second && op.operands[0].kind == one_number) {
                        const double s0 = op.operands[0].number;
                        if (s0 == 1.0) {
                              add_into_the_operand(op, 1, b, n, (-a * y) * y);
                              return;
                        }
                        if (s0 == -1.0) {
                              add_into_the_operand(op, 1, b, n, (a * y) * y);
                              return;
                        }
                  }
                  if (is_one(op.operands[1])) {
                        const double s1 = number_of(op.operands[1]);
                        if (!stan_calls_chunking_only()) {
                              const double inv_s1 = 1.0 / s1;
                              if (std::isfinite(inv_s1) && inv_s1 != 0.0) {
                                    if (first && !second) {
                                          add_into_the_operand(op, 0, b, n, a * inv_s1);
                                          return;
                                    }
                                    if (first && second && op.scratch.cols() >= 1 && op.scratch.rows() >= n) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>> dz(
                                              op.scratch.col(0).data(), n);
                                          dz = a * inv_s1;
                                          add_into_the_operand(op, 0, b, n, dz);
                                          add_into_the_operand(op, 1, b, n, -dz * y);
                                          return;
                                    }
                              }
                        }
                        if (first && !second) {
                              add_into_the_operand(op, 0, b, n, a / s1);
                              return;
                        }
                  }
                  with_single_operand<1>(op, b, n, false, [&](const auto& z) {
                        if (first && second && op.scratch.cols() >= 1 && op.scratch.rows() >= n) {
                              Eigen::Map<Eigen::Array<double, -1, 1>> dz(
                                  op.scratch.col(0).data(), n);
                              dz = a / z;
                              add_into_the_operand(op, 0, b, n, dz);
                              add_into_the_operand(op, 1, b, n, -dz * y);
                              return;
                        }
                        if (first) add_into_the_operand(op, 0, b, n, a / z);
                        if (second) add_into_the_operand(op, 1, b, n, -a * y / z);
                  });
                  return;
            }
            if constexpr (std::is_same<Function, values_of_product_of_two>::value) {
                  if (first && !second) {
                        if (is_one(op.operands[1])) {
                              add_into_the_operand(op, 0, b, n, a * number_of(op.operands[1]));
                              return;
                        }
                        with_single_operand<1>(op, b, n, false, [&](const auto& z) {
                              add_into_the_operand(op, 0, b, n, a * z);
                        });
                        return;
                  }
                  if (!first && second) {
                        if (is_one(op.operands[0])) {
                              add_into_the_operand(op, 1, b, n, a * number_of(op.operands[0]));
                              return;
                        }
                        with_single_operand<0>(op, b, n, false, [&](const auto& x) {
                              add_into_the_operand(op, 1, b, n, a * x);
                        });
                        return;
                  }
                  const double* const c0 = op.columns_in_the_plan[0];
                  const double* const c1 = op.columns_in_the_plan[1];
                  if (c0 != nullptr && c1 != nullptr) {
                        add_into_the_operand(op, 0, b, n, a * column_t(c1, n));
                        add_into_the_operand(op, 1, b, n, a * column_t(c0, n));
                        return;
                  }
                  const bool one0 = is_one(op.operands[0]);
                  const bool one1 = is_one(op.operands[1]);
                  if (!one0 && one1) {
                        const double* const col0 = c0 != nullptr ? c0 : column_of(op, 0, b, n, false);
                        add_into_the_operand(op, 0, b, n, a * number_of(op.operands[1]));
                        add_into_the_operand(op, 1, b, n, a * column_t(col0, n));
                        return;
                  }
                  if (one0 && !one1) {
                        const double* const col1 = c1 != nullptr ? c1 : column_of(op, 1, b, n, false);
                        add_into_the_operand(op, 0, b, n, a * column_t(col1, n));
                        add_into_the_operand(op, 1, b, n, a * number_of(op.operands[0]));
                        return;
                  }
            }
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  const column_t y(op.values.data(), n);
                  if (first) add_into_the_operand(op, 0, b, n, Function::first(x, z, y, a));
                  if (second) add_into_the_operand(op, 1, b, n, Function::second(x, z, y, a));

            });

      }

};

#define NICO_TWO_OPERANDS(kind, value_of_x_z, adjoint_of_x, adjoint_of_z)                                       \
      struct values_of_##kind {                                                                                 \
            template <typename X, typename Z, typename Y>                                                       \
            static void values(const X& x,                                                                      \
                               const Z& z,                                                                      \
                               Y& y) {                                                                          \
                  y = value_of_x_z;                                                                             \
            }                                                                                                   \
            template <typename X, typename Z, typename Y, typename A>                                           \
            static auto first(const X& x,                                                                       \
                              const Z& z,                                                                       \
                              const Y& y,                                                                       \
                              const A& a) {                                                                     \
                  (void)x;                                                                                      \
                  (void)z;                                                                                      \
                  (void)y;                                                                                      \
                  return adjoint_of_x;                                                                          \
            }                                                                                                   \
            template <typename X, typename Z, typename Y, typename A>                                           \
            static auto second(const X& x,                                                                      \
                               const Z& z,                                                                      \
                               const Y& y,                                                                      \
                               const A& a) {                                                                    \
                  (void)x;                                                                                      \
                  (void)z;                                                                                      \
                  (void)y;                                                                                      \
                  return adjoint_of_z;                                                                          \
            }                                                                                                   \
      };

NICO_TWO_OPERANDS(sum_of_two, x + z, a, a)
NICO_TWO_OPERANDS(difference_of_two, x - z, a, -a)
NICO_TWO_OPERANDS(product_of_two, x * z, a * z, a * x)
NICO_TWO_OPERANDS(quotient_of_two, x / z, a / z, -a * y / z)
//// (cut PW3: stock 2.6.2 rev/fun's own partials, y the value, a its adjoint. hypot.hpp :28-30: a += adj * a / vi,
////  b += adj * b / vi. multiply_log.hpp :24-25: a += adj * log(b), b += adj * a / b. log_inv_logit_diff.hpp :57, :66 and
////  the vv chain: a -= adj * (inv(expm1(b - a)) + inv_logit(a)), b -= adj * (inv(expm1(a - b)) + inv_logit(b)))
NICO_TWO_OPERANDS(hypot_of_two, x.binaryExpr(z, each::hypot_of_two()), a * x / y, a * z / y)
NICO_TWO_OPERANDS(multiply_log_of_two, x.binaryExpr(z, each::multiply_log_of_two()), a * z.NICO_EACH(std::log(v)),
                  a * x / z)
NICO_TWO_OPERANDS(log_inv_logit_diff_of_two, x.binaryExpr(z, each::log_inv_logit_diff_of_two()),
                  -(a * ((z - x).NICO_EACH(std::expm1(v)).inverse() + x.NICO_EACH(stan::math::inv_logit(v)))),
                  -(a * ((x - z).NICO_EACH(std::expm1(v)).inverse() + z.NICO_EACH(stan::math::inv_logit(v)))))
//// (cut PW4: stock 2.6.2 rev/fun's own partials. atan2.hpp, its vv, vd and dv callbacks: a += adj * b / (a a + b b),
////  b += -adj * a / (a a + b b). lbeta.hpp, lbeta_vv/vd/dv_vari chain: a += adj * (digamma(a) - digamma(a + b)),
////  b += adj * (digamma(b) - digamma(a + b)))
NICO_TWO_OPERANDS(atan2_of_two, x.binaryExpr(z, each::atan2_of_two()), a * z / (x * x + z * z),
                  -a * x / (x * x + z * z))
NICO_TWO_OPERANDS(lbeta_of_two, x.binaryExpr(z, each::lbeta_of_two()),
                  a * (x.NICO_EACH(stan::math::digamma(v)) - (x + z).NICO_EACH(stan::math::digamma(v))),
                  a * (z.NICO_EACH(stan::math::digamma(v)) - (x + z).NICO_EACH(stan::math::digamma(v))))
//// (cut PW6: stock 2.6.2 rev/fun's own partials. log_rising_factorial.hpp :18-21, :30, :38: a += adj * (digamma(a + b)
////  - digamma(a)), b += adj * digamma(a + b). owens_t.hpp :38-47: neg_h_sq_div_2 = -square(h) * 0.5, one_p_a_sq = 1.0 +
////  square(a); h += adj * erf(a h INV_SQRT_TWO) * exp(neg_h_sq_div_2) * INV_SQRT_TWO_PI * -0.5; a += adj *
////  exp(neg_h_sq_div_2 * one_p_a_sq) / (one_p_a_sq * TWO_PI))
NICO_TWO_OPERANDS(log_rising_factorial_of_two, x.binaryExpr(z, each::log_rising_factorial_of_two()),
                  a * ((x + z).NICO_EACH(stan::math::digamma(v)) - x.NICO_EACH(stan::math::digamma(v))),
                  a * (x + z).NICO_EACH(stan::math::digamma(v)))
NICO_TWO_OPERANDS(owens_t_of_two, x.binaryExpr(z, each::owens_t_of_two()),
                  a * (z * x * stan::math::INV_SQRT_TWO).NICO_EACH(std::erf(v))
                      * ((-(x * x)) * 0.5).NICO_EACH(std::exp(v)) * stan::math::INV_SQRT_TWO_PI * -0.5,
                  a * (((-(x * x)) * 0.5) * (1.0 + z * z)).NICO_EACH(std::exp(v)) / ((1.0 + z * z) * stan::math::TWO_PI))

#undef NICO_TWO_OPERANDS

template <>
struct kernel_of<::nico::chunked_var::call::of_add> : kernel_of_two_operands<values_of_sum_of_two> {};
//// (cut PW3: before, these three ran kernel_of_a_pointwise_function_by_stans_own_body, Stan's call on vars an element)
template <>
struct kernel_of<::nico::chunked_var::call::of_hypot> : kernel_of_two_operands<values_of_hypot_of_two> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_multiply_log> : kernel_of_two_operands<values_of_multiply_log_of_two> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_log_inv_logit_diff>
    : kernel_of_two_operands<values_of_log_inv_logit_diff_of_two> {};
//// (cut PW4: atan2 and lbeta, before on kernel_of_a_pointwise_function_by_stans_own_body; cut LB1: lbeta's
////  kernel_of now after kernel_of_two_operands_by_stocks_partials, with its own partials)
template <>
struct kernel_of<::nico::chunked_var::call::of_atan2> : kernel_of_two_operands<values_of_atan2_of_two> {};
//// (cut PW6: log_rising_factorial and owens_t, before on kernel_of_a_pointwise_function_by_stans_own_body; cut LRF1:
////  log_rising_factorial's kernel_of now after kernel_of_two_operands_by_stocks_partials, with its own partials)
template <>
struct kernel_of<::nico::chunked_var::call::of_owens_t> : kernel_of_two_operands<values_of_owens_t_of_two> {};

template <bool maximum>
struct kernel_of_two_extrema {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return kernel_of_two_operands<values_of_sum_of_two>::template takes<Plain>(o, n);

      }
      static long choose(operation& op) {

            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      static bool selects_first(const double x,
                                 const double z,
                                 const bool first_at_a_tie) {

            if (std::isnan(z)) return true;
            if (std::isnan(x)) return false;
            return (maximum ? x > z : x < z) || (first_at_a_tie && x == z);

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const bool first_at_a_tie = adjoints_go_to(op, 0) && !adjoints_go_to(op, 1);
            with_the_operands<2>(op, b, n, true, [&](const auto& x, const auto& z) {

                  for (long i = 0; i < n; i++) {
                        op.values.coeffRef(i) = selects_first(x.coeff(i), z.coeff(i), first_at_a_tie)
                            ? x.coeff(i) : z.coeff(i);
                  }

            });

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  for (long i = 0; i < n; i++) {
                        const double a = op.adjoints.coeff(i);
                        if (std::isnan(x.coeff(i)) && std::isnan(z.coeff(i))) {
                              op.scratch.coeffRef(i, 0) = std::numeric_limits<double>::quiet_NaN();
                              op.scratch.coeffRef(i, 1) = std::numeric_limits<double>::quiet_NaN();
                        } else {
                              const bool left = selects_first(x.coeff(i), z.coeff(i), first && !second);
                              op.scratch.coeffRef(i, 0) = left ? a : 0.0;
                              op.scratch.coeffRef(i, 1) = left ? 0.0 : a;
                        }
                  }
                  if (first) add_into_the_operand(op, 0, b, n, column_t(op.scratch.col(0).data(), n));
                  if (second) add_into_the_operand(op, 1, b, n, column_t(op.scratch.col(1).data(), n));

            });

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_fmin> : kernel_of_two_extrema<false> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_fmax> : kernel_of_two_extrema<true> {};

////
//// ---- Three operands, each a column or one number: fma ------------------------------------------------------------
////
//// (Stan's fma of vectors: x * y + z; adjoints a * y, a * x, a)
struct kernel_of_fma {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!(is_a_column_of_var<Plain>::value
                  || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                  || std::is_same<Plain, std::vector<stan::math::var>>::value)
                || n != 3) return false;
            for (int j = 0; j < 3; j++) {
                  if (!((is_cut(o[j]) && o[j].cols == 1) || is_one(o[j]))) return false;
            }
            return true;

      }
      static long choose(operation& op) {

            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            with_the_operands<3>(op, b, n, true, [&](const auto& x, const auto& y, const auto& z) {

                  values_t out(op.values.data(), n);
                  //// (Stan's own fma of numbers: std::fma, one rounding)
                  for (long i = 0; i < n; i++) {
                        out.coeffRef(i) = std::fma(x.coeff(i), y.coeff(i), z.coeff(i));
                  }

            });

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            with_the_operands<3>(op, b, n, false, [&](const auto& x, const auto& y, const auto&) {

                  const column_t a(op.adjoints.data(), n);
                  if (adjoints_go_to(op, 0)) add_into_the_operand(op, 0, b, n, a * y);
                  if (adjoints_go_to(op, 1)) add_into_the_operand(op, 1, b, n, a * x);
                  if (adjoints_go_to(op, 2)) add_into_the_operand(op, 2, b, n, a);

            });

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_fma> : kernel_of_fma {};
template <>
struct kernel_of<::nico::chunked_var::call::of_subtract> : kernel_of_two_operands<values_of_difference_of_two> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_elt_multiply> : kernel_of_two_operands<values_of_product_of_two> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_elt_divide> : kernel_of_two_operands<values_of_quotient_of_two> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_divide> : kernel_of_two_operands<values_of_quotient_of_two> {};

////
//// ---- log_sum_exp of two columns, row by row: Stan's own log_sum_exp of the two numbers of each row ---------------
////
struct values_of_log_sum_exp_of_two {

      template <typename X, typename Z, typename Y>
      static void values(const X& x,
                         const Z& z,
                         Y& y) {

            y = x.binaryExpr(z, each::log_sum_exp_of_two());

      }

};
//// (Stan's own derivatives: inv_logit of the difference; a var beside a number takes the whole adjoint where the
//// value is -inf)
struct kernel_of_log_sum_exp_of_two : kernel_of_two_operands<values_of_log_sum_exp_of_two> {

      static long choose(operation& op) {

            op.forward = &kernel_of_two_operands<values_of_log_sum_exp_of_two>::forward;
            op.reverse = &reverse;
            return 0;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            const bool both = first && second;
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  const column_t a(op.adjoints.data(), n);
                  if (both) {
                        add_into_the_operand(op, 0, b, n,
                                             a * x.binaryExpr(z, each::inv_logit_of_difference<false>()));
                        add_into_the_operand(op, 1, b, n,
                                             a * z.binaryExpr(x, each::inv_logit_of_difference<false>()));
                  } else if (first) {
                        add_into_the_operand(op, 0, b, n,
                                             a * x.binaryExpr(z, each::inv_logit_of_difference<true>()));
                  } else {
                        add_into_the_operand(op, 1, b, n,
                                             a * z.binaryExpr(x, each::inv_logit_of_difference<true>()));
                  }

            });

      }

};

//// (cut PW5) log_diff_exp of two columns, row by row: Stan's own log_diff_exp of the two numbers of each row; its
//// reverse is stock 2.6.2 rev/fun/log_diff_exp.hpp's three chains kept apart, as log_sum_exp's above: both vars,
//// log_diff_exp_vv_vari (a -= adj / expm1(b - a), b -= adj / expm1(a - b)); only the first, log_diff_exp_vd_vari
//// (where the value is -inf, a += adj if b is -inf, else adj INFTY; elsewhere a -= adj / expm1(b - a)); only the
//// second, log_diff_exp_dv_vari (where the value is -inf, b -= adj INFTY; elsewhere b -= adj / expm1(a - b))
struct values_of_log_diff_exp_of_two {

      template <typename X, typename Z, typename Y>
      static void values(const X& x,
                         const Z& z,
                         Y& y) {

            y = x.binaryExpr(z, each::log_diff_exp_of_two());

      }

};
struct kernel_of_log_diff_exp_of_two : kernel_of_two_operands<values_of_log_diff_exp_of_two> {

      static long choose(operation& op) {

            op.forward = &kernel_of_two_operands<values_of_log_diff_exp_of_two>::forward;
            op.reverse = &reverse;
            return 0;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  const column_t a(op.adjoints.data(), n);
                  const column_t y(op.values.data(), n);
                  if (first && second) {
                        add_into_the_operand(op, 0, b, n, -(a / (z - x).NICO_EACH(std::expm1(v))));
                        add_into_the_operand(op, 1, b, n, -(a / (x - z).NICO_EACH(std::expm1(v))));
                  } else if (first) {
                        add_into_the_operand(op, 0, b, n,
                                             (y == stan::math::NEGATIVE_INFTY)
                                                 .select((z == stan::math::NEGATIVE_INFTY).select(a, a * stan::math::INFTY),
                                                         -(a / (z - x).NICO_EACH(std::expm1(v)))));
                  } else {
                        add_into_the_operand(op, 1, b, n,
                                             (y == stan::math::NEGATIVE_INFTY)
                                                 .select(-(a * stan::math::INFTY), -(a / (x - z).NICO_EACH(std::expm1(v)))));
                  }

            });

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_log_diff_exp> : kernel_of_log_diff_exp_of_two {};

//// (cut PW8) beta of two columns, row by row: Stan's own beta of the two numbers of each row; its reverse is stock
//// 2.6.2 rev/fun/beta.hpp's three chains, each in its own order: both vars, adj_val = adj * value, a += adj_val *
//// (digamma(a) - digamma(a + b)), b += adj_val * (digamma(b) - digamma(a + b)); only the first, a += adj *
//// (digamma(a) - digamma(a + b)) * value; only the second, b += adj * ((digamma(b) - digamma(a + b)) * value)
struct values_of_beta_of_two {

      template <typename X, typename Z, typename Y>
      static void values(const X& x,
                         const Z& z,
                         Y& y) {

            y = x.binaryExpr(z, each::beta_of_two());

      }

};
struct kernel_of_beta_of_two : kernel_of_two_operands<values_of_beta_of_two> {

      static long choose(operation& op) {

            op.forward = &kernel_of_two_operands<values_of_beta_of_two>::forward;
            op.reverse = &reverse;
            return 0;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  const column_t a(op.adjoints.data(), n);
                  const column_t y(op.values.data(), n);
                  if (first && second) {
                        add_into_the_operand(op, 0, b, n,
                                             (a * y)
                                                 * (x.NICO_EACH(stan::math::digamma(v))
                                                    - (x + z).NICO_EACH(stan::math::digamma(v))));
                        add_into_the_operand(op, 1, b, n,
                                             (a * y)
                                                 * (z.NICO_EACH(stan::math::digamma(v))
                                                    - (x + z).NICO_EACH(stan::math::digamma(v))));
                  } else if (first) {
                        add_into_the_operand(op, 0, b, n,
                                             a * (x.NICO_EACH(stan::math::digamma(v))
                                                  - (x + z).NICO_EACH(stan::math::digamma(v)))
                                                 * y);
                  } else {
                        add_into_the_operand(op, 1, b, n,
                                             a * ((z.NICO_EACH(stan::math::digamma(v))
                                                   - (x + z).NICO_EACH(stan::math::digamma(v)))
                                                  * y));
                  }

            });

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_beta> : kernel_of_beta_of_two {};

//// (cut GP1) gamma_p and gamma_q of two columns, row by row: Stan's own value of the two numbers of each row; the
//// reverse adds, for each operand with vars, adj times stock 2.6.2 rev/fun's own partial in it (each:: above)
template <typename Value>
struct values_of_an_incomplete_gamma_of_two {

      template <typename X, typename Z, typename Y>
      static void values(const X& x,
                         const Z& z,
                         Y& y) {

            y = x.binaryExpr(z, Value());

      }

};
struct values_of_gamma_p_of_two : values_of_an_incomplete_gamma_of_two<each::gamma_p_of_two> {};
struct values_of_gamma_q_of_two : values_of_an_incomplete_gamma_of_two<each::gamma_q_of_two> {};
template <typename Values, typename Partial_in_a, typename Partial_in_b>
struct kernel_of_an_incomplete_gamma_of_two : kernel_of_two_operands<Values> {

      static long choose(operation& op) {

            op.forward = &kernel_of_two_operands<Values>::forward;
            op.reverse = &reverse;
            return 0;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  const column_t a(op.adjoints.data(), n);
                  if (first) add_into_the_operand(op, 0, b, n, a * x.binaryExpr(z, Partial_in_a()));
                  if (second) add_into_the_operand(op, 1, b, n, a * x.binaryExpr(z, Partial_in_b()));

            });

      }

};
struct kernel_of_gamma_p_of_two
    : kernel_of_an_incomplete_gamma_of_two<values_of_gamma_p_of_two, each::gamma_p_partial_in_a,
                                           each::gamma_p_partial_in_b> {};
struct kernel_of_gamma_q_of_two
    : kernel_of_an_incomplete_gamma_of_two<values_of_gamma_q_of_two, each::gamma_q_partial_in_a,
                                           each::gamma_q_partial_in_b> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_gamma_p> : kernel_of_gamma_p_of_two {};
template <>
struct kernel_of<::nico::chunked_var::call::of_gamma_q> : kernel_of_gamma_q_of_two {};

//// (cut BF1) bessel_first_kind, bessel_second_kind, modified_bessel_first_kind, falling_factorial and
//// log_falling_factorial of two columns, row by row: Stan's own value of the two numbers of each row (GP1's values
//// struct, any Stan prim of two numbers); the reverse is stock 2.6.2 rev/fun's own, the result's value y used where
//// stock's own expression is that same prim call on the same numbers. An int operand (v of the three Bessels, b of
//// falling_factorial) never has adjoints (has_adjoints, operations_piece_00.hpp), so only the real one is added into.
struct values_of_bessel_first_kind_of_two : values_of_an_incomplete_gamma_of_two<each::bessel_first_kind_of_two> {};
struct values_of_bessel_second_kind_of_two : values_of_an_incomplete_gamma_of_two<each::bessel_second_kind_of_two> {};
struct values_of_modified_bessel_first_kind_of_two
    : values_of_an_incomplete_gamma_of_two<each::modified_bessel_first_kind_of_two> {};
struct values_of_falling_factorial_of_two : values_of_an_incomplete_gamma_of_two<each::falling_factorial_of_two> {};
struct values_of_log_falling_factorial_of_two
    : values_of_an_incomplete_gamma_of_two<each::log_falling_factorial_of_two> {};
//// (rev/fun/bessel_first_kind.hpp and bessel_second_kind.hpp: z += adj * (v * ret / z - bessel_*_kind(v + 1, z)))
template <typename Of_v_plus_one>
struct partials_of_a_bessel_of_the_first_or_second_kind {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t& y,
                                        const column_t& a) {

            if (second) add_into_the_operand(op, 1, b, n, a * (x * y / z - x.binaryExpr(z, Of_v_plus_one())));

      }

};
//// (rev/fun/modified_bessel_first_kind.hpp: z += adj * (-v * I_v(z) / z + I_{v-1}(z)), I_v(z) = y)
struct partials_of_modified_bessel_first_kind {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t& y,
                                        const column_t& a) {

            if (second) {
                  add_into_the_operand(op, 1, b, n,
                                       a * ((-x) * y / z
                                            + x.binaryExpr(z, each::modified_bessel_first_kind_of_v_minus_one())));
            }

      }

};
//// (rev/fun/falling_factorial.hpp: a += adj * val * (digamma(a + 1) - digamma(a - b + 1)), b an int)
struct partials_of_falling_factorial {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool,
                                        const X& x,
                                        const Z& z,
                                        const column_t& y,
                                        const column_t& a) {

            if (first) {
                  add_into_the_operand(op, 0, b, n,
                                       (a * y)
                                           * ((x + 1.0).NICO_EACH(stan::math::digamma(v))
                                              - (x - z + 1.0).NICO_EACH(stan::math::digamma(v))));
            }

      }

};
//// (cut MB2) values of lmultiply, modified_bessel_second_kind and rising_factorial, GP1's values struct
struct values_of_lmultiply_of_two : values_of_an_incomplete_gamma_of_two<each::lmultiply_of_two> {};
struct values_of_modified_bessel_second_kind_of_two
    : values_of_an_incomplete_gamma_of_two<each::modified_bessel_second_kind_of_two> {};
struct values_of_rising_factorial_of_two : values_of_an_incomplete_gamma_of_two<each::rising_factorial_of_two> {};
//// (rev/fun/lmultiply.hpp vv / vd / dv: a += adj * log(b), std::log of each number as stock's, never Eigen's vector
////  log; b += adj * a / b, left to right as stock's adj_ * avi_->val_ / bvi_->val_; stock's dv with a == 1 is log(b),
////  its chain adj / b, the same number as (adj * 1) / b)
struct partials_of_lmultiply {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            if (first) add_into_the_operand(op, 0, b, n, a * z.NICO_EACH(std::log(v)));
            if (second) add_into_the_operand(op, 1, b, n, a * x / z);

      }

};
//// (rev/fun/modified_bessel_second_kind.hpp: z -= adj * (v * K_v(z) / z + K_{v-1}(z)), K_v(z) = y; added as its
////  negative, the same number)
struct partials_of_modified_bessel_second_kind {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t& y,
                                        const column_t& a) {

            if (second) {
                  add_into_the_operand(op, 1, b, n,
                                       -(a * (x * y / z
                                              + x.binaryExpr(z, each::modified_bessel_second_kind_of_v_minus_one()))));
            }

      }

};
//// (rev/fun/rising_factorial.hpp: a += adj * rising_factorial(a, b) * (digamma(a + b) - digamma(a)), b an int)
struct partials_of_rising_factorial {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool,
                                        const X& x,
                                        const Z& z,
                                        const column_t& y,
                                        const column_t& a) {

            if (first) {
                  add_into_the_operand(op, 0, b, n,
                                       (a * y)
                                           * ((x + z).NICO_EACH(stan::math::digamma(v))
                                              - x.NICO_EACH(stan::math::digamma(v))));
            }

      }

};
//// (cut LRF1: rev/fun/log_rising_factorial.hpp: digamma_ab = digamma(a + b) once, a += adj * (digamma_ab - digamma(a)),
////  b += adj * digamma_ab; with both operands taking adjoints, digamma(a + b) once into the scratch's first column)
struct partials_of_log_rising_factorial {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            if (first && second && op.scratch.cols() >= 1 && op.scratch.rows() >= n) {
                  Eigen::Map<Eigen::Array<double, -1, 1>> digamma_ab(op.scratch.col(0).data(), n);
                  digamma_ab = (x + z).NICO_EACH(stan::math::digamma(v));
                  add_into_the_operand(op, 0, b, n, a * (digamma_ab - x.NICO_EACH(stan::math::digamma(v))));
                  add_into_the_operand(op, 1, b, n, a * digamma_ab);
                  return;
            }
            if (first) {
                  add_into_the_operand(op, 0, b, n,
                                       a * ((x + z).NICO_EACH(stan::math::digamma(v))
                                            - x.NICO_EACH(stan::math::digamma(v))));
            }
            if (second) add_into_the_operand(op, 1, b, n, a * (x + z).NICO_EACH(stan::math::digamma(v)));

      }

};
//// (cut LB1: rev/fun/lbeta.hpp: digamma_ab = digamma(a + b) once, a += adj * (digamma(a) - digamma_ab),
////  b += adj * (digamma(b) - digamma_ab); with both operands taking adjoints, digamma(a + b) once into scratch col 0)
struct partials_of_lbeta {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            if (first && second && op.scratch.cols() >= 1 && op.scratch.rows() >= n) {
                  Eigen::Map<Eigen::Array<double, -1, 1>> digamma_ab(op.scratch.col(0).data(), n);
                  digamma_ab = (x + z).NICO_EACH(stan::math::digamma(v));
                  add_into_the_operand(op, 0, b, n, a * (x.NICO_EACH(stan::math::digamma(v)) - digamma_ab));
                  add_into_the_operand(op, 1, b, n, a * (z.NICO_EACH(stan::math::digamma(v)) - digamma_ab));
                  return;
            }
            if (first) {
                  add_into_the_operand(op, 0, b, n,
                                       a * (x.NICO_EACH(stan::math::digamma(v))
                                            - (x + z).NICO_EACH(stan::math::digamma(v))));
            }
            if (second) {
                  add_into_the_operand(op, 1, b, n,
                                       a * (z.NICO_EACH(stan::math::digamma(v))
                                            - (x + z).NICO_EACH(stan::math::digamma(v))));
            }

      }

};
//// (each operand with adjoints gets stock's own partial; an int operand never has adjoints)
template <typename Values, typename Partials>
struct kernel_of_two_operands_by_stocks_partials : kernel_of_two_operands<Values> {

      static long choose(operation& op) {

            op.forward = &kernel_of_two_operands<Values>::forward;
            op.reverse = &reverse;
            return 0;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            if (!first && !second) return;
            with_the_operands<2>(op, b, n, false, [&](const auto& x, const auto& z) {

                  const column_t a(op.adjoints.data(), n);
                  const column_t y(op.values.data(), n);
                  Partials::add_into_the_operands(op, b, n, first, second, x, z, y, a);

            });

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_bessel_first_kind>
    : kernel_of_two_operands_by_stocks_partials<
          values_of_bessel_first_kind_of_two,
          partials_of_a_bessel_of_the_first_or_second_kind<each::bessel_first_kind_of_v_plus_one>> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_bessel_second_kind>
    : kernel_of_two_operands_by_stocks_partials<
          values_of_bessel_second_kind_of_two,
          partials_of_a_bessel_of_the_first_or_second_kind<each::bessel_second_kind_of_v_plus_one>> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_modified_bessel_first_kind>
    : kernel_of_two_operands_by_stocks_partials<values_of_modified_bessel_first_kind_of_two,
                                                partials_of_modified_bessel_first_kind> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_falling_factorial>
    : kernel_of_two_operands_by_stocks_partials<values_of_falling_factorial_of_two, partials_of_falling_factorial> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_lmultiply>
    : kernel_of_two_operands_by_stocks_partials<values_of_lmultiply_of_two, partials_of_lmultiply> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_modified_bessel_second_kind>
    : kernel_of_two_operands_by_stocks_partials<values_of_modified_bessel_second_kind_of_two,
                                                partials_of_modified_bessel_second_kind> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_rising_factorial>
    : kernel_of_two_operands_by_stocks_partials<values_of_rising_factorial_of_two, partials_of_rising_factorial> {};
//// (cut LRF1: the same values as before, stock's partials with digamma(a + b) once)
template <>
struct kernel_of<::nico::chunked_var::call::of_log_rising_factorial>
    : kernel_of_two_operands_by_stocks_partials<values_of_log_rising_factorial_of_two,
                                                partials_of_log_rising_factorial> {};
//// (cut LB1: the same values as before, stock's partials with digamma(a + b) once)
template <>
struct kernel_of<::nico::chunked_var::call::of_lbeta>
    : kernel_of_two_operands_by_stocks_partials<values_of_lbeta_of_two, partials_of_lbeta> {};
//// (cut FM1: fdim, fmod, binary_log_loss and lmgamma on kernel_of_two_operands_by_stocks_partials, writing chunk
////  partials into pre-allocated op.scratch columns 0..1; exact Stock 2.6.2 rev/fun/*.hpp maths)
struct values_of_fdim_of_two : values_of_an_incomplete_gamma_of_two<each::fdim_of_two> {};
struct values_of_fmod_of_two : values_of_an_incomplete_gamma_of_two<each::fmod_of_two> {};
struct values_of_binary_log_loss_of_two : values_of_an_incomplete_gamma_of_two<each::binary_log_loss_of_two> {};
struct values_of_lmgamma_of_two : values_of_an_incomplete_gamma_of_two<each::lmgamma_of_two> {};
struct partials_of_fdim {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            double* const da = first ? op.scratch.col(0).data() : nullptr;
            double* const db = second ? op.scratch.col(1).data() : nullptr;
            for (long i = 0; i < n; i++) {
                  const double xi = x[i];
                  const double zi = z[i];
                  if (stan::math::is_any_nan(xi, zi)) {
                        if (first) da[i] = stan::math::NOT_A_NUMBER;
                        if (second) db[i] = stan::math::NOT_A_NUMBER;
                  } else if (xi <= zi) {
                        if (first) da[i] = 0.0;
                        if (second) db[i] = 0.0;
                  } else {
                        if (first) da[i] = a[i];
                        if (second) db[i] = -a[i];
                  }
            }
            if (first) add_into_the_operand(op, 0, b, n, column_t(da, n));
            if (second) add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
struct partials_of_fmod {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            double* const da = first ? op.scratch.col(0).data() : nullptr;
            double* const db = second ? op.scratch.col(1).data() : nullptr;
            for (long i = 0; i < n; i++) {
                  const double xi = x[i];
                  const double zi = z[i];
                  if (stan::math::is_any_nan(xi, zi)) {
                        if (first) da[i] = stan::math::NOT_A_NUMBER;
                        if (second) db[i] = stan::math::NOT_A_NUMBER;
                  } else {
                        if (first) da[i] = a[i];
                        if (second) db[i] = -a[i] * std::trunc(xi / zi);
                  }
            }
            if (first) add_into_the_operand(op, 0, b, n, column_t(da, n));
            if (second) add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
struct partials_of_binary_log_loss {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            if (!second) return;
            double* const db = op.scratch.col(0).data();
            for (long i = 0; i < n; i++) {
                  const int yi = static_cast<int>(x[i]);
                  const double zi = z[i];
                  db[i] = (yi == 0) ? (a[i] / (1.0 - zi)) : (-a[i] / zi);
            }
            add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
struct partials_of_lmgamma {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            if (!second) return;
            double* const db = op.scratch.col(0).data();
            for (long i = 0; i < n; i++) {
                  const int ki = static_cast<int>(x[i]);
                  const double zi = z[i];
                  double deriv = 0.0;
                  for (int m = 1; m < ki + 1; m++) {
                        deriv += stan::math::digamma(zi + (1.0 - m) / 2.0);
                  }
                  db[i] = a[i] * deriv;
            }
            add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_fdim>
    : kernel_of_two_operands_by_stocks_partials<values_of_fdim_of_two, partials_of_fdim> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_fmod>
    : kernel_of_two_operands_by_stocks_partials<values_of_fmod_of_two, partials_of_fmod> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_binary_log_loss>
    : kernel_of_two_operands_by_stocks_partials<values_of_binary_log_loss_of_two, partials_of_binary_log_loss> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_lmgamma>
    : kernel_of_two_operands_by_stocks_partials<values_of_lmgamma_of_two, partials_of_lmgamma> {};
//// (cut FM2: binomial_coefficient_log and its Stan alias lchoose on kernel_of_two_operands_by_stocks_partials,
////  exact Stock 2.6.2 prim/fun/binomial_coefficient_log.hpp:83-151 value, domain checks, symmetry branch & partials)
struct values_of_binomial_coefficient_log_of_two
    : values_of_an_incomplete_gamma_of_two<each::binomial_coefficient_log_of_two> {};
struct partials_of_binomial_coefficient_log {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            double* const da = first ? op.scratch.col(0).data() : nullptr;
            double* const db = second ? op.scratch.col(1).data() : nullptr;
            for (long i = 0; i < n; i++) {
                  const double n_dbl = x[i];
                  const double k_dbl = z[i];
                  if (stan::math::is_any_nan(n_dbl, k_dbl)) {
                        if (first) da[i] = 0.0;
                        if (second) db[i] = 0.0;
                        continue;
                  }
                  const bool swapped = (n_dbl > -1.0 && k_dbl > n_dbl / 2.0 + 1e-8);
                  const double k_eff = swapped ? (n_dbl - k_dbl) : k_dbl;
                  const double n_plus_1 = n_dbl + 1.0;
                  const double n_plus_1_mk = n_plus_1 - k_eff;
                  const double digamma_n_plus_1_mk = stan::math::digamma(n_plus_1_mk);
                  double dn = 0.0;
                  if (first) {
                        if (n_dbl == -1.0) {
                              dn = (k_eff == 0.0) ? 0.0 : stan::math::NEGATIVE_INFTY;
                        } else {
                              dn = stan::math::digamma(n_plus_1) - digamma_n_plus_1_mk;
                        }
                  }
                  double dk = 0.0;
                  if (second || (first && swapped)) {
                        if (k_eff == 0.0 && n_dbl == -1.0) {
                              dk = stan::math::NEGATIVE_INFTY;
                        } else if (k_eff == -1.0) {
                              dk = stan::math::INFTY;
                        } else {
                              dk = digamma_n_plus_1_mk - stan::math::digamma(k_eff + 1.0);
                        }
                  }
                  if (swapped) {
                        if (first) da[i] = a[i] * (dn + dk);
                        if (second) db[i] = a[i] * (-dk);
                  } else {
                        if (first) da[i] = a[i] * dn;
                        if (second) db[i] = a[i] * dk;
                  }
            }
            if (first) add_into_the_operand(op, 0, b, n, column_t(da, n));
            if (second) add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_binomial_coefficient_log>
    : kernel_of_two_operands_by_stocks_partials<values_of_binomial_coefficient_log_of_two,
                                                partials_of_binomial_coefficient_log> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_lchoose>
    : kernel_of_two_operands_by_stocks_partials<values_of_binomial_coefficient_log_of_two,
                                                partials_of_binomial_coefficient_log> {};
//// (cut FM3: pow and ldexp on kernel_of_two_operands_by_stocks_partials, exact Stock 2.6.2
////  rev/fun/pow.hpp:139-189 & rev/fun/ldexp.hpp:11-20 analytic partials into pre-allocated op.scratch.col(0..1))
struct values_of_pow_of_two : values_of_an_incomplete_gamma_of_two<each::pow_of_two> {};
struct values_of_ldexp_of_two : values_of_an_incomplete_gamma_of_two<each::ldexp_of_two> {};
struct partials_of_pow {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool second,
                                        const X& x,
                                        const Z& z,
                                        const column_t& y,
                                        const column_t& a) {

            double* const da = first ? op.scratch.col(0).data() : nullptr;
            double* const db = second ? op.scratch.col(1).data() : nullptr;
            for (long i = 0; i < n; i++) {
                  const double bv = x[i];
                  const double ev = z[i];
                  if (bv == 0.0) {
                        if (first) da[i] = (!second && ev == 1.0) ? a[i] : 0.0;
                        if (second) db[i] = 0.0;
                  } else {
                        const double ay = a[i] * y[i];
                        if (first) da[i] = ay * ev / bv;
                        if (second) db[i] = ay * std::log(bv);
                  }
            }
            if (first) add_into_the_operand(op, 0, b, n, column_t(da, n));
            if (second) add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
struct partials_of_ldexp {

      template <typename X, typename Z>
      static void add_into_the_operands(operation& op,
                                        const long b,
                                        const long n,
                                        const bool first,
                                        const bool,
                                        const X&,
                                        const Z& z,
                                        const column_t&,
                                        const column_t& a) {

            if (!first) return;
            double* const da = op.scratch.col(0).data();
            for (long i = 0; i < n; i++) {
                  da[i] = std::ldexp(a[i], static_cast<int>(z[i]));
            }
            add_into_the_operand(op, 0, b, n, column_t(da, n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_pow>
    : kernel_of_two_operands_by_stocks_partials<values_of_pow_of_two, partials_of_pow> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_ldexp>
    : kernel_of_two_operands_by_stocks_partials<values_of_ldexp_of_two, partials_of_ldexp> {};

//// (cut IB1) inc_beta and inv_inc_beta of three operands (each a column or one number, kernel_of_fma's takes), row by
//// row: Stan's own value of the three numbers; the reverse works out stock 2.6.2 rev/fun's own partials of each row,
//// adj times each, into op.scratch columns 0, 1, 2 (the 3 default scratch columns, made in the workspace once, as
//// kernel_of_two_extrema's reverse uses them), then adds each column into its operand if it has adjoints.
//// (rev/fun/inc_beta.hpp, the vvv chain, all its partials worked out as stock does)
struct partials_of_inc_beta {

      static double value(const double a,
                          const double b,
                          const double c) {

            return stan::math::inc_beta(a, b, c);

      }
      static void partials(const double adj,
                           const double,
                           const double a,
                           const double b,
                           const double c,
                           const bool,
                           const bool,
                           const bool,
                           double& in_a,
                           double& in_b,
                           double& in_c) {

            double d_a;
            double d_b;
            const double beta_ab = stan::math::beta(a, b);
            stan::math::grad_reg_inc_beta(d_a, d_b, a, b, c, stan::math::digamma(a), stan::math::digamma(b),
                                          stan::math::digamma(a + b), beta_ab);
            in_a = adj * d_a;
            in_b = adj * d_b;
            in_c = adj * std::pow(1 - c, b - 1) * std::pow(c, a - 1) / beta_ab;

      }

};
//// (rev/fun/inv_inc_beta.hpp: w = the row's value; each partial only for an operand with adjoints, as stock's
////  is_constant_all; the 3F2 lists of 3 and 2 numbers read in place, H3F2)
struct partials_of_inv_inc_beta {

      static double value(const double a,
                          const double b,
                          const double p) {

            return stan::math::inv_inc_beta(a, b, p);

      }
      static void partials(const double adj,
                           const double w,
                           const double a_val,
                           const double b_val,
                           const double,
                           const bool first,
                           const bool second,
                           const bool third,
                           double& in_a,
                           double& in_b,
                           double& in_p) {

            const double log_w = std::log(w);
            const double log1m_w = stan::math::log1m(w);
            const double one_m_a = 1 - a_val;
            const double one_m_b = 1 - b_val;
            const double one_m_w = 1 - w;
            const double ap1 = a_val + 1;
            const double bp1 = b_val + 1;
            const double lbeta_ab = stan::math::lbeta(a_val, b_val);
            const double digamma_apb = stan::math::digamma(a_val + b_val);
            if (first) {
                  const double da1 = std::exp(one_m_b * log1m_w + one_m_a * log_w);
                  const double da2
                      = a_val * log_w + 2 * stan::math::lgamma(a_val)
                        + std::log(stan::math::hypergeometric_3F2({a_val, a_val, one_m_b}, {ap1, ap1}, w))
                        - 2 * stan::math::lgamma(ap1);
                  const double da3 = stan::math::inc_beta(a_val, b_val, w) * std::exp(lbeta_ab)
                                     * (log_w - stan::math::digamma(a_val) + digamma_apb);
                  in_a = adj * da1 * (std::exp(da2) - da3);
            }
            if (second) {
                  const double db1 = (w - 1) * std::exp(-b_val * log1m_w + one_m_a * log_w);
                  const double db2
                      = 2 * stan::math::lgamma(b_val)
                        + std::log(stan::math::hypergeometric_3F2({b_val, b_val, one_m_a}, {bp1, bp1}, one_m_w))
                        - 2 * stan::math::lgamma(bp1) + b_val * log1m_w;
                  const double db3 = stan::math::inc_beta(b_val, a_val, one_m_w) * std::exp(lbeta_ab)
                                     * (log1m_w - stan::math::digamma(b_val) + digamma_apb);
                  in_b = adj * db1 * (std::exp(db2) - db3);
            }
            if (third) in_p = adj * std::exp(one_m_b * log1m_w + one_m_a * log_w + lbeta_ab);

      }

};
template <typename Partials>
struct kernel_of_three_operands_by_stocks_partials {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return kernel_of_fma::template takes<Plain>(o, n);

      }
      static long choose(operation& op) {

            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            with_the_operands<3>(op, b, n, true, [&](const auto& x, const auto& y, const auto& z) {

                  for (long i = 0; i < n; i++) {
                        op.values.coeffRef(i) = Partials::value(x.coeff(i), y.coeff(i), z.coeff(i));
                  }

            });

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool first = adjoints_go_to(op, 0);
            const bool second = adjoints_go_to(op, 1);
            const bool third = adjoints_go_to(op, 2);
            if (!first && !second && !third) return;
            with_the_operands<3>(op, b, n, false, [&](const auto& x, const auto& y, const auto& z) {

                  for (long i = 0; i < n; i++) {
                        Partials::partials(op.adjoints.coeff(i), op.values.coeff(i), x.coeff(i), y.coeff(i), z.coeff(i),
                                           first, second, third, op.scratch.coeffRef(i, 0), op.scratch.coeffRef(i, 1),
                                           op.scratch.coeffRef(i, 2));
                  }
                  if (first) add_into_the_operand(op, 0, b, n, column_t(op.scratch.col(0).data(), n));
                  if (second) add_into_the_operand(op, 1, b, n, column_t(op.scratch.col(1).data(), n));
                  if (third) add_into_the_operand(op, 2, b, n, column_t(op.scratch.col(2).data(), n));

            });

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_inc_beta> : kernel_of_three_operands_by_stocks_partials<partials_of_inc_beta> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_inv_inc_beta>
    : kernel_of_three_operands_by_stocks_partials<partials_of_inv_inc_beta> {};
//// (rev/fun/log_falling_factorial.hpp: both operands real, its vv / vd / dv chains one rule: GP1's kernel as it is)
template <>
struct kernel_of<::nico::chunked_var::call::of_log_falling_factorial>
    : kernel_of_an_incomplete_gamma_of_two<values_of_log_falling_factorial_of_two,
                                           each::log_falling_factorial_partial_in_a,
                                           each::log_falling_factorial_partial_in_b> {};

//// (two-operand NicoSIMD kernels on chunk columns, with scalar broadcast on scratch 3, 4)
template <typename K>
struct kernel_of_two_operands_of_NicoSIMD {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return kernel_of_two_operands<values_of_sum_of_two>::template takes<Plain>(o, n);

      }
      static long choose(operation& op) {

            op.scratch_columns = 5;
            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      static const double* operand_values(operation& op,
                                          const int j,
                                          const long b,
                                          const long n,
                                          const int scratch_col) {

            const operand& o = op.operands[j];
            if (is_one(o)) {
                  double* const c = op.scratch.col(scratch_col).data();
                  const double v = number_of(o);
                  std::fill(c, c + n, v);
                  return c;
            }
            return column_of(op, j, b, n, true);

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const double* const a = operand_values(op, 0, b, n, 3);
            const double* const z = operand_values(op, 1, b, n, 4);
            K::value(a, z, op.values.data(), static_cast<int>(n));

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const bool g0 = adjoints_go_to(op, 0);
            const bool g1 = adjoints_go_to(op, 1);
            if (!g0 && !g1) return;
            const double* const a = operand_values(op, 0, b, n, 3);
            const double* const z = operand_values(op, 1, b, n, 4);
            double* const da = op.scratch.col(0).data();
            double* const db = op.scratch.col(1).data();
            K::derivative(a, z, op.values.data(), op.adjoints.data(), da, db, static_cast<int>(n));
            if (g0) add_into_the_operand(op, 0, b, n, column_t(da, n));
            if (g1) add_into_the_operand(op, 1, b, n, column_t(db, n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_inv_Phi_from_log_p>
    : kernel_of_two_operands_of_NicoSIMD<::nico::chunked_var::kernel_nico_inv_Phi_from_log_p> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_log_diff_exp>
    : kernel_of_two_operands_of_NicoSIMD<::nico::chunked_var::kernel_nico_log_diff_exp> {};

//// (row-wise log_sum_exp over C columns via NicoSIMD's SIMD k_exp/k_log; template defers bridge.o)
template <typename K>
struct kernel_of_lse2d_of_NicoSIMD {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!is_a_column_of_var<Plain>::value || n < 1 || n > max_operands) return false;
            for (int j = 0; j < n; j++) {
                  if (!is_cut(o[j]) || o[j].cols != 1) return false;
            }
            return true;

      }
      static long choose(operation& op) {

            op.scratch_columns = 3;
            op.forward = &forward;
            op.reverse = &reverse;
            return 0;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const int C = op.n_operands;
            const double* cols[max_operands];
            for (int j = 0; j < C; j++) cols[j] = column_of(op, j, b, n, true);
            K::value_columns(
                cols, C, static_cast<int>(n), op.values.data(),
                op.scratch.col(0).data(), op.scratch.col(1).data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const int C = op.n_operands;
            const double* const y = op.values.data();
            const double* const dy = op.adjoints.data();
            double* const weights = op.scratch.col(0).data();
            for (int j = 0; j < C; j++) {
                  if (!adjoints_go_to(op, j)) continue;
                  const double* const c = column_of(op, j, b, n, true);
                  K::derivative_column(c, y, dy, static_cast<int>(n), weights);
                  add_into_the_operand(op, j, b, n, column_t(weights, n));
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_log_sum_exp_2d>
    : kernel_of_lse2d_of_NicoSIMD<::nico::chunked_var::kernel_nico_log_sum_exp_2d> {};


////
//// ---- multiply: a number times a column, or the rows of a matrix of numbers times a small vector ----------------
////
inline std::atomic<std::uint64_t>& glm_model_instance_epoch() noexcept {

      static std::atomic<std::uint64_t> epoch{1ULL};
      return epoch;

}
inline constexpr long glm_packed_tile_rows = 0L;
struct matrix_rm_entry {

      std::uint64_t epoch = 0ULL;
      const double* src = nullptr;
      long rows = 0;
      long cols = 0;
      long leading = 0;
      double sample[8] = {};
      std::size_t elems = 0;
      std::shared_ptr<const std::vector<double>> data;

};
struct matrix_rm_registry {

      std::mutex mtx;
      std::deque<matrix_rm_entry> entries;

};
inline matrix_rm_registry& matrix_rm_designs() {

      static matrix_rm_registry reg;
      return reg;

}
struct matrix_rm_tl_cache {

      std::uint64_t epoch = 0ULL;
      long first_eval = -1L;
      int count = 0;
      const double* src[8] = {};
      long rows[8] = {};
      long cols[8] = {};
      long leading[8] = {};
      double sample[8][8] = {};
      std::shared_ptr<const std::vector<double>> data[8] = {};
      long verified_eval[8] = {-1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L};
      long verified_closing[8] = {-1L, -1L, -1L, -1L, -1L, -1L, -1L, -1L};
      bool full_verified[8] = {};

};
inline void fill_matrix_rm_sample(const double* const src,
                                  const long rows,
                                  const long cols,
                                  const long leading,
                                  double* const out) noexcept {

      const long c0 = 0;
      const long c1 = cols > 1 ? cols / 2 : 0;
      const long c2 = cols - 1;
      out[0] = src[c0 * leading];
      out[1] = src[c2 * leading];
      out[2] = src[(rows / 2) + c1 * leading];
      out[3] = src[(rows - 1) + c0 * leading];
      out[4] = src[(rows - 1) + c2 * leading];
      out[5] = src[(rows / 3) + c1 * leading];
      out[6] = src[(2 * rows / 3) + c0 * leading];
      out[7] = src[(2 * rows / 3) + c2 * leading];

}
inline bool matrix_rm_matches(const matrix_rm_entry& e,
                              const std::uint64_t cur_epoch,
                              const double* const src,
                              const long rows,
                              const long cols,
                              const long leading) noexcept {

      if (e.epoch != cur_epoch || e.src != src || e.rows != rows
          || e.cols != cols || e.leading != leading) {
            return false;
      }
      double cur[8];
      fill_matrix_rm_sample(src, rows, cols, leading, cur);
      return std::memcmp(e.sample, cur, sizeof(cur)) == 0;

}
inline bool matrix_rm_matches_full(const std::vector<double>& rm_data,
                                   const double* const src,
                                   const long rows,
                                   const long cols,
                                   const long leading) noexcept {

      if (rm_data.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)) {
            return false;
      }
      const double* const rm = rm_data.data();
      for (long r0 = 0; r0 < rows; r0 += 64L) {
            const long r_end = std::min(rows, r0 + 64L);
            for (long c = 0; c < cols; c++) {
                  const double* const col_ptr = src + static_cast<std::size_t>(c) * static_cast<std::size_t>(leading);
                  for (long r = r0; r < r_end; r++) {
                        if (std::memcmp(
                                &rm[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols)
                                    + static_cast<std::size_t>(c)],
                                &col_ptr[r], sizeof(double))
                            != 0) {
                              return false;
                        }
                  }
            }
      }
      return true;

}
//// (pure-Eigen contiguous row-major copy of an unchanging dense data matrix, keyed by pointer + full check)
inline const double* find_or_make_row_major_layout(const double* const src,
                                                   const long rows,
                                                   const long cols,
                                                   const long leading) {

      if (stan_calls_chunking_only()) return nullptr;
      if (src == nullptr || !bigger_than_min_of_50_and_chunk_size(rows) || cols <= 0L || leading < rows) return nullptr;
      if (is_on_the_stack(src)
          || (stan::math::ChainableStack::instance_ != nullptr
              && stan::math::ChainableStack::instance_->memalloc_.in_stack(src))) {
            return nullptr;
      }
      const std::uint64_t cur_epoch = glm_model_instance_epoch().load(std::memory_order_acquire);
      const state_of_the_thread& st = state_of_this_thread();
      const long cur_eval = st.evaluations;
      const long cur_closing = st.closings_entered;
      struct the_row_major_layouts_of_the_chain {};
      matrix_rm_tl_cache& tl
          = ::nico::made_once_per_chain::object_made_once<matrix_rm_tl_cache, the_row_major_layouts_of_the_chain>();
      if (tl.epoch != cur_epoch) {
            tl.epoch = cur_epoch;
            tl.first_eval = cur_eval;
            tl.count = 0;
            for (int i = 0; i < 8; i++) {
                  tl.src[i] = nullptr;
                  tl.data[i].reset();
                  tl.verified_eval[i] = -1L;
                  tl.verified_closing[i] = -1L;
                  tl.full_verified[i] = false;
            }
      }
      for (int i = 0; i < tl.count; i++) {
            if (tl.src[i] == src && tl.rows[i] == rows && tl.cols[i] == cols
                && tl.leading[i] == leading && tl.data[i] != nullptr) {
                  bool ok = true;
                  if (cur_eval < tl.verified_eval[i] || cur_eval <= 1L || !tl.full_verified[i]) {
                        ok = matrix_rm_matches_full(*tl.data[i], src, rows, cols, leading);
                        if (ok) {
                              fill_matrix_rm_sample(src, rows, cols, leading, tl.sample[i]);
                              tl.full_verified[i] = true;
                        }
                  } else if (tl.verified_eval[i] != cur_eval || tl.verified_closing[i] != cur_closing) {
                        double cur[8];
                        fill_matrix_rm_sample(src, rows, cols, leading, cur);
                        ok = std::memcmp(tl.sample[i], cur, sizeof(cur)) == 0;
                  }
                  if (ok) {
                        tl.verified_eval[i] = cur_eval;
                        tl.verified_closing[i] = cur_closing;
                        return tl.data[i]->data();
                  }
                  tl.src[i] = nullptr;
                  tl.data[i].reset();
                  tl.full_verified[i] = false;
            }
      }
      const bool can_populate = (st.completed == 0 || cur_eval == tl.first_eval);
      if (!can_populate || tl.count >= 8) return nullptr;
      matrix_rm_registry& reg = matrix_rm_designs();
      std::lock_guard<std::mutex> lk(reg.mtx);
      for (std::size_t i = 0; i < reg.entries.size(); i++) {
            matrix_rm_entry& e = reg.entries[i];
            if (matrix_rm_matches(e, cur_epoch, src, rows, cols, leading)
                && e.data != nullptr
                && matrix_rm_matches_full(*e.data, src, rows, cols, leading)) {
                  const int idx = tl.count++;
                  tl.src[idx] = src;
                  tl.rows[idx] = rows;
                  tl.cols[idx] = cols;
                  tl.leading[idx] = leading;
                  std::memcpy(tl.sample[idx], e.sample, sizeof(e.sample));
                  tl.data[idx] = e.data;
                  tl.verified_eval[idx] = cur_eval;
                  tl.verified_closing[idx] = cur_closing;
                  tl.full_verified[idx] = true;
                  return e.data->data();
            }
      }
      while (!reg.entries.empty() && reg.entries.front().epoch != cur_epoch) {
            reg.entries.pop_front();
      }
      constexpr std::size_t max_rm_entries = 8;
      constexpr std::size_t max_rm_doubles = 67108864ULL;
      const std::size_t need_elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
      std::size_t cur_elems = 0;
      for (const auto& e : reg.entries) cur_elems += e.elems;
      while (!reg.entries.empty()
             && (reg.entries.size() >= max_rm_entries || cur_elems + need_elems > max_rm_doubles)) {
            cur_elems -= reg.entries.front().elems;
            reg.entries.pop_front();
      }
      auto vec = std::make_shared<std::vector<double>>(need_elems);
      Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(vec->data(), rows, cols) =
          Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
              src, rows, cols, Eigen::OuterStride<>(leading));
      std::shared_ptr<const std::vector<double>> sp = std::move(vec);
      reg.entries.emplace_back();
      matrix_rm_entry& created = reg.entries.back();
      created.epoch = cur_epoch;
      created.src = src;
      created.rows = rows;
      created.cols = cols;
      created.leading = leading;
      created.elems = need_elems;
      fill_matrix_rm_sample(src, rows, cols, leading, created.sample);
      created.data = sp;
      const int idx = tl.count++;
      tl.src[idx] = src;
      tl.rows[idx] = rows;
      tl.cols[idx] = cols;
      tl.leading[idx] = leading;
      std::memcpy(tl.sample[idx], created.sample, sizeof(created.sample));
      tl.data[idx] = sp;
      tl.verified_eval[idx] = cur_eval;
      tl.verified_closing[idx] = cur_closing;
      tl.full_verified[idx] = true;
      return sp->data();

}
template <typename Unused = void>
inline const double* nico_find_or_make_glm_packed_rm(const double* const src,
                                                     const long rows,
                                                     const long cols,
                                                     const long leading,
                                                     long& k_pad_out) {

      if (stan_calls_chunking_only() || src == nullptr || !bigger_than_min_of_50_and_chunk_size(rows) || cols <= 0L || leading < rows) return nullptr;
      if (is_on_the_stack(src)
          || (stan::math::ChainableStack::instance_ != nullptr
              && stan::math::ChainableStack::instance_->memalloc_.in_stack(src))) {
            return nullptr;
      }
      const std::uint64_t cur_epoch = glm_model_instance_epoch().load(std::memory_order_acquire);
      const state_of_the_thread& st = state_of_this_thread();
      return ::nico::chunked_var::kernel_nico_glm_packed_rm<Unused>::find_or_make(
          src, rows, cols, leading, k_pad_out, cur_epoch,
          st.evaluations, st.closings_entered, st.completed);

}
struct rows_of_a_matrix_times_a_vector {

      static void forward(operation& op,
                          const long b,
                          const long n) {

            const operand& m = op.operands[0];
            const operand& v = op.operands[1];
            const long K = v.rows;
            const bool of_vars = v.kind == small_vars || v.kind == cut_vars;
            double* const __restrict__ sv = op.small_values.data();
            if (of_vars) {
                  const long st = v.stride;
                  for (long k = 0; k < K; k++) sv[k] = v.vars[k * st].vi_->val_;
            } else {
                  const long st = v.stride;
                  for (long k = 0; k < K; k++) sv[k] = v.numbers[k * st];
            }
            double* const __restrict__ out = op.values.data();
            if (K == 0) {
                  std::fill(out, out + n, 0.0);
                  return;
            }
            if (op.rows != nullptr) {
                  if (stan_calls_chunking_only()
                      && op.name != static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) {
                        const long* const __restrict__ r = op.rows;
                        const long ld = m.leading;
                        for (long i = 0; i < n; i++) {
                              const long ri = r[i];
                              double acc = 0.0;
                              for (long k = 0; k < K; k++) acc += sv[k] * m.numbers[ri + k * ld];
                              out[i] = acc;
                        }
                        return;
                  }
                  //// (the rows given by an index read above it: column-outer 4-way gather in L1)
                  const long* const __restrict__ r = op.rows;
                  const long ld = m.leading;
                  long k = 0;
                  if (K >= 4) {
                        const double s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3];
                        const double* const c0 = m.numbers;
                        const double* const c1 = c0 + ld;
                        const double* const c2 = c1 + ld;
                        const double* const c3 = c2 + ld;
                        for (long i = 0; i < n; i++) {
                              const long ri = r[i];
                              out[i] = (s0 * c0[ri] + s1 * c1[ri]) + (s2 * c2[ri] + s3 * c3[ri]);
                        }
                        k = 4;
                  } else {
                        const double s0 = sv[0];
                        const double* const c0 = m.numbers;
                        for (long i = 0; i < n; i++) out[i] = s0 * c0[r[i]];
                        k = 1;
                  }
                  for (; k + 4 <= K; k += 4) {
                        const double s0 = sv[k], s1 = sv[k + 1], s2 = sv[k + 2], s3 = sv[k + 3];
                        const double* const c0 = m.numbers + k * ld;
                        const double* const c1 = c0 + ld;
                        const double* const c2 = c1 + ld;
                        const double* const c3 = c2 + ld;
                        for (long i = 0; i < n; i++) {
                              const long ri = r[i];
                              out[i] += (s0 * c0[ri] + s1 * c1[ri]) + (s2 * c2[ri] + s3 * c3[ri]);
                        }
                  }
                  if (k + 2 <= K) {
                        const double s0 = sv[k], s1 = sv[k + 1];
                        const double* const c0 = m.numbers + k * ld;
                        const double* const c1 = c0 + ld;
                        for (long i = 0; i < n; i++) {
                              const long ri = r[i];
                              out[i] += s0 * c0[ri] + s1 * c1[ri];
                        }
                        k += 2;
                  }
                  if (k < K) {
                        const double s0 = sv[k];
                        const double* const c0 = m.numbers + k * ld;
                        for (long i = 0; i < n; i++) out[i] += s0 * c0[r[i]];
                  }
                  return;
            }
            //// (nico_multiply-only; A1 stan_calls_chunking_only() never reaches this branch, caller operations_piece_08.hpp nico_multiply; 16-column register unroll within one chunk)
            if ((!stan_calls_chunking_only() || op.name == static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) && K <= 16) {
                  const long ld = m.leading;
                  const double* const base = m.numbers + b;
                  long k = 0;
                  if (K >= 8) {
                        const double s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3];
                        const double s4 = sv[4], s5 = sv[5], s6 = sv[6], s7 = sv[7];
                        const double* const __restrict__ c0 = base;
                        const double* const __restrict__ c1 = c0 + ld;
                        const double* const __restrict__ c2 = c1 + ld;
                        const double* const __restrict__ c3 = c2 + ld;
                        const double* const __restrict__ c4 = c3 + ld;
                        const double* const __restrict__ c5 = c4 + ld;
                        const double* const __restrict__ c6 = c5 + ld;
                        const double* const __restrict__ c7 = c6 + ld;
#pragma GCC ivdep
                        for (long i = 0; i < n; i++) {
                              out[i] = ((s0 * c0[i] + s1 * c1[i]) + (s2 * c2[i] + s3 * c3[i]))
                                     + ((s4 * c4[i] + s5 * c5[i]) + (s6 * c6[i] + s7 * c7[i]));
                        }
                        k = 8;
                  } else if (K >= 4) {
                        const double s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3];
                        const double* const __restrict__ c0 = base;
                        const double* const __restrict__ c1 = c0 + ld;
                        const double* const __restrict__ c2 = c1 + ld;
                        const double* const __restrict__ c3 = c2 + ld;
#pragma GCC ivdep
                        for (long i = 0; i < n; i++) {
                              out[i] = (s0 * c0[i] + s1 * c1[i]) + (s2 * c2[i] + s3 * c3[i]);
                        }
                        k = 4;
                  } else {
                        const double s0 = sv[0];
                        const double* const __restrict__ c0 = base;
                        for (long i = 0; i < n; i++) out[i] = s0 * c0[i];
                        k = 1;
                  }
                  for (; k + 4 <= K; k += 4) {
                        const double s0 = sv[k], s1 = sv[k + 1], s2 = sv[k + 2], s3 = sv[k + 3];
                        const double* const __restrict__ c0 = base + k * ld;
                        const double* const __restrict__ c1 = c0 + ld;
                        const double* const __restrict__ c2 = c1 + ld;
                        const double* const __restrict__ c3 = c2 + ld;
                        for (long i = 0; i < n; i++) {
                              out[i] += (s0 * c0[i] + s1 * c1[i]) + (s2 * c2[i] + s3 * c3[i]);
                        }
                  }
                  if (k + 2 <= K) {
                        const double s0 = sv[k], s1 = sv[k + 1];
                        const double* const __restrict__ c0 = base + k * ld;
                        const double* const __restrict__ c1 = c0 + ld;
                        for (long i = 0; i < n; i++) out[i] += s0 * c0[i] + s1 * c1[i];
                        k += 2;
                  }
                  if (k < K) {
                        const double s0 = sv[k];
                        const double* const __restrict__ c0 = base + k * ld;
                        for (long i = 0; i < n; i++) out[i] += s0 * c0[i];
                  }
                  return;
            }
            Eigen::Map<Eigen::Matrix<double, -1, 1>> y(out, n);
            if (!has_adjoints(m) && m.numbers != nullptr && m.rows == op.R && m.leading >= m.rows) {
                  if (const double* const rm = find_or_make_row_major_layout(m.numbers, m.rows, K, m.leading)) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> Xrm(
                            rm + b * K, n, K);
                        y.noalias() = Xrm * Eigen::Map<const Eigen::Matrix<double, -1, 1>>(sv, K);
                        return;
                  }
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X(
                m.numbers + b, n, K, Eigen::OuterStride<>(m.leading));
            y.noalias() = X * op.small_values;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const operand& m = op.operands[0];
            const operand& v = op.operands[1];
            const bool is_aos = v.kind == small_vars || v.kind == cut_vars;
            const bool is_soa = v.kind == small_soa_vars || v.kind == cut_soa_vars;
            if (!is_aos && !is_soa) return;
            const long K = v.rows;
            const long st = v.stride;
            if (op.rows != nullptr) {
                  const double* const __restrict__ ap = op.adjoints.data();
                  const long* const __restrict__ r = op.rows;
                  const long ld = m.leading;
                  if (stan_calls_chunking_only()
                      && op.name != static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) {
                        for (long k = 0; k < K; k++) {
                              const double* const c0 = m.numbers + k * ld;
                              double g0 = 0.0;
                              for (long i = 0; i < n; i++) g0 += ap[i] * c0[r[i]];
                              if (is_aos) v.vars[k * st].vi_->adj_ += g0;
                              else v.adjoints[k * st] += g0;
                        }
                        return;
                  }
                  long k = 0;
                  for (; k + 4 <= K; k += 4) {
                        const double* const c0 = m.numbers + k * ld;
                        const double* const c1 = c0 + ld;
                        const double* const c2 = c1 + ld;
                        const double* const c3 = c2 + ld;
                        double g0 = 0.0;
                        double g1 = 0.0;
                        double g2 = 0.0;
                        double g3 = 0.0;
                        for (long i = 0; i < n; i++) {
                              const double ai = ap[i];
                              const long ri = r[i];
                              g0 += ai * c0[ri];
                              g1 += ai * c1[ri];
                              g2 += ai * c2[ri];
                              g3 += ai * c3[ri];
                        }
                        if (is_aos) {
                              v.vars[k * st].vi_->adj_ += g0;
                              v.vars[(k + 1) * st].vi_->adj_ += g1;
                              v.vars[(k + 2) * st].vi_->adj_ += g2;
                              v.vars[(k + 3) * st].vi_->adj_ += g3;
                        } else {
                              v.adjoints[k * st] += g0;
                              v.adjoints[(k + 1) * st] += g1;
                              v.adjoints[(k + 2) * st] += g2;
                              v.adjoints[(k + 3) * st] += g3;
                        }
                  }
                  for (; k < K; k++) {
                        const double* const c0 = m.numbers + k * ld;
                        double g0 = 0.0;
                        for (long i = 0; i < n; i++) g0 += ap[i] * c0[r[i]];
                        if (is_aos) v.vars[k * st].vi_->adj_ += g0;
                        else v.adjoints[k * st] += g0;
                  }
                  return;
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a(op.adjoints.data(), n);
            //// (nico_multiply-only; A1 stan_calls_chunking_only() never reaches this branch, caller operations_piece_08.hpp nico_multiply; 16-column register unroll within one chunk)
            if ((!stan_calls_chunking_only() || op.name == static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) && K <= 16) {
                  const long ld = m.leading;
                  const double* const base = m.numbers + b;
                  for (long k = 0; k < K; k++) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> ck(base + k * ld, n);
                        const double dk = ck.dot(a);
                        if (is_aos) v.vars[k * st].vi_->adj_ += dk;
                        else v.adjoints[k * st] += dk;
                  }
                  return;
            }
            if (!has_adjoints(m) && m.numbers != nullptr && m.rows == op.R && m.leading >= m.rows) {
                  if (const double* const rm = find_or_make_row_major_layout(m.numbers, m.rows, K, m.leading)) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> Xrm(
                            rm + b * K, n, K);
                        op.small_adjoints.head(K).noalias() = Xrm.transpose() * a;
                        if (is_aos) {
                              for (long k = 0; k < K; k++) v.vars[k * st].vi_->adj_ += op.small_adjoints.coeff(k);
                        } else {
                              for (long k = 0; k < K; k++) v.adjoints[k * st] += op.small_adjoints.coeff(k);
                        }
                        return;
                  }
            }
            const Eigen::Map<
                const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X(
                m.numbers + b, n, K, Eigen::OuterStride<>(m.leading));
            op.small_adjoints.noalias() = X.transpose() * a;
            if (is_aos) {
                  for (long k = 0; k < K; k++) v.vars[k * st].vi_->adj_ += op.small_adjoints.coeff(k);
            } else {
                  for (long k = 0; k < K; k++) v.adjoints[k * st] += op.small_adjoints.coeff(k);
            }

      }
      static bool same_dense_matrix(const operation& a,
                                    const operation& b_op) noexcept {

            if (b_op.name != a.name || b_op.forward != &forward || b_op.rows != nullptr) return false;
            const operand& ma = a.operands[0];
            const operand& mb = b_op.operands[0];
            return ma.numbers != nullptr && ma.numbers == mb.numbers
                && ma.rows == mb.rows && ma.leading == mb.leading
                && a.operands[1].rows == b_op.operands[1].rows
                && has_adjoints(ma) == has_adjoints(mb)
                && ma.kind == mb.kind;

      }
      static void forward_batch(operation* const* ops,
                                const int M,
                                const long b,
                                const long n) {

            const operand& m = ops[0]->operands[0];
            const long K = ops[0]->operands[1].rows;
            for (int t = 0; t < M; t++) {
                  operation& op = *ops[t];
                  const operand& v = op.operands[1];
                  double* const __restrict__ sv = op.small_values.data();
                  const long st = v.stride;
                  if (v.kind == small_vars || v.kind == cut_vars) {
                        for (long k = 0; k < K; k++) sv[k] = v.vars[k * st].vi_->val_;
                  } else {
                        for (long k = 0; k < K; k++) sv[k] = v.numbers[k * st];
                  }
            }
            if (K == 0) {
                  for (int t = 0; t < M; t++) {
                        std::fill(ops[t]->values.data(), ops[t]->values.data() + n, 0.0);
                  }
                  return;
            }
            //// (nico_multiply-only; A1 stan_calls_chunking_only() never reaches this branch, caller operations_piece_08.hpp nico_multiply; 16-column register unroll within one chunk)
            if ((!stan_calls_chunking_only() || ops[0]->name == static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) && K <= 16) {
                  const long ld = m.leading;
                  for (long s = 0; s < n; s += 64L) {
                        const long br = std::min(64L, n - s);
                        const double* const base = m.numbers + b + s;
                        for (int t = 0; t < M; t++) {
                              const double* const sv = ops[t]->small_values.data();
                              double* const __restrict__ out = ops[t]->values.data() + s;
                              long k = 0;
                              if (K >= 4) {
                                    const double s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3];
                                    const double* const __restrict__ c0 = base;
                                    const double* const __restrict__ c1 = c0 + ld;
                                    const double* const __restrict__ c2 = c1 + ld;
                                    const double* const __restrict__ c3 = c2 + ld;
                                    for (long i = 0; i < br; i++) {
                                          out[i] = (s0 * c0[i] + s1 * c1[i]) + (s2 * c2[i] + s3 * c3[i]);
                                    }
                                    k = 4;
                              } else {
                                    const double s0 = sv[0];
                                    const double* const __restrict__ c0 = base;
                                    for (long i = 0; i < br; i++) out[i] = s0 * c0[i];
                                    k = 1;
                              }
                              for (; k + 4 <= K; k += 4) {
                                    const double s0 = sv[k], s1 = sv[k + 1], s2 = sv[k + 2], s3 = sv[k + 3];
                                    const double* const __restrict__ c0 = base + k * ld;
                                    const double* const __restrict__ c1 = c0 + ld;
                                    const double* const __restrict__ c2 = c1 + ld;
                                    const double* const __restrict__ c3 = c2 + ld;
                                    for (long i = 0; i < br; i++) {
                                          out[i] += (s0 * c0[i] + s1 * c1[i]) + (s2 * c2[i] + s3 * c3[i]);
                                    }
                              }
                              if (k + 2 <= K) {
                                    const double s0 = sv[k], s1 = sv[k + 1];
                                    const double* const __restrict__ c0 = base + k * ld;
                                    const double* const __restrict__ c1 = c0 + ld;
                                    for (long i = 0; i < br; i++) out[i] += s0 * c0[i] + s1 * c1[i];
                                    k += 2;
                              }
                              if (k < K) {
                                    const double s0 = sv[k];
                                    const double* const __restrict__ c0 = base + k * ld;
                                    for (long i = 0; i < br; i++) out[i] += s0 * c0[i];
                              }
                        }
                  }
                  return;
            }
            for (int t = 0; t < M; t++) forward(*ops[t], b, n);

      }
      static void reverse_batch(operation* const* ops,
                                const int M,
                                const long b,
                                const long n) {

            const operand& m = ops[0]->operands[0];
            const long K = ops[0]->operands[1].rows;
            //// (nico_multiply-only; A1 stan_calls_chunking_only() never reaches this branch, caller operations_piece_08.hpp nico_multiply; 16-column register unroll within one chunk)
            if ((!stan_calls_chunking_only() || ops[0]->name == static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) && K <= 16 && K > 0) {
                  const long ld = m.leading;
                  for (long k = 0; k < K; k++) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> ck(m.numbers + b + k * ld, n);
                        for (int t = 0; t < M; t++) {
                              const operand& v = ops[t]->operands[1];
                              const bool is_aos = v.kind == small_vars || v.kind == cut_vars;
                              const bool is_soa = v.kind == small_soa_vars || v.kind == cut_soa_vars;
                              if (!is_aos && !is_soa) continue;
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> at(ops[t]->adjoints.data(), n);
                              const double dk = ck.dot(at);
                              if (is_aos) v.vars[k * v.stride].vi_->adj_ += dk;
                              else v.adjoints[k * v.stride] += dk;
                        }
                  }
                  return;
            }
            for (int t = 0; t < M; t++) reverse(*ops[t], b, n);

      }

};

//// (the rows of a matrix of numbers at an index, its chosen columns, times a small vector: one operation; the matrix
////  is read where it is at the rows the index gives for the chunk's rows, no column of it gathered first; operands:
////  the matrix, the vector, the index (from 1), the columns)
struct rows_at_an_index_of_a_matrix_times_a_vector {

      static void source_rows(operation& op,
                              const long b,
                              const long n) {

            const int* __restrict__ index = op.operands[2].integers;
            const long* __restrict__ rows = op.rows;
            long* __restrict__ source = op.rows_of_the_source;
            if (rows == nullptr) {
                  index += b;
                  for (long i = 0; i < n; i++) source[i] = index[i] - 1;
            } else {
                  for (long i = 0; i < n; i++) source[i] = index[rows[i]] - 1;
            }

      }
      //// (the places of the chunk where a run of rows of the matrix that follow one another starts, into the
      ////  first column of the operation's scratch; how many runs)
      static long runs_of_the_source(const long* __restrict__ source,
                                     const long n,
                                     long* __restrict__ starts) {

            long runs = 0;
            for (long i = 0; i < n; i++) {
                  if (i == 0 || source[i] != source[i - 1] + 1) starts[runs++] = i;
            }
            return runs;

      }
      static void forward(operation& op,
                          const long,
                          const long n) {

            const operand& m = op.operands[0];
            const operand& v = op.operands[1];
            const int* columns = op.operands[3].integers;
            const long K = v.rows;
            const long* __restrict__ source = op.rows_of_the_source;
            double* __restrict__ y = op.values.data();
            std::fill(y, y + n, 0.0);
            const bool of_vars = v.kind == small_vars || v.kind == cut_vars;
            //// (under the chunking-only switch, for Stan's own product: no run of rows read side by side and no four
            ////  columns in a pass; each row adds its columns in their order, the vector's values read once)
            if (stan_calls_chunking_only() && op.name != static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) {
                  const bool once = K > 0 && K <= op.scratch.rows();
                  double* const read_once = once ? op.scratch.col(0).data() : nullptr;
                  for (long k = 0; once && k < K; k++) read_once[k] = of_vars ? v.vars[k].vi_->val_ : v.numbers[k];
                  for (long i = 0; i < n; i++) {
                        const long row = source[i];
                        double sum = 0.0;
                        for (long k = 0; k < K; k++) {
                              const double value = once ? read_once[k]
                                                        : (of_vars ? v.vars[k].vi_->val_ : v.numbers[k]);
                              sum += value * m.numbers[row + static_cast<long>(columns[k]) * m.leading];
                        }
                        y[i] = sum;
                  }
                  return;
            }
            long* __restrict__ starts = reinterpret_cast<long*>(op.scratch.col(0).data());
            const long runs = runs_of_the_source(source, n, starts);
            //// (rows that follow one another, in runs of 4 or more on average: each run of a column read where it
            ////  is, as numbers side by side)
            using stretch_t = Eigen::Map<const Eigen::Array<double, -1, 1>>;
            const auto value_of = [&](const long k) { return of_vars ? v.vars[k].vi_->val_ : v.numbers[k]; };
            const auto column_of_the_matrix = [&](const long k) {

                  return m.numbers + static_cast<long>(columns[k]) * m.leading;

            };
            //// (four columns in a pass: each value read and written once for the four, each row adding its
            ////  columns in their order)
            long k = 0;
            if (4 * runs <= n) {
                  for (; k + 4 <= K; k += 4) {
                        const double v0 = value_of(k), v1 = value_of(k + 1);
                        const double v2 = value_of(k + 2), v3 = value_of(k + 3);
                        const double* __restrict__ c0 = column_of_the_matrix(k);
                        const double* __restrict__ c1 = column_of_the_matrix(k + 1);
                        const double* __restrict__ c2 = column_of_the_matrix(k + 2);
                        const double* __restrict__ c3 = column_of_the_matrix(k + 3);
                        for (long r = 0; r < runs; r++) {
                              const long first = starts[r];
                              const long count = (r + 1 < runs ? starts[r + 1] : n) - first;
                              const long from = source[first];
                              Eigen::Map<Eigen::Array<double, -1, 1>> values(y + first, count);
                              values = (((values + v0 * stretch_t(c0 + from, count))
                                         + v1 * stretch_t(c1 + from, count))
                                        + v2 * stretch_t(c2 + from, count))
                                       + v3 * stretch_t(c3 + from, count);
                        }
                  }
                  for (; k < K; k++) {
                        const double value = value_of(k);
                        const double* __restrict__ column = column_of_the_matrix(k);
                        for (long r = 0; r < runs; r++) {
                              const long first = starts[r];
                              const long count = (r + 1 < runs ? starts[r + 1] : n) - first;
                              Eigen::Map<Eigen::Array<double, -1, 1>>(y + first, count)
                                  += value * stretch_t(column + source[first], count);
                        }
                  }
                  return;
            }
            for (; k + 4 <= K; k += 4) {
                  const double v0 = value_of(k), v1 = value_of(k + 1);
                  const double v2 = value_of(k + 2), v3 = value_of(k + 3);
                  const double* __restrict__ c0 = column_of_the_matrix(k);
                  const double* __restrict__ c1 = column_of_the_matrix(k + 1);
                  const double* __restrict__ c2 = column_of_the_matrix(k + 2);
                  const double* __restrict__ c3 = column_of_the_matrix(k + 3);
                  for (long i = 0; i < n; i++) {
                        const long row = source[i];
                        double value = y[i];
                        value += c0[row] * v0;
                        value += c1[row] * v1;
                        value += c2[row] * v2;
                        value += c3[row] * v3;
                        y[i] = value;
                  }
            }
            for (; k < K; k++) {
                  const double value = value_of(k);
                  const double* __restrict__ column = column_of_the_matrix(k);
                  for (long i = 0; i < n; i++) y[i] += column[source[i]] * value;
            }

      }
      static void reverse(operation& op,
                          const long,
                          const long n) {

            const operand& m = op.operands[0];
            const operand& v = op.operands[1];
            const bool is_aos = v.kind == small_vars || v.kind == cut_vars;
            const bool is_soa = v.kind == small_soa_vars || v.kind == cut_soa_vars;
            if (!is_aos && !is_soa) return;
            const int* columns = op.operands[3].integers;
            const long K = v.rows;
            const long* __restrict__ source = op.rows_of_the_source;
            const double* __restrict__ a = op.adjoints.data();
            //// (under the chunking-only switch, for Stan's own product: each column's sum in the order of the rows,
            ////  one column after the other)
            if (stan_calls_chunking_only() && op.name != static_cast<int>(::nico::chunked_var::call::of_nico_multiply)) {
                  for (long k = 0; k < K; k++) {
                        const double* __restrict__ column = m.numbers + static_cast<long>(columns[k]) * m.leading;
                        double sum = 0.0;
                        for (long i = 0; i < n; i++) sum += a[i] * column[source[i]];
                        if (is_aos) v.vars[k].vi_->adj_ += sum;
                        else v.adjoints[k * v.stride] += sum;
                  }
                  return;
            }
            long* __restrict__ starts = reinterpret_cast<long*>(op.scratch.col(0).data());
            const long runs = runs_of_the_source(source, n, starts);
            if (4 * runs <= n) {
                  for (long k = 0; k < K; k++) {
                        const double* __restrict__ column = m.numbers + static_cast<long>(columns[k]) * m.leading;
                        double sum = 0.0;
                        for (long r = 0; r < runs; r++) {
                              const long first = starts[r];
                              const long count = (r + 1 < runs ? starts[r + 1] : n) - first;
                              sum += (Eigen::Map<const Eigen::Array<double, -1, 1>>(column + source[first], count)
                                      * Eigen::Map<const Eigen::Array<double, -1, 1>>(a + first, count)).sum();
                        }
                        if (is_aos) v.vars[k].vi_->adj_ += sum;
                        else v.adjoints[k * v.stride] += sum;
                  }
                  return;
            }
            //// (four columns in a pass, each column's sum in the order of the rows)
            long k = 0;
            for (; k + 4 <= K; k += 4) {
                  const double* __restrict__ c0 = m.numbers + static_cast<long>(columns[k]) * m.leading;
                  const double* __restrict__ c1 = m.numbers + static_cast<long>(columns[k + 1]) * m.leading;
                  const double* __restrict__ c2 = m.numbers + static_cast<long>(columns[k + 2]) * m.leading;
                  const double* __restrict__ c3 = m.numbers + static_cast<long>(columns[k + 3]) * m.leading;
                  double s0 = 0.0;
                  double s1 = 0.0;
                  double s2 = 0.0;
                  double s3 = 0.0;
                  for (long i = 0; i < n; i++) {
                        const long row = source[i];
                        const double adjoint = a[i];
                        s0 += c0[row] * adjoint;
                        s1 += c1[row] * adjoint;
                        s2 += c2[row] * adjoint;
                        s3 += c3[row] * adjoint;
                  }
                  if (is_aos) {
                        v.vars[k].vi_->adj_ += s0;
                        v.vars[k + 1].vi_->adj_ += s1;
                        v.vars[k + 2].vi_->adj_ += s2;
                        v.vars[k + 3].vi_->adj_ += s3;
                  } else {
                        v.adjoints[k * v.stride] += s0;
                        v.adjoints[(k + 1) * v.stride] += s1;
                        v.adjoints[(k + 2) * v.stride] += s2;
                        v.adjoints[(k + 3) * v.stride] += s3;
                  }
            }
            for (; k < K; k++) {
                  const double* __restrict__ column = m.numbers + static_cast<long>(columns[k]) * m.leading;
                  double sum = 0.0;
                  for (long i = 0; i < n; i++) sum += column[source[i]] * a[i];
                  if (is_aos) v.vars[k].vi_->adj_ += sum;
                  else v.adjoints[k * v.stride] += sum;
            }

      }

};

template <>
struct kernel_of<::nico::chunked_var::call::of_multiply> {

      static constexpr bool exists = true;
      static bool is_a_matrix_times_a_vector(const operand* o) {

            return o[0].kind == cut_numbers && !is_one(o[1])
                   && (o[1].kind == small_vars || o[1].kind == small_soa_vars || o[1].kind == small_numbers)
                   && o[1].cols == 1 && o[1].rows == o[0].cols;

      }
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            const bool is_col = is_a_column_of_var<Plain>::value;
            const bool is_row = std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value;
            if ((!is_col && !is_row) || n != 2) return false;
            if (is_col && is_a_matrix_times_a_vector(o)) return true;
            return (is_one(o[0]) && is_cut(o[1]) && o[1].cols == 1) || (is_cut(o[0]) && o[0].cols == 1 && is_one(o[1]));

      }
      static long choose(operation& op) {

            if (is_a_matrix_times_a_vector(op.operands)) {
                  op.forward = &rows_of_a_matrix_times_a_vector::forward;
                  op.reverse = &rows_of_a_matrix_times_a_vector::reverse;
                  return op.operands[1].rows;
            }
            return kernel_of_two_operands<values_of_product_of_two>::choose(op);

      }

};

////
//// ---- Closings: a number from the rows of the chunk, its adjoint (the seed) back into the operands --------------
////
//// (cut SZ1: whether a closing's Function makes stock's terms once over all N after the last chunk)
template <typename Function, typename = void>
struct a_closing_makes_its_value_once : std::false_type {};
template <typename Function>
struct a_closing_makes_its_value_once<Function, std::void_t<decltype(&Function::value_made_once)>> : std::true_type {};
//// (cut PL2: whether a closing's Function has stock's plain LOG_ZERO return, decided before its chunks)
template <typename Function, typename = void>
struct a_closing_has_a_whole_call_return : std::false_type {};
template <typename Function>
struct a_closing_has_a_whole_call_return<Function, std::void_t<decltype(&Function::meets_the_whole_call_return)>>
    : std::true_type {};
//// (cut BN2: whether a closing's Function makes a one-number partial from its seed-free sums at the pass end)
template <typename Function, typename = void>
struct a_closing_finishes_its_one_numbers : std::false_type {};
template <typename Function>
struct a_closing_finishes_its_one_numbers<Function, std::void_t<decltype(&Function::finish_of_the_one_numbers)>>
    : std::true_type {};
//// (cut PL2: whether an operand's values are there before the chunks (data, a parameter's own values); a held
////  operation's exist only chunk by chunk. And its element i there, at its stride)
inline bool its_values_are_there_before_the_chunks(const operand& o) {

      return o.kind != held_operation && o.kind != held_clone && o.kind != held_columns;

}
inline double element_before_the_chunks(const operand& o,
                                        const long i) {

      if (is_one(o)) return number_of(o);
      if (o.integers != nullptr) return static_cast<double>(o.integers[i * o.stride]);
      if (o.vars != nullptr) return o.vars[i * o.stride].vi_->val_;
      return o.numbers[i * o.stride];

}
template <typename Function, int count>
struct kernel_of_a_closing {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != count) return false;
            for (int j = 0; j < n; j++) {
                  if (!((is_cut(o[j]) && o[j].cols == 1) || is_one(o[j]))) return false;
            }
            return true;

      }
      static long choose(operation& op) {

            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            //// (cut SZ1: stock's terms made once over all N after the last chunk, when the Function has them)
            if constexpr (a_closing_makes_its_value_once<Function>::value) {
                  op.value_made_once_of_the_closing = &Function::value_made_once;
            }
            //// (cut PL2: stock's plain LOG_ZERO return decided before the chunks, when the Function has it)
            if constexpr (a_closing_has_a_whole_call_return<Function>::value) {
                  op.meets_a_whole_call_return_of_the_closing = &Function::meets_the_whole_call_return;
            }
            //// (cut BN2: a one-number partial made at the pass end from its seed-free sums, when the Function has it)
            if constexpr (a_closing_finishes_its_one_numbers<Function>::value) {
                  op.finish_of_the_one_numbers = &Function::finish_of_the_one_numbers;
            }
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            double value = 0.0;
            with_the_operands<count>(op, b, n, true, [&](const auto&... x) {

                  value = Function::value(op, n, x...);

            });
            return value;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            with_the_operands<count>(op, b, n, false, [&](const auto&... x) {

                  Function::adjoints(op, b, n, seed, x...);

            });

      }

};

//// (g of operand j: the expression times the seed, added into the operand when it has adjoints)
template <typename E>
inline void give(operation& op,
                 const int j,
                 const long b,
                 const long n,
                 const double seed,
                 const E& expression) {

      if (!adjoints_go_to(op, j)) return;
      //// (cut SD1: a one-number operand while its pass waits for the seed: its partials of the chunk summed seed-free,
      ////  in the same eight running sums as add_into_the_operand's one_var case, the seed taken once after the last
      ////  chunk)
      if (op.its_one_numbers_wait_for_the_seed && op.operands[j].kind == one_var
          && op.operands[j].held_in_the_plan == nullptr
          && (j >= operands_in_the_first_lines || op.helds_in_the_plan[j] == nullptr)) {
            give_a_one_number(op, j, seed, sum_in_a_fixed_order(evaluated_once(op, n, expression), n));
            return;
      }
      add_into_the_operand(op, j, b, n, seed * expression);

}
//// (cut MF1 (iv): Stan's own check, run in stock's order inside a closing's value. Its ordinal is its call order
////  there. Stock checks each argument over all its rows before the next, so a failure is kept, not thrown: the failure
////  of the lowest ordinal seen stays, replaced only by a lower one, and the driver throws it after the pass over all
////  the chunks (MF1 (ii)). checks_rows: the check reads the chunk's rows, so its [k] is made the row's own; false for
////  one number, whose text has no index (a scalar check_bounded's '[' is its interval))
template <typename Check>
inline void check_in_stocks_order(const operation& op,
                                  const bool checks_rows,
                                  const Check& check) {

      const int ordinal = op.check_ordinal_of_the_chunk++;
      try {
            check();
      } catch (const std::domain_error& e) {
            //// (cut RG2 b: the copies of the failed check's text and its kept exception, the container rule's gate lets
            ////  them through)
            const a_check_message_is_made the_message_is_kept;
            //// (cut MF1 (iii): a fused loop's rows, stock's per-row calls: the failure's key is (row, ordinal), the row
            ////  the [k] of its text made the loop's own (or the chunk's first row for one number, which fails at every
            ////  row), its text the scalar form without the [k]; it does not end the chunk, so every argument's earliest
            ////  row competes (a closing that guards memory ends it by the_checks_of_this_chunk_are_done))
            if (op.its_checks_are_a_loops_rows) {
                  const std::string text = e.what();
                  const std::size_t open = checks_rows ? text.find('[') : std::string::npos;
                  const std::size_t close = open == std::string::npos ? std::string::npos : text.find(']', open);
                  long row = op.first_row_of_the_chunk;
                  std::string scalar_text = text;
                  if (close != std::string::npos) {
                        row = std::stol(text.substr(open + 1, close - open - 1)) - 1 + op.first_row_of_the_chunk;
                        scalar_text = text.substr(0, open) + text.substr(close + 1);
                  }
                  const bool earlier = op.ordinal_of_the_kept_failure < 0 || row < op.kept_row_of_the_failure
                                       || (row == op.kept_row_of_the_failure && ordinal < op.ordinal_of_the_kept_failure);
                  if (earlier) {
                        op.ordinal_of_the_kept_failure = ordinal;
                        op.kept_row_of_the_failure = row;
                        op.kept_failure_of_a_check = std::make_exception_ptr(std::domain_error(scalar_text));
                  }
                  if (!op.its_driver_catches_a_failed_check) throw_the_kept_failure_of_a_check(op);
                  return;
            }
            const auto keep_it = [&]() {
                  if (op.ordinal_of_the_kept_failure >= 0 && op.ordinal_of_the_kept_failure <= ordinal) return;
                  op.ordinal_of_the_kept_failure = ordinal;
                  //// (one number: stock's scalar text; the first chunk: its own text, its [k] the row's own)
                  if (!checks_rows || op.first_row_of_the_chunk == 0) {
                        op.kept_failure_of_a_check = std::current_exception();
                        return;
                  }
                  //// (cut MF1 (i): stock checks the whole operand, so its message's [k] is the row's own, b + i + 1;
                  ////  the chunk's check gives i + 1, so its own text is kept with k + b, the first [ ] after the name)
                  const std::string text = e.what();
                  const std::size_t open = text.find('[');
                  const std::size_t close = open == std::string::npos ? std::string::npos : text.find(']', open);
                  if (close == std::string::npos) {
                        op.kept_failure_of_a_check = std::current_exception();
                        return;
                  }
                  //// (the first number only, the row; the text after its digits kept, so a matrix's [r, c] keeps ", c")
                  std::size_t digits = 0;
                  const long k = std::stol(text.substr(open + 1, close - open - 1), &digits) + op.first_row_of_the_chunk;
                  const std::string rewritten = text.substr(0, open + 1) + std::to_string(k) + text.substr(open + 1 + digits);
                  op.kept_failure_of_a_check = std::make_exception_ptr(std::domain_error(rewritten));
            };
            keep_it();
            //// (cut MF1 (iv), the skip: a closing run by no catching driver throws the failure kept at once, as before;
            ////  under one of the six drivers its chunk ends here, by the tag only that driver catches)
            if (!op.its_driver_catches_a_failed_check) throw_the_kept_failure_of_a_check(op);
            throw the_chunk_has_a_failed_check{};
      }

}
//// (Stan's own check of operand j: on its number once when it is one number given n times, else on the chunk's rows)
template <typename V, typename Check>
inline void check_once_or_each(const operation& op,
                               const int j,
                               const V& values,
                               const Check& check) {

      if (is_one(op.operands[j])) {
            const auto one = number_of(op.operands[j]);
            check_in_stocks_order(op, false, [&]() { check(one); });
      } else {
            check_in_stocks_order(op, true, [&]() { check(values); });
      }

}
//// (cut MF1 (v) part 2, the checker's (c): a check inside a closing's inner loop (a tile, a sub-step) reads the loop's
////  rows, so its [k] is made the row's own from the closing's first row plus the loop's offset; the closing's own
////  first row given back on every way out, a thrown one too)
struct the_checks_read_the_rows_from {

      operation& op;
      const long first_row_of_the_closings_chunk;
      the_checks_read_the_rows_from(operation& closing,
                                    const long offset)
          : op(closing),
            first_row_of_the_closings_chunk(closing.first_row_of_the_chunk) {

            op.first_row_of_the_chunk = first_row_of_the_closings_chunk + offset;

      }
      ~the_checks_read_the_rows_from() {

            op.first_row_of_the_chunk = first_row_of_the_closings_chunk;

      }

};
//// (one vectorised pass over the values that tells whether Stan's own check could refuse one of them; Stan's
////  check is made only then, so it throws as Stan throws)
template <typename V>
inline bool may_hold_a_nan(const V& v) {

      if constexpr (std::is_arithmetic<std::decay_t<V>>::value) {
            return std::isnan(v);
      } else {
            return v.size() > 0 && std::isnan(v.sum());
      }

}
template <typename V>
inline bool may_hold_a_value_not_finite(const V& v) {

      if constexpr (std::is_arithmetic<std::decay_t<V>>::value) {
            return !std::isfinite(v);
      } else {
            return v.size() > 0 && !((v * 0.0).sum() == 0.0);
      }

}
template <typename V>
inline bool may_hold_a_value_not_positive(const V& v) {

      if constexpr (std::is_arithmetic<std::decay_t<V>>::value) {
            return !(v > 0.0);
      } else {
            return v.size() > 0 && !(v.template minCoeff<Eigen::PropagateNaN>() > 0.0);
      }

}
//// (1 / v: of one number given n times, its one division)
template <typename V>
inline auto inverse_of(const V& v) {

      if constexpr (std::is_same<V, one_t>::value) {
            return Eigen::Array<double, -1, 1>::Constant(v.rows(), 1.0 / v.functor()());
      } else {
            return v.inverse();
      }

}

struct closing_sum {

      template <typename X>
      static double value(operation&,
                          const long,
                          const X& x) {

            return x.sum();

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X&) {

            give(op, 0, b, n, seed, Eigen::Array<double, -1, 1>::Constant(n, 1.0));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_sum> : kernel_of_a_closing<closing_sum, 1> {};

//// (log_sum_exp of one column, a reduction: Stan's own log_sum_exp of the chunk's numbers, its adjoints Stan's own
////  exp(x - value); the chunks are joined by log_sum_exp in the closing, each chunk's seed times exp(its value minus
////  the whole value))
struct closing_log_sum_exp {

      template <typename X>
      static double value(operation&,
                          const long,
                          const X& x) {

            return stan::math::log_sum_exp(x);

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x) {

            //// (cut LE2: stock's rev line, rev/fun/log_sum_exp.hpp :73-76, adj * exp(v - res), res the whole value that
            ////  the two-pass closing sets for one chunk or many; its exp is a scalar std::exp an element, as stock's
            ////  assignment into the adj() view has no packet access)
            const double total = op.whole_value_of_the_closing;
            give(op, 0, b, n, seed, x.unaryExpr([total](const double v) { return std::exp(v - total); }));

      }

};
//// (log_sum_exp of two columns row by row, or of one column, a reduction)
template <>
struct kernel_of<::nico::chunked_var::call::of_log_sum_exp> : kernel_of_log_sum_exp_of_two {

      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (n == 1) {
                  return kernel_of_a_closing<closing_log_sum_exp, 1>::template takes<Plain>(o, n);
            }
            return kernel_of_log_sum_exp_of_two::template takes<Plain>(o, n);

      }
      static long choose(operation& op) {

            if (op.n_operands == 1) {
                  op.multiplies_chunks = true;
                  return kernel_of_a_closing<closing_log_sum_exp, 1>::choose(op);
            }
            return kernel_of_log_sum_exp_of_two::choose(op);

      }

};

struct closing_dot_product {

      template <typename X, typename Z>
      static double value(operation&,
                          const long,
                          const X& x,
                          const Z& z) {

            return (x * z).sum();

      }
      template <typename X, typename Z>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x,
                           const Z& z) {

            give(op, 0, b, n, seed, z);
            give(op, 1, b, n, seed, x);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_dot_product> : kernel_of_a_closing<closing_dot_product, 2> {};

//// (log_mix of two columns, theta and lambda, a reduction (prim/fun/log_mix.hpp 75-109): Stan's own checks of the
////  chunk's numbers, check_bounded(theta, 0, 1) then check_finite(lambda), and Stan's own log_sum_exp(log(theta) +
////  lambda), that column made in the operation's own scratch column (column 3), not in a new vector; its adjoints
////  Stan's own theta_deriv = exp(lambda - the whole value) and theta_deriv times theta; the chunks' values are joined
////  by log_sum_exp in the closing, as log_sum_exp's are, the whole value kept in the operation, and the seed comes to
////  each chunk as it is, so theta's is exp(lambda - the whole value), stock's, a chunk of theta all 0 included)
struct closing_log_mix {

      template <typename X, typename Z>
      static double value(operation& op,
                          const long n,
                          const X& theta,
                          const Z& lambda) {

            static constexpr const char* function = "log_mix";
            //// (cut MF1 (iv): stock's checks in its order, each kept by check_in_stocks_order)
            check_in_stocks_order(op, !is_one(op.operands[0]), [&]() {
                  stan::math::check_bounded(function, "theta", theta.matrix(), 0, 1);
            });
            check_in_stocks_order(op, !is_one(op.operands[1]), [&]() {
                  stan::math::check_finite(function, "lambda", lambda.matrix());
            });
            Eigen::Map<Eigen::Array<double, -1, 1>> log_theta_plus_lambda(op.scratch.col(3).data(), n);
            log_theta_plus_lambda = theta.log() + lambda;
            return stan::math::log_sum_exp(log_theta_plus_lambda.matrix());

      }
      template <typename X, typename Z>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& theta,
                           const Z& lambda) {

            //// (stock's theta_deriv = exp(lambda - logp), logp the whole value of the closing, set by its log_sum_exp
            ////  join of the chunks; the seed comes to each chunk as it is, so a chunk of theta all 0 (its value -Inf)
            ////  still gets stock's finite exp(lambda - logp))
            //// (cut LE2 b: stock evaluates theta_deriv = (lam - logp).exp() into a plain vector, Eigen's packet exp,
            ////  prim/fun/log_mix.hpp :101; here into the scratch's column 2, the chunk's n numbers, then given)
            values_t theta_deriv(op.scratch.col(2).data(), n);
            theta_deriv = (lambda - op.whole_value_of_the_closing).exp();
            give(op, 0, b, n, seed, theta_deriv);
            give(op, 1, b, n, seed, theta_deriv * theta);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_log_mix> : kernel_of_a_closing<closing_log_mix, 2> {

      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return n == 2 && is_cut(o[0]) && o[0].cols == 1 && is_cut(o[1]) && o[1].cols == 1
                   && kernel_of_a_closing<closing_log_mix, 2>::template takes<Plain>(o, n);

      }
      static long choose(operation& op) {

            op.multiplies_chunks = true;
            op.scratch_columns = std::max(op.scratch_columns, 4);
            return kernel_of_a_closing<closing_log_mix, 2>::choose(op);

      }

};

struct closing_dot_self {

      template <typename X>
      static double value(operation&,
                          const long,
                          const X& x) {

            return x.square().sum();

      }
      template <typename X>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const X& x) {

            give(op, 0, b, n, seed, 2.0 * x);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_dot_self> : kernel_of_a_closing<closing_dot_self, 1> {};

////
//// ---- Folded closings: one number folded over the chunks, global = fold(global, the chunk's) ----------------------
////
//// (Stan's max / min of a column: the first row of the largest / smallest value, as Eigen's maxCoeff / minCoeff keep
//// it, NaN where Eigen keeps it, chosen while count is 0; then, or for v[i], the value of the chosen row; its adjoint
//// goes to that row only, its one row run again by node_of_one_row)
template <bool larger>
struct kernel_of_a_selection {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return std::is_same<Plain, stan::math::var>::value && n == 1 && is_cut(o[0]) && o[0].cols == 1;

      }
      static long choose(operation& op) {

            op.folds = true;
            op.selects_one_row = true;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const column_t x(column_of(op, 0, b, n, true), n);
            if (op.count != 0) {
                  if (op.winning_row >= b && op.winning_row < b + n) op.running = x.coeff(op.winning_row - b);
                  return 0.0;
            }
            for (long i = 0; i < n; i++) {
                  const double v = x.coeff(i);
                  if (op.winning_row < 0 || (larger ? op.running < v : v < op.running)) {
                        op.running = v;
                        op.winning_row = b + i;
                  }
            }
            return 0.0;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            if (seed == 0.0 || op.winning_row < b || op.winning_row >= b + n) return;
            Eigen::Map<Eigen::Array<double, -1, 1>> g(op.scratch.col(0).data(), n);
            g.setZero();
            g.coeffRef(op.winning_row - b) = seed;
            give(op, 0, b, n, 1.0, g);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_max> : kernel_of_a_selection<true> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_min> : kernel_of_a_selection<false> {};

//// (ordered prefixes carried between chunks; reverse replay restores the saved forward prefix)
struct kernel_of_a_cumulative_sum {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return (is_a_column_of_var<Plain>::value
                    || std::is_same<Plain, Eigen::Matrix<stan::math::var, 1, -1>>::value
                    || std::is_same<Plain, std::vector<stan::math::var>>::value)
                   && n == 1 && is_cut(o[0]) && o[0].cols == 1;

      }
      static long choose(operation& op) {

            op.scans = true;
            op.forward = &forward;
            op.reverse = &reverse;
            return 2;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const double* x = column_of(op, 0, b, n, true);
            double s = op.running;
            //// (the first pass of a closing with a scan, which needs only the carry of each chunk and whose values
            ////  no operation run in that pass reads: the same sums, in the same order, none written)
            if (op.carry_only_in_scan_pass && state_of_this_thread().in_scan_checkpoint_prepass) {
                  long i = 0;
                  if (b == 0 && n > 0) {
                        s = x[0];
                        i = 1;
                  }
                  for (; i < n; i++) s = x[i] + s;
                  op.running = s;
                  return;
            }
            double* y = op.values.data();
            for (long i = 0; i < n; i++) {
                  s = b == 0 && i == 0 ? x[i] : x[i] + s;
                  y[i] = s;
            }
            op.running = s;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const column_t a(op.adjoints.data(), n);
            Eigen::Map<Eigen::Array<double, -1, 1>> g(op.scratch.col(0).data(), n);
            double r = op.running;
            for (long i = n - 1; i >= 0; i--) {
                  if (op.written) r += a.coeff(i);
                  g.coeffRef(i) = r;
            }
            op.running = r;
            if (adjoints_go_to(op, 0)) add_into_the_operand(op, 0, b, n, g);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_cumulative_sum> : kernel_of_a_cumulative_sum {};

struct kernel_of_a_nico_cumulative_sum : kernel_of_a_cumulative_sum {

      using numeric = ::nico::chunked_var::kernel_nico_cumulative_sum;
      static long choose(operation& op) {

            const long small_rows = kernel_of_a_cumulative_sum::choose(op);
            op.forward = &forward;
            op.reverse = &reverse;
            return small_rows;

      }
      static void forward(operation& op,
                          const long b,
                          const long count) {

            const double* input = column_of(op, 0, b, count, true);
            numeric::forward(input, count, op.running, op.values.data());
            op.running = op.values.coeff(count - 1);

      }
      static void reverse(operation& op,
                          const long b,
                          const long count) {

            op.running = numeric::reverse(op.written ? op.adjoints.data() : nullptr, count, op.running,
                                           op.scratch.col(1).data(), op.scratch.col(0).data());
            if (adjoints_go_to(op, 0)) {
                  const column_t derivative(op.scratch.col(0).data(), count);
                  add_into_the_operand(op, 0, b, count, derivative);
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_cumulative_sum> : kernel_of_a_nico_cumulative_sum {};

#ifdef NICOSTAN_A4_FUSED
//// (nico_AR1_recursion(shocks, carry, a): d_i = a d_(i-1) + shocks_i from d_(-1) = carry, carried between
////  chunks as a scan; the reverse r_i = adjoint_i + a r_(i+1) from the last chunk, the partial of a the sum of
////  d_(i-1) r_i, the carry's a r_0)
struct kernel_of_a_nico_AR1_recursion {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return is_a_column_of_var<Plain>::value && n == 3 && is_cut(o[0]) && o[0].cols == 1
                   && is_one(o[1]) && is_one(o[2]);

      }
      static long choose(operation& op) {

            op.scans = true;
            op.forward = &forward;
            op.reverse = &reverse;
            return 2;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const double* const x = column_of(op, 0, b, n, true);
            const double a = number_of(op.operands[2]);
            double d = b == 0 ? number_of(op.operands[1]) : op.running;
            op.small_values.coeffRef(0) = d;
            double* const y = op.values.data();
            for (long i = 0; i < n; i++) {
                  d = a * d + x[i];
                  y[i] = d;
            }
            op.running = d;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const double a = number_of(op.operands[2]);
            const double* const adjoint = op.written ? op.adjoints.data() : nullptr;
            const double* const y = op.values.data();
            double* const g = op.scratch.col(0).data();
            double r = op.running;
            double partial = 0.0;
            for (long i = n - 1; i >= 0; i--) {
                  r = (adjoint != nullptr ? adjoint[i] : 0.0) + a * r;
                  g[i] = r;
                  partial += (i == 0 ? op.small_values.coeff(0) : y[i - 1]) * r;
            }
            op.running = r;
            if (adjoints_go_to(op, 0)) add_into_the_operand(op, 0, b, n, column_t(g, n));
            if (b == 0 && adjoints_go_to(op, 1)) {
                  const double of_the_carry = a * r;
                  add_into_the_operand(op, 1, b, 1, column_t(&of_the_carry, 1));
            }
            if (adjoints_go_to(op, 2)) add_into_the_operand(op, 2, b, 1, column_t(&partial, 1));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_AR1_recursion> : kernel_of_a_nico_AR1_recursion {};
#endif

//// (a scan's carry and small values in one column of its checkpoints: one per partition depth, or one per chunk)
inline void save_the_scan_state(operation& op,
                                const int depth) {

      op.scan_checkpoints.coeffRef(0, depth) = op.running;
      for (long i = 0; i < op.small_values.rows(); i++) {
            op.scan_checkpoints.coeffRef(i + 1, depth) = op.small_values.coeff(i);
      }

}
inline void restore_the_scan_state(operation& op,
                                   const int depth) {

      op.running = op.scan_checkpoints.coeff(0, depth);
      for (long i = 0; i < op.small_values.rows(); i++) {
            op.small_values.coeffRef(i) = op.scan_checkpoints.coeff(i + 1, depth);
      }

}

struct kernel_of_a_log_prefix_dot_product {

      using numeric = ::nico::chunked_var::kernel_nico_dot_product_log_cumulative_sum_exp;
      static constexpr bool exists = true;
      static constexpr int offset = 2;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int N) {

            return std::is_same<Plain, stan::math::var>::value && N == 3 && is_cut(o[0]) && is_cut(o[1])
                   && o[0].cols == 1 && o[1].cols == 1 && o[0].rows == o[1].rows && is_one(o[2]);

      }
      static long choose(operation& op) {

            op.connected_closing = &execute<kernel_of_a_log_prefix_dot_product>;
            op.scratch_columns = 5;
            return 3;

      }
      static double forward(operation& op,
                            const long b,
                            const long N) {

            const double* w = column_of(op, 0, b, N, true);
            const double* x = column_of(op, 1, b, N, true);
            return numeric::forward(x, w, static_cast<int>(N), op.small_values.coeffRef(0),
                                    op.small_values.coeffRef(1), op.values.data(), op.scratch.col(0).data(),
                                    op.scratch.col(1).data(), op.scratch.col(2).data(),
                                    op.small_values.coeffRef(2));

      }
      //// (the prefix carried past the chunk only, for a pass whose values are not used)
      static void carry(operation& op,
                        const long b,
                        const long N) {

            const double* x = column_of(op, 1, b, N, true);
            numeric::carry(x, static_cast<int>(N), op.small_values.coeffRef(0), op.small_values.coeffRef(1));

      }
      static void reverse(operation& op,
                          const long b,
                          const long N,
                          const double seed) {

            const double* w = column_of(op, 0, b, N, false);
            op.scan_adjoint = numeric::reverse(w, op.scratch.col(0).data(), op.scratch.col(1).data(),
                                               static_cast<int>(N), op.scan_adjoint,
                                               op.small_values.coeff(2), op.scratch.col(3).data(),
                                               op.scratch.col(4).data());
            if (adjoints_go_to(op, 0)) {
                  add_into_the_operand(op, 0, b, N, seed * column_t(op.values.data(), N));
            }
            if (adjoints_go_to(op, 1)) {
                  add_into_the_operand(op, 1, b, N, seed * column_t(op.scratch.col(4).data(), N));
            }

      }
      //// (K's forward and reverse of a chunk, its log offset operand K::offset; the prefix carried between
      //// chunks)
      template <typename K>
      static double execute(operation& c,
                            const double seed) {

            std::vector<operation*>& order = state_of_this_thread().order;
            const int previous_pass = state_of_this_thread().pass_of_the_scans;
            struct restore_pass {

                  int value;
                  ~restore_pass() {

                        state_of_this_thread().pass_of_the_scans = value;

                  }

            } restore{previous_pass};
            state_of_this_thread().pass_of_the_scans = 1;
            const auto reset = [&]() {

                  c.running = 0.0;
                  c.small_values.coeffRef(0) = number_of(c.operands[K::offset]);
                  c.small_values.coeffRef(1) =
                      c.small_values.coeff(0) == -std::numeric_limits<double>::infinity() ? 0.0 : 1.0;
                  c.small_values.coeffRef(2) = 0.0;
                  for (operation* x : order) {
                        if (!x->scans) continue;
                        x->running = 0.0;
                        x->small_values.setZero();
                        x->read_in_the_first_pass = true;
                  }

            };
            const auto save = [&](const int depth) {

                  save_the_scan_state(c, depth);
                  for (operation* x : order) {
                        if (x->scans) save_the_scan_state(*x, depth);
                  }

            };
            const auto load = [&](const int depth) {

                  restore_the_scan_state(c, depth);
                  for (operation* x : order) {
                        if (x->scans) restore_the_scan_state(*x, depth);
                  }

            };
            //// (a pass whose values are not used carries the prefix only)
            const auto chunk = [&](const long b, const long N, const bool values) {

                  prepare_the_connected_rows(c, b, N, false);
                  forward_of_the_connected_chunk(b, N, false);
                  if (!values) {
                        K::carry(c, b, N);
                        return 0.0;
                  }
                  return K::forward(c, b, N);

            };
            reset();
            double total = 0.0;
            const long limit = c.one_piece ? c.R : chunk_size_of(c.R);
            const auto advance = [&](const auto& self, const long b, const long e, const bool values) -> void {

                  if (e - b <= limit) {
                        const double value = chunk(b, e - b, values);
                        if (values) total += value;
                        return;
                  }
                  //// (the split of leaf_of_the_halving: the half taken down to a multiple of 4 when it is 4 or
                  ////  more, so every chunk but the last holds a multiple of 4 rows, for SIMD)
                  const long half = (e - b) / 2;
                  const long middle = b + (half >= 4 ? half - half % 4 : half);
                  self(self, b, middle, values);
                  self(self, middle, e, values);

            };
            if (seed == 0.0) {
                  if (c.one_piece) {
                        advance(advance, 0, c.R, true);
                  } else {
                        for_each_chunk_of(c.R, limit, [&](const long b, const long n) {

                              total += chunk(b, n, true);

                        });
                  }
                  return total;
            }
            c.scan_adjoint = 0.0;
            for (operation* x : order) {
                  if (x->scans) x->scan_adjoint = 0.0;
            }
            const auto reverse_chunk = [&](const long b, const long N) {

                  total += chunk(b, N, true);
                  K::reverse(c, b, N, seed);
                  for (std::size_t p = order.size(); p-- > 0;) {
                        operation& x = *order[p];
                        const long count = rows_in_the_chunk(x, N);
                        if (count == 0) continue;
                        if (x.scans) {
                              const double prefix = x.running;
                              x.running = x.scan_adjoint;
                              if (x.written || x.running != 0.0) x.reverse(x, b, count);
                              x.scan_adjoint = x.running;
                              x.running = prefix;
                        } else if (x.written) {
                              x.reverse(x, b, count);
                        }
                  }

            };
            const long pieces = c.one_piece ? 1 : count_of_the_chunks(c.R);
            bool one_column_per_chunk = !c.one_piece && c.scan_checkpoints.cols() >= pieces;
            for (const operation* x : order) {
                  if (x->scans && x->scan_checkpoints.cols() < pieces) one_column_per_chunk = false;
            }
            if (one_column_per_chunk) {
                  long p = 0;
                  for_each_chunk(c.R, [&](const long b, const long N) {

                        save(static_cast<int>(p++));
                        if (p < pieces) (void)chunk(b, N, false);

                  });
                  for_each_chunk_from_the_last(c.R, [&](const long b, const long N) {

                        load(static_cast<int>(--p));
                        reverse_chunk(b, N);

                  });
                  if (has_adjoints(c.operands[K::offset])) {
                        c.operands[K::offset].node->adj_ += seed * c.scan_adjoint;
                  }
                  return total;
            }
            save(0);
            const auto replay = [&](const auto& self, const long b, const long e, const int depth) -> void {

                  load(depth);
                  if (e - b <= limit) {
                        reverse_chunk(b, e - b);
                        return;
                  }
                  //// (the same split as advance above and leaf_of_the_halving)
                  const long half = (e - b) / 2;
                  const long middle = b + (half >= 4 ? half - half % 4 : half);
                  advance(advance, b, middle, false);
                  save(depth + 1);
                  self(self, middle, e, depth + 1);
                  load(depth);
                  save(depth + 1);
                  self(self, b, middle, depth + 1);

            };
            replay(replay, 0, c.R, 0);
            if (has_adjoints(c.operands[K::offset])) c.operands[K::offset].node->adj_ += seed * c.scan_adjoint;
            return total;

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_dot_product_log_cumulative_sum_exp> : kernel_of_a_log_prefix_dot_product {};

//// (the dot products of an affine predictor with indexed effects and its log cumulative sum of exponentials:
//// on the chunk's rows, eta = X beta + scale z[index] in the scratch, its dot product with the linear weights
//// and the log prefix dot product of the prefix weights, the prefix carried between chunks; z read and given
//// its adjoints at the index, one row at a time)
struct kernel_of_affine_predictor_with_indexed_effects_and_log_prefix {

      using numeric = ::nico::chunked_var::kernel_nico_dot_product_log_cumulative_sum_exp;
      using numbers_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      static constexpr bool exists = true;
      static constexpr int offset = 9;
      static constexpr const char* function =
          "nico_dot_prod_log_cumul_sum_exp";
      static double at(const operand& o,
                       const long index) {

            if (is_one(o)) return number_of(o);
            return o.vars != nullptr ? o.vars[index * o.stride].vi_->val_ : o.numbers[index * o.stride];

      }
      template <typename Plain>
      static bool takes(const operand* o,
                        const int N) {

            if (!std::is_same<Plain, stan::math::var>::value || N != 10) return false;
            const long R = o[2].rows;
            for (const int j : {0, 1}) {
                  if (o[j].kind != cut_numbers || o[j].cols != 1 || o[j].rows != R || o[j].stride != 1) {
                        return false;
                  }
            }
            if (o[2].kind != cut_numbers || o[2].cols != o[3].rows || o[2].stride != 1) return false;
            if ((o[3].kind != small_vars && o[3].kind != small_numbers) || o[3].cols != 1) return false;
            for (const int j : {4, 9}) {
                  if (o[j].kind != one_var && o[j].kind != one_number) return false;
            }
            if (!(o[5].kind == cut_vars || o[5].kind == small_vars || o[5].kind == cut_numbers
                  || o[5].kind == small_numbers || o[5].kind == cut_numbers_with_adjoints) || o[5].cols != 1) {
                  return false;
            }
            for (const int j : {6, 7}) {
                  if (o[j].kind != cut_integers || o[j].rows != R) return false;
            }
            return (o[8].kind == cut_integers || o[8].kind == small_integers) && o[8].rows == o[5].rows
                   && o[5].rows > 0;

      }
      static long choose(operation& op) {

            op.connected_closing = &kernel_of_a_log_prefix_dot_product::execute<
                kernel_of_affine_predictor_with_indexed_effects_and_log_prefix>;
            op.scratch_columns = 6;
            return 3;

      }
      //// (the indices of the chunk's rows, and the chunk's share of the last positions, in their ranges)
      static void check_the_indices(const operation& op,
                                    const long b,
                                    const long N) {

            const long R = op.R;
            const long J = op.operands[5].rows;
            const int* last_position = op.operands[8].integers;
            //// (each index's least and largest over the chunk, one pass each)
            using integers_t = Eigen::Map<const Eigen::Matrix<int, -1, 1>>;
            const integers_t index(op.operands[6].integers + b, N);
            const integers_t rows_in_order(op.operands[7].integers + b, N);
            bool inside = N == 0 || (index.minCoeff() >= 1 && index.maxCoeff() <= J
                                     && rows_in_order.minCoeff() >= 1 && rows_in_order.maxCoeff() <= R);
            for (long g = b * J / R; g < (b + N) * J / R; g++) inside = inside && last_position[g] >= 0;
            if (b + N == R) inside = inside && last_position[J - 1] == R;
            if (!inside) {
                  throw std::domain_error(std::string(function) + ": an index, a row in order of index or a last "
                                          "position is outside its range");
            }

      }
      //// (eta = X beta + scale z[index] on the chunk's rows, in the scratch's column 5)
      static const double* predictor(operation& op,
                                     const long b,
                                     const long N) {

            const operand& x = op.operands[2];
            const operand& beta = op.operands[3];
            const operand& z = op.operands[5];
            const int* index = op.operands[6].integers + b;
            check_the_indices(op, b, N);
            const double scale = at(op.operands[4], 0);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> eta(op.scratch.col(5).data(), N);
            //// (z at the index: its kind chosen once for the chunk, not at every row)
            if (is_one(z)) {
                  eta.setConstant(scale * number_of(z));
            } else if (z.vars != nullptr) {
                  const stan::math::var* vars = z.vars;
                  for (long i = 0; i < N; i++) {
                        eta.coeffRef(i) = scale * vars[(index[i] - 1) * z.stride].vi_->val_;
                  }
            } else {
                  const double* numbers = z.numbers;
                  for (long i = 0; i < N; i++) eta.coeffRef(i) = scale * numbers[(index[i] - 1) * z.stride];
            }
            for (long k = 0; k < beta.rows; k++) {
                  eta += at(beta, k) * numbers_t(x.numbers + b + k * x.leading, N);
            }
            if (!eta.allFinite()) stan::math::check_finite(function, "affine predictor", eta);
            return eta.data();

      }
      static double forward(operation& op,
                            const long b,
                            const long N) {

            const numbers_t eta(predictor(op, b, N), N);
            const numbers_t linear(column_of(op, 0, b, N, true), N);
            const double* prefix = column_of(op, 1, b, N, true);
            return linear.dot(eta) + numeric::forward(eta.data(), prefix, static_cast<int>(N),
                                                      op.small_values.coeffRef(0), op.small_values.coeffRef(1),
                                                      op.values.data(), op.scratch.col(0).data(),
                                                      op.scratch.col(1).data(), op.scratch.col(2).data(),
                                                      op.small_values.coeffRef(2));

      }
      //// (the prefix carried past the chunk only, for a pass whose values are not used)
      static void carry(operation& op,
                        const long b,
                        const long N) {

            numeric::carry(predictor(op, b, N), static_cast<int>(N), op.small_values.coeffRef(0),
                           op.small_values.coeffRef(1));

      }
      //// (d eta = seed (linear weights + the prefix part's derivative); beta's from the rows of X, scale's from
      //// z[index], z's at the index)
      static void reverse(operation& op,
                          const long b,
                          const long N,
                          const double seed) {

            const operand& x = op.operands[2];
            const operand& beta = op.operands[3];
            const operand& scale = op.operands[4];
            const operand& z = op.operands[5];
            const int* index = op.operands[6].integers + b;
            const double* prefix = column_of(op, 1, b, N, false);
            op.scan_adjoint = numeric::reverse(prefix, op.scratch.col(0).data(), op.scratch.col(1).data(),
                                               static_cast<int>(N), op.scan_adjoint, op.small_values.coeff(2),
                                               op.scratch.col(3).data(), op.scratch.col(4).data());
            Eigen::Map<Eigen::Matrix<double, -1, 1>> d_eta(op.scratch.col(4).data(), N);
            d_eta = seed * (d_eta + numbers_t(column_of(op, 0, b, N, false), N));
            if (beta.kind == small_vars) {
                  for (long k = 0; k < beta.rows; k++) {
                        beta.vars[k].vi_->adj_ += d_eta.dot(numbers_t(x.numbers + b + k * x.leading, N));
                  }
            }
            const double scale_value = at(scale, 0);
            //// (z's kind chosen once for the chunk; z's adjoints in the rows' order, d_scale in four running
            //// sums so that the rows do not wait on one add)
            double d_scale_of_lane[4] = {0.0, 0.0, 0.0, 0.0};
            const long whole = (N / 4) * 4;
            if (is_one(z)) {
                  d_scale_of_lane[0] = d_eta.sum() * number_of(z);
            } else if (z.vars != nullptr) {
                  const stan::math::var* vars = z.vars;
                  const auto row = [&](const long i, double& d_scale) {

                        stan::math::vari* node = vars[(index[i] - 1) * z.stride].vi_;
                        d_scale += d_eta.coeff(i) * node->val_;
                        node->adj_ += scale_value * d_eta.coeff(i);

                  };
                  for (long i = 0; i < whole; i += 4) {
                        for (int lane = 0; lane < 4; lane++) row(i + lane, d_scale_of_lane[lane]);
                  }
                  for (long i = whole; i < N; i++) row(i, d_scale_of_lane[0]);
            } else {
                  const double* numbers = z.numbers;
                  double* adjoints = z.kind == cut_numbers_with_adjoints ? z.adjoints : nullptr;
                  const auto row = [&](const long i, double& d_scale) {

                        const long g = (index[i] - 1) * z.stride;
                        d_scale += d_eta.coeff(i) * numbers[g];
                        if (adjoints != nullptr) adjoints[g] += scale_value * d_eta.coeff(i);

                  };
                  for (long i = 0; i < whole; i += 4) {
                        for (int lane = 0; lane < 4; lane++) row(i + lane, d_scale_of_lane[lane]);
                  }
                  for (long i = whole; i < N; i++) row(i, d_scale_of_lane[0]);
            }
            const double d_scale = (d_scale_of_lane[0] + d_scale_of_lane[1])
                                   + (d_scale_of_lane[2] + d_scale_of_lane[3]);
            if (scale.kind == one_var) scale.node->adj_ += d_scale;

      }

};
template <>
struct kernel_of<::nico::chunked_var::of_affine_predictor_with_indexed_effects_and_log_prefix>
    : kernel_of_affine_predictor_with_indexed_effects_and_log_prefix {};

//// (Stan's rank(v, s): the rows of v below v[s]; v[s] from a pass of its one row (count -1, winning_row s - 1), then
//// the count over the chunks, row s itself never counted; no adjoints)
struct kernel_of_rank {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return std::is_same<Plain, int>::value && n == 2 && is_cut(o[0]) && o[0].cols == 1 && is_one(o[1]);

      }
      static long choose(operation& op) {

            op.folds = true;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const double* raw = column_of(op, 0, b, n, true);
            if (op.values_of_every_row != nullptr) {
                  std::copy(raw, raw + n, op.values_of_every_row + b);
                  return 0.0;
            }
            const column_t x(raw, n);
            const long s = op.winning_row;
            if (op.count < 0) {
                  if (s >= b && s < b + n) op.running = x.coeff(s - b);
                  return 0.0;
            }
            op.count += (x < op.running).count();
            if (s >= b && s < b + n && x.coeff(s - b) < op.running) --op.count;
            return 0.0;

      }
      static void reverse(operation&,
                          const long,
                          const long,
                          const double) {}

};
template <>
struct kernel_of<::nico::chunked_var::call::of_rank> : kernel_of_rank {};

//// (Stan's sort_indices_asc(v) / sort_indices_desc(v): the value of every row of v, chunk by chunk, into the numbers
//// on the arena; Stan's own sort of the indices then runs on those numbers; no adjoints)
template <bool ascending>
struct kernel_of_sort_indices {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            return std::is_same<Plain, std::vector<int>>::value && n == 1 && is_cut(o[0]) && o[0].cols == 1;

      }
      static long choose(operation& op) {

            op.folds = true;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const double* x = column_of(op, 0, b, n, true);
            std::copy(x, x + n, op.values_of_every_row + b);
            return 0.0;

      }
      static void reverse(operation&,
                          const long,
                          const long,
                          const double) {}

};
template <>
struct kernel_of<::nico::chunked_var::call::of_sort_indices_asc> : kernel_of_sort_indices<true> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_sort_indices_desc> : kernel_of_sort_indices<false> {};

//// (Stan's normal_lpdf: y_scaled = (y - mu) * inv(sigma); logp = -0.5 sum(y_scaled^2), + NEG_LOG_SQRT_TWO_PI N,
//// - sum(log(sigma)); partials -inv_sigma y_scaled, inv_sigma y_scaled, inv_sigma y_scaled^2 - inv_sigma)
struct closing_normal_lpdf {

      template <typename Y, typename M, typename S>
      static double value(operation& op,
                          const long n,
                          const Y& y,
                          const M& mu,
                          const S& sigma) {

            static constexpr const char* function = "normal_lpdf";
            values_t z(op.scratch.col(0).data(), n);
            double sum_z2 = 0.0;
            const bool need_log_sigma_vec = (op.propto == false || adjoints_go_to(op, 2))
                                            && is_one(op.operands[2]) == false;
            double sum_of_the_logs_of_sigma = 0.0;
            if constexpr (true) {
                  if constexpr (std::is_same<S, column_t>::value) {
                        if (op.scratch.cols() >= 2) {
                              double* __restrict__ zp = op.scratch.col(0).data();
                              double* __restrict__ invp = op.scratch.col(1).data();
                              const double* __restrict__ sp = sigma.data();
                              double s0 = 0.0;
                              double s1 = 0.0;
                              double s2 = 0.0;
                              double s3 = 0.0;
                              if constexpr (std::is_same<Y, column_t>::value && std::is_same<M, column_t>::value) {
                                    const double* __restrict__ yp = y.data();
                                    const double* __restrict__ mp = mu.data();
                                    long i = 0;
                                    for (; i + 3 < n; i += 4) {
                                          const double iv0 = 1.0 / sp[i];
                                          const double iv1 = 1.0 / sp[i + 1];
                                          const double iv2 = 1.0 / sp[i + 2];
                                          const double iv3 = 1.0 / sp[i + 3];
                                          invp[i] = iv0;
                                          invp[i + 1] = iv1;
                                          invp[i + 2] = iv2;
                                          invp[i + 3] = iv3;
                                          const double z0 = (yp[i] - mp[i]) * iv0;
                                          const double z1 = (yp[i + 1] - mp[i + 1]) * iv1;
                                          const double z2 = (yp[i + 2] - mp[i + 2]) * iv2;
                                          const double z3 = (yp[i + 3] - mp[i + 3]) * iv3;
                                          zp[i] = z0;
                                          zp[i + 1] = z1;
                                          zp[i + 2] = z2;
                                          zp[i + 3] = z3;
                                          s0 += z0 * z0;
                                          s1 += z1 * z1;
                                          s2 += z2 * z2;
                                          s3 += z3 * z3;
                                    }
                                    for (; i < n; i++) {
                                          const double iv = 1.0 / sp[i];
                                          invp[i] = iv;
                                          const double zi = (yp[i] - mp[i]) * iv;
                                          zp[i] = zi;
                                          s0 += zi * zi;
                                    }
                              } else if constexpr (std::is_same<Y, column_t>::value) {
                                    const double* __restrict__ yp = y.data();
                                    const double mv = number_of(op.operands[1]);
                                    long i = 0;
                                    for (; i + 3 < n; i += 4) {
                                          const double iv0 = 1.0 / sp[i];
                                          const double iv1 = 1.0 / sp[i + 1];
                                          const double iv2 = 1.0 / sp[i + 2];
                                          const double iv3 = 1.0 / sp[i + 3];
                                          invp[i] = iv0;
                                          invp[i + 1] = iv1;
                                          invp[i + 2] = iv2;
                                          invp[i + 3] = iv3;
                                          const double z0 = (yp[i] - mv) * iv0;
                                          const double z1 = (yp[i + 1] - mv) * iv1;
                                          const double z2 = (yp[i + 2] - mv) * iv2;
                                          const double z3 = (yp[i + 3] - mv) * iv3;
                                          zp[i] = z0;
                                          zp[i + 1] = z1;
                                          zp[i + 2] = z2;
                                          zp[i + 3] = z3;
                                          s0 += z0 * z0;
                                          s1 += z1 * z1;
                                          s2 += z2 * z2;
                                          s3 += z3 * z3;
                                    }
                                    for (; i < n; i++) {
                                          const double iv = 1.0 / sp[i];
                                          invp[i] = iv;
                                          const double zi = (yp[i] - mv) * iv;
                                          zp[i] = zi;
                                          s0 += zi * zi;
                                    }
                              } else if constexpr (std::is_same<M, column_t>::value) {
                                    const double yv = number_of(op.operands[0]);
                                    const double* __restrict__ mp = mu.data();
                                    for (long i = 0; i < n; i++) {
                                          const double iv = 1.0 / sp[i];
                                          invp[i] = iv;
                                          const double zi = (yv - mp[i]) * iv;
                                          zp[i] = zi;
                                          s0 += zi * zi;
                                    }
                              } else {
                                    const double diff = number_of(op.operands[0]) - number_of(op.operands[1]);
                                    for (long i = 0; i < n; i++) {
                                          const double iv = 1.0 / sp[i];
                                          invp[i] = iv;
                                          const double zi = diff * iv;
                                          zp[i] = zi;
                                          s0 += zi * zi;
                                    }
                              }
                              sum_z2 = (s0 + s1) + (s2 + s3);
                        } else {
                              z = (y - mu) * inverse_of(sigma);
                              sum_z2 = z.square().sum();
                        }
                  } else {
                        z = (y - mu) * inverse_of(sigma);
                        sum_z2 = z.square().sum();
                  }
                  if (need_log_sigma_vec) {
                        sum_of_the_logs_of_sigma = sigma.log().sum();
                  }
                  check_once_or_each(op, 0, y, [&](const auto& v) {
                        if (__builtin_expect(std::isnan(sum_z2) || n == 0, 0)) {
                              if (may_hold_a_nan(v)) stan::math::check_not_nan(function, "Random variable", v);
                        }
                  });
                  check_once_or_each(op, 1, mu, [&](const auto& v) {
                        if (may_hold_a_value_not_finite(v)) stan::math::check_finite(function, "Location parameter", v);
                  });
                  check_once_or_each(op, 2, sigma, [&](const auto& v) {
                        if (__builtin_expect(need_log_sigma_vec == false
                                             || std::isfinite(sum_of_the_logs_of_sigma) == false || n == 0,
                                             0)) {
                              if (may_hold_a_value_not_positive(v)) {
                                    stan::math::check_positive(function, "Scale parameter", v);
                              }
                        }
                  });
            } else {
            check_once_or_each(op, 0, y, [&](const auto& v) {
                  if (may_hold_a_nan(v)) stan::math::check_not_nan(function, "Random variable", v);
            });
            check_once_or_each(op, 1, mu, [&](const auto& v) {
                  if (may_hold_a_value_not_finite(v)) stan::math::check_finite(function, "Location parameter", v);
            });
            check_once_or_each(op, 2, sigma, [&](const auto& v) {
                  if (may_hold_a_value_not_positive(v)) {
                        stan::math::check_positive(function, "Scale parameter", v);
                  }
            });
            z = (y - mu) * sigma.inverse();
            sum_z2 = z.square().sum();
            if (need_log_sigma_vec) {
                  sum_of_the_logs_of_sigma = sigma.log().sum();
            }
            }
            double logp = -0.5 * sum_z2;
            //// (cut SZ1: under the flag, stock's size terms are made once by value_made_once; a vector sigma's sum of
            ////  log(sigma) over all N is carried chunk by chunk for it. Else, a loop's consumer, the chunk's own terms)
            if (op.its_value_is_made_once) {
                  if (need_log_sigma_vec) {
                        carry_the_sums_of_the_closing(op, sum_of_the_logs_of_sigma);
                  }
            } else {
                  if (op.propto == false) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
                  if (op.propto == false || adjoints_go_to(op, 2)) {
                        logp -= is_one(op.operands[2]) ? n * std::log(number_of(op.operands[2])) : sum_of_the_logs_of_sigma;
                  }
            }
            return logp;

      }
      //// (cut SZ1: stock normal_lpdf :81-87 after the chunks' -0.5 sum(y_scaled_sq): + NEG_LOG_SQRT_TWO_PI N, then
      ////  - (sum(log(sigma)) N) / size(sigma), the sum over all N carried, or log(sigma) of one number)
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            const double N = static_cast<double>(op.R);
            double logp = sum_of_the_chunks;
            if (op.propto == false) logp += stan::math::NEG_LOG_SQRT_TWO_PI * N;
            if (op.propto == false || adjoints_go_to(op, 2)) {
                  if (is_one(op.operands[2])) {
                        logp -= (std::log(number_of(op.operands[2])) * N) / 1.0;
                  } else {
                        const double* const carried = carried_sums_of_the_closing(op);
                        if (carried != nullptr) logp -= (carried[0] * N) / N;
                  }
            }
            return logp;

      }
      template <typename Y, typename M, typename S>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const Y&,
                           const M&,
                           const S& sigma) {

            const column_t z(op.scratch.col(0).data(), n);
            if constexpr (true) {
                  if (is_one(op.operands[2]) == false && op.scratch.cols() >= 2) {
                        const column_t inv_s(op.scratch.col(1).data(), n);
                        give(op, 0, b, n, seed, -(inv_s * z));
                        give(op, 1, b, n, seed, inv_s * z);
                        give(op, 2, b, n, seed, inv_s * (z.square() - 1.0));
                  } else {
                        const auto inv_s = inverse_of(sigma);
                        give(op, 0, b, n, seed, -(inv_s * z));
                        give(op, 1, b, n, seed, inv_s * z);
                        give(op, 2, b, n, seed, inv_s * (z.square() - 1.0));
                  }
            } else {
            give(op, 0, b, n, seed, -(sigma.inverse() * z));
            give(op, 1, b, n, seed, sigma.inverse() * z);
            give(op, 2, b, n, seed, sigma.inverse() * z.square() - sigma.inverse());
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_normal_lpdf> : kernel_of_a_closing<closing_normal_lpdf, 3> {};

struct closing_std_normal_lpdf {

      template <typename Y>
      static double value(operation& op,
                          const long n,
                          const Y& y) {

            //// (cut MF1 (iv): stock's check, kept by check_in_stocks_order)
            double logp = 0.0;
            if constexpr (true) {
                  const double sum_sq = y.square().sum();
                  check_in_stocks_order(op, is_one(op.operands[0]) == false, [&]() {
                        if (__builtin_expect(std::isnan(sum_sq) || n == 0, 0)) {
                              if (may_hold_a_nan(y)) stan::math::check_not_nan("std_normal_lpdf", "Random variable", y);
                        }
                  });
                  logp = -0.5 * sum_sq;
            } else {
            check_in_stocks_order(op, is_one(op.operands[0]) == false, [&]() {
                  if (may_hold_a_nan(y)) stan::math::check_not_nan("std_normal_lpdf", "Random variable", y);
            });
            logp = -0.5 * y.square().sum();
            }
            //// (cut SZ1: stock's NEG_LOG_SQRT_TWO_PI N once after the last chunk, value_made_once; here only where the
            ////  value is not made once, a loop's consumer)
            if (op.propto == false && op.its_value_is_made_once == false) logp += stan::math::NEG_LOG_SQRT_TWO_PI * n;
            return logp;

      }
      //// (cut SZ1: stock std_normal_lpdf :52-62: the chunks' -0.5 sum(y y), then NEG_LOG_SQRT_TWO_PI N)
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            double logp = sum_of_the_chunks;
            if (op.propto == false) logp += stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(op.R);
            return logp;

      }
      template <typename Y>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const Y& y) {

            give(op, 0, b, n, seed, -y);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_std_normal_lpdf> : kernel_of_a_closing<closing_std_normal_lpdf, 1> {};

//// (Stan's student_t_lpdf, its terms and partials as Stan writes them, each row's one division 1 / (1 + r))
struct closing_student_t_lpdf {

      //// (the rows of x: its column, or nullptr for one number given n times, then that number)
      template <typename X>
      static const double* rows_of(const X& x) {

            if constexpr (std::is_same<X, one_t>::value) {
                  return nullptr;
            } else {
                  return x.data();
            }

      }
      template <typename X>
      static double number_in(const X& x) {

            if constexpr (std::is_same<X, one_t>::value) {
                  return x.functor()();
            } else {
                  return 0.0;
            }

      }
      //// (nu and sigma one number each: one pass over the rows gives d = (y - mu) w into d, sum w and
      //// sum log1p(r); log1p(r) = log(u) + (r - (u - 1)) w with u = 1 + r, and the sum of log(u) is the log of
      //// the product of u in each lane, its exponent taken out at each row (u >= 1, so the lane's product stays
      //// in [0.5, 1) times u, a normal number), one log per lane at the end; a row not finite gives a sum not
      //// finite)
      template <typename Y, typename M>
      //// (cut ST2, the checker's 09:2x lines from stock student_t_lpdf :97-149: each observation in stock's exact
      ////  expressions, a division where stock divides, for a one-number nu and sigma: z = (y - mu) / sigma; r =
      ////  (z z) / nu; l = log1p(r); the value's term (half_nu + 0.5) l; mu's partial ((nu + 1)(y - mu)) / (((1 + r)
      ////  square_sigma) nu) into d; rep = ((nu + 1) r) / (1 + r) - 1; nu's 0.5 (((digamma(half_nu + 0.5) -
      ////  digamma(half_nu)) - l) + rep / nu) and sigma's rep / sigma, summed as stock's broadcast sums them. In
      ////  place of sums_of_one_pass's products by the reciprocals)
      static void terms_of_each_observation(const Y& y,
                                            const M& mu,
                                            const long n,
                                            const double nu,
                                            const double sigma,
                                            const double difference_of_the_digammas,
                                            double* d,
                                            double& sum_of_the_value_terms,
                                            double& sum_of_the_partials_of_nu,
                                            double& sum_of_the_partials_of_sigma) {

            const double* y_rows = rows_of(y);
            const double* mu_rows = rows_of(mu);
            const double y_number = number_in(y);
            const double mu_number = number_in(mu);
            const double half_nu = 0.5 * nu;
            const double square_sigma = sigma * sigma;
            sum_of_the_value_terms = 0.0;
            sum_of_the_partials_of_nu = 0.0;
            sum_of_the_partials_of_sigma = 0.0;
            for (long i = 0; i < n; i++) {
                  const double y_minus_mu = (y_rows != nullptr ? y_rows[i] : y_number)
                                            - (mu_rows != nullptr ? mu_rows[i] : mu_number);
                  const double z = y_minus_mu / sigma;
                  const double r = (z * z) / nu;
                  const double l = stan::math::log1p(r);
                  sum_of_the_value_terms += (half_nu + 0.5) * l;
                  d[i] = ((nu + 1.0) * y_minus_mu) / (((1.0 + r) * square_sigma) * nu);
                  const double rep = ((nu + 1.0) * r) / (1.0 + r) - 1.0;
                  sum_of_the_partials_of_nu += 0.5 * ((difference_of_the_digammas - l) + rep / nu);
                  sum_of_the_partials_of_sigma += rep / sigma;
            }

      }
      template <typename Y, typename V, typename M, typename S>
      static double value(operation& op,
                          const long n,
                          const Y& y,
                          const V& nu,
                          const M& mu,
                          const S& sigma) {

            static constexpr const char* function = "student_t_lpdf";
            const auto check_y = [&]() {

                  check_once_or_each(op, 0, y, [&](const auto& v) {
                        if (may_hold_a_nan(v)) stan::math::check_not_nan(function, "Random variable", v);
                  });

            };
            const auto check_nu = [&]() {

                  check_once_or_each(op, 1, nu, [&](const auto& v) {
                        if (may_hold_a_value_not_positive(v) || may_hold_a_value_not_finite(v)) {
                              stan::math::check_positive_finite(function, "Degrees of freedom parameter", v);
                        }
                  });

            };
            const auto check_mu = [&]() {

                  check_once_or_each(op, 2, mu, [&](const auto& v) {
                        if (may_hold_a_value_not_finite(v)) {
                              stan::math::check_finite(function, "Location parameter", v);
                        }
                  });

            };
            const auto check_sigma = [&]() {

                  check_once_or_each(op, 3, sigma, [&](const auto& v) {
                        if (may_hold_a_value_not_positive(v) || may_hold_a_value_not_finite(v)) {
                              stan::math::check_positive_finite(function, "Scale parameter", v);
                        }
                  });

            };
            //// (cut ST1: stock's prim body, prim/prob/student_t_lpdf.hpp :77-117, line for line on the chunk: its checks
            ////  in its order; half_nu = 0.5 nu; square_y_scaled = square((y - mu) / sigma); square_y_scaled_over_nu =
            ////  that / nu; log1p_val = log1p(that); logp = -sum((half_nu + 0.5) log1p_val); - LOG_SQRT_PI N;
            ////  + (sum(lgamma(half_nu + 0.5)) - sum(lgamma(half_nu)) - 0.5 sum(log(nu))) N / size(nu);
            ////  - sum(log(sigma)) N / size(sigma). One number is stock's size 1, its sum the number itself.
            ////  square_y_scaled_over_nu and log1p_val kept in the scratch for the reverse)
            check_y();
            check_nu();
            check_mu();
            check_sigma();
            values_t square_y_scaled_over_nu(op.scratch.col(0).data(), n);
            values_t log1p_val(op.scratch.col(1).data(), n);
            square_y_scaled_over_nu = ((y - mu) / sigma).square() / nu;
            log1p_val = square_y_scaled_over_nu.unaryExpr([](const double r) { return std::log1p(r); });
            double logp = -(((0.5 * nu) + 0.5) * log1p_val).sum();
            //// (cut SZ1: under the flag, stock's size terms are made once by value_made_once; the four sums a vector nu
            ////  or sigma needs over all N are carried chunk by chunk. Else, a loop's consumer, the chunk's own terms)
            if (op.its_value_is_made_once) {
                  double sum_of_lgamma_of_half_nu_and_a_half = 0.0;
                  double sum_of_lgamma_of_half_nu = 0.0;
                  double sum_of_log_nu = 0.0;
                  double sum_of_log_sigma = 0.0;
                  //// (cut SZ1 b: each sum only under its own term's include_summand test, as value_made_once reads it)
                  if (is_one(op.operands[1]) == false && (op.propto == false || adjoints_go_to(op, 1))) {
                        sum_of_lgamma_of_half_nu_and_a_half
                            = (0.5 * nu + 0.5).unaryExpr([](const double h) { return stan::math::lgamma(h); }).sum();
                        sum_of_lgamma_of_half_nu = (0.5 * nu).unaryExpr([](const double h) { return stan::math::lgamma(h); }).sum();
                        sum_of_log_nu = nu.log().sum();
                  }
                  if (is_one(op.operands[3]) == false && (op.propto == false || adjoints_go_to(op, 3))) {
                        sum_of_log_sigma = sigma.log().sum();
                  }
                  carry_the_sums_of_the_closing(op, sum_of_lgamma_of_half_nu_and_a_half, sum_of_lgamma_of_half_nu,
                                                sum_of_log_nu, sum_of_log_sigma);
                  return logp;
            }
            if (!op.propto) logp -= stan::math::LOG_SQRT_PI * n;
            if (!op.propto || adjoints_go_to(op, 1)) {
                  if (is_one(op.operands[1])) {
                        const double half_nu = 0.5 * number_of(op.operands[1]);
                        logp += (stan::math::lgamma(half_nu + 0.5) - stan::math::lgamma(half_nu)
                                 - 0.5 * std::log(number_of(op.operands[1])))
                                * n;
                  } else {
                        logp += ((0.5 * nu + 0.5).unaryExpr([](const double h) { return stan::math::lgamma(h); }).sum()
                                 - (0.5 * nu).unaryExpr([](const double h) { return stan::math::lgamma(h); }).sum()
                                 - 0.5 * nu.log().sum())
                                * n / n;
                  }
            }
            if (!op.propto || adjoints_go_to(op, 3)) {
                  if (is_one(op.operands[3])) {
                        logp -= std::log(number_of(op.operands[3])) * n;
                  } else {
                        logp -= sigma.log().sum() * n / n;
                  }
            }
            return logp;

      }
      //// (cut SZ1: stock student_t_lpdf :107-117 after the chunks' -sum((half_nu + 0.5) log1p_val), in its order:
      ////  - LOG_SQRT_PI N; + ((sum(lgamma(half_nu + 0.5)) - sum(lgamma(half_nu)) - 0.5 sum(log(nu))) N) / size(nu);
      ////  - (sum(log(sigma)) N) / size(sigma); the sums over all N carried, or a one number's own terms with size 1)
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            const double N = static_cast<double>(op.R);
            const double* const carried = carried_sums_of_the_closing(op);
            double logp = sum_of_the_chunks;
            if (op.propto == false) logp -= stan::math::LOG_SQRT_PI * N;
            if (op.propto == false || adjoints_go_to(op, 1)) {
                  if (is_one(op.operands[1])) {
                        const double nu = number_of(op.operands[1]);
                        const double half_nu = 0.5 * nu;
                        logp += (((stan::math::lgamma(half_nu + 0.5) - stan::math::lgamma(half_nu)) - 0.5 * std::log(nu))
                                 * N)
                                / 1.0;
                  } else if (carried != nullptr) {
                        logp += (((carried[0] - carried[1]) - 0.5 * carried[2]) * N) / N;
                  }
            }
            if (op.propto == false || adjoints_go_to(op, 3)) {
                  if (is_one(op.operands[3])) {
                        logp -= (std::log(number_of(op.operands[3])) * N) / 1.0;
                  } else if (carried != nullptr) {
                        logp -= (carried[3] * N) / N;
                  }
            }
            return logp;

      }
      template <typename Y, typename V, typename M, typename S>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const Y& y,
                           const V& nu,
                           const M& mu,
                           const S& sigma) {

            //// (cut ST1: stock's partials, prim/prob/student_t_lpdf.hpp :119-147, each given as seed * partial:
            ////  deriv_y_mu = (nu + 1) (y - mu) / ((1 + square_y_scaled_over_nu) square(sigma) nu), y takes
            ////  -deriv_y_mu and mu deriv_y_mu; rep_deriv = (nu + 1) square_y_scaled_over_nu / (1 +
            ////  square_y_scaled_over_nu) - 1; nu 0.5 (digamma(half_nu + 0.5) - digamma(half_nu) - log1p_val +
            ////  rep_deriv / nu); sigma rep_deriv / sigma. A one-number operand's partial is the column's sum, the
            ////  engine's sum of a chunk)
            const column_t square_y_scaled_over_nu(op.scratch.col(0).data(), n);
            const column_t log1p_val(op.scratch.col(1).data(), n);
            if (adjoints_go_to(op, 0) || adjoints_go_to(op, 2)) {
                  const auto deriv_y_mu = (nu + 1.0) * (y - mu) / ((1.0 + square_y_scaled_over_nu) * sigma.square() * nu);
                  give(op, 0, b, n, seed, -deriv_y_mu);
                  give(op, 2, b, n, seed, deriv_y_mu);
            }
            if (adjoints_go_to(op, 1) || adjoints_go_to(op, 3)) {
                  const auto rep_deriv = (nu + 1.0) * square_y_scaled_over_nu / (1.0 + square_y_scaled_over_nu) - 1.0;
                  if (adjoints_go_to(op, 1)) {
                        if (is_one(op.operands[1])) {
                              const double half_nu = 0.5 * number_of(op.operands[1]);
                              const double digamma_half_nu_plus_half = stan::math::digamma(half_nu + 0.5);
                              const double digamma_half_nu = stan::math::digamma(half_nu);
                              give(op, 1, b, n, seed,
                                   0.5 * (digamma_half_nu_plus_half - digamma_half_nu - log1p_val + rep_deriv / nu));
                        } else {
                              give(op, 1, b, n, seed,
                                   0.5 * ((0.5 * nu + 0.5).unaryExpr([](const double h) { return stan::math::digamma(h); })
                                          - (0.5 * nu).unaryExpr([](const double h) { return stan::math::digamma(h); })
                                          - log1p_val + rep_deriv / nu));
                        }
                  }
                  give(op, 3, b, n, seed, rep_deriv / sigma);
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_student_t_lpdf> : kernel_of_a_closing<closing_student_t_lpdf, 4> {};

//// (Stan's binomial_lpmf: boundary branches avoid zero times log(0), counts have no adjoints)
struct closing_binomial_lpmf {

      static double partial(const double successes,
                            const double trials,
                            const double theta) {

            if (trials == 0.0) return 0.0;
            if (successes == 0.0) return -trials / (1.0 - theta);
            if (successes == trials) return successes / theta;
            return successes / theta - (trials - successes) / (1.0 - theta);

      }
      //// (cut BN2: stock's one theta partial, prim/prob/binomial_lpmf.hpp :100-116, once at the pass end: sum_n and
      ////  sum_N from slots 0 and 1, their bits cleared (successes and trials are no nodes), the partial put in theta's
      ////  slot 2 for the seed loop that follows)
      static void finish_of_the_one_numbers(operation& op,
                                            const double) {

            if (((op.one_numbers_waiting_for_the_seed >> 1) & 1u) == 0u) return;
            const double sum_n = op.seed_free_sums_of_the_one_numbers[0];
            const double sum_N = op.seed_free_sums_of_the_one_numbers[1];
            op.one_numbers_waiting_for_the_seed &= ~(3u);
            op.seed_free_sums_of_the_one_numbers[2] = partial(sum_n, sum_N, number_of(op.operands[2]));
            op.one_numbers_waiting_for_the_seed |= (1u << 2);

      }
      template <typename S, typename N, typename T>
      static double value(operation& op,
                          const long n,
                          const S& successes,
                          const N& trials,
                          const T& theta) {

            static constexpr const char* function = "binomial_lpmf";
            //// (cut MF1 (iv): stock's checks in its order, each kept by check_in_stocks_order)
            check_in_stocks_order(op, !is_one(op.operands[0]), [&]() {
                  stan::math::check_bounded(function, "Successes variable", successes, 0.0, trials);
            });
            check_in_stocks_order(op, !is_one(op.operands[1]), [&]() {
                  stan::math::check_nonnegative(function, "Population size parameter", trials);
            });
            check_in_stocks_order(op, !is_one(op.operands[2]), [&]() {
                  stan::math::check_bounded(function, "Probability parameter", theta, 0.0, 1.0);
            });
            if (op.propto && !adjoints_go_to(op, 2)) return 0.0;
            double logp = 0.0;
            for (long i = 0; i < n; i++) {
                  const double si = successes.coeff(i);
                  const double ni = trials.coeff(i);
                  const double ti = theta.coeff(i);
                  if (ni == 0.0) continue;
                  if (si == 0.0) logp += ni * stan::math::log1m(ti);
                  else if (si == ni) logp += si * std::log(ti);
                  else logp += si * std::log(ti) + (ni - si) * stan::math::log1m(ti);
            }
            if (!op.propto) {
                  for (long i = 0; i < n; i++) {
                        logp += stan::math::binomial_coefficient_log(trials.coeff(i), successes.coeff(i));
                  }
            }
            return logp;

      }
      template <typename S, typename N, typename T>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const S& successes,
                           const N& trials,
                           const T& theta) {

            if (!adjoints_go_to(op, 2)) return;
            //// (cut BN2: a one theta while SD1 waits for the seed: the chunk's own successes and trials, any kind, rows
            ////  given or not, summed into SD1's slots 0 and 1 (integer data, never a node's), stock's sum_n and sum_N
            ////  over every row once the pass ends; finish_of_the_one_numbers makes stock's one partial from them)
            if (is_one(op.operands[2]) && op.its_one_numbers_wait_for_the_seed) {
                  double sum_n_of_the_chunk = 0.0;
                  double sum_N_of_the_chunk = 0.0;
                  for (long i = 0; i < n; i++) {
                        sum_n_of_the_chunk += successes.coeff(i);
                        sum_N_of_the_chunk += trials.coeff(i);
                  }
                  give_a_one_number(op, 0, seed, sum_n_of_the_chunk);
                  give_a_one_number(op, 1, seed, sum_N_of_the_chunk);
                  return;
            }
            //// (cut BN2: a loop's consumer, its rows stock's calls one by one, so each row's own partial(n_i, N_i, theta),
            ////  the per-row path below; only a closing that multiplies its chunks keeps BN1's whole-column totals)
            if (is_one(op.operands[2]) && op.multiplies_chunks) {
                  //// (cut BN1: stock's one theta takes ONE partial from sum_n and sum_N over every row, prim/prob/
                  ////  binomial_lpmf.hpp :100-116, so only the chunk that ends the rows gives it, its sums over the whole
                  ////  data columns read in place, integers held as numbers, exact in any order)
                  (void)successes;
                  (void)trials;
                  if (op.rows != nullptr) {
                        never_run_unchunked("binomial_lpmf with one theta over rows given (its sums need the whole columns)", n);
                  }
                  if (b + n != op.R) return;
                  const auto total_of = [&](const operand& o) -> double {
                        if (is_one(o)) return number_of(o) * static_cast<double>(op.R);
                        double s = 0.0;
                        if (o.kind == cut_integers || o.kind == small_integers) {
                              for (long r = 0; r < op.R; r++) s += static_cast<double>(o.integers[r * o.stride]);
                        } else if (o.kind == cut_numbers || o.kind == small_numbers) {
                              for (long r = 0; r < op.R; r++) s += o.numbers[r * o.stride];
                        } else {
                              never_run_unchunked("binomial_lpmf with one theta: its successes or trials are no data column", op.R);
                        }
                        return s;
                  };
                  const double g = partial(total_of(op.operands[0]), total_of(op.operands[1]), number_of(op.operands[2]));
                  give(op, 2, b, 1, seed, Eigen::Array<double, -1, 1>::Constant(1, g));
                  return;
            }
            for (long i = 0; i < n; i++) {
                  op.scratch.coeffRef(i, 0) = partial(successes.coeff(i), trials.coeff(i), theta.coeff(i));
            }
            give(op, 2, b, n, seed, column_t(op.scratch.col(0).data(), n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_binomial_lpmf> : kernel_of_a_closing<closing_binomial_lpmf, 3> {};

//// (Stan's bernoulli_logit_lpmf: ntheta = (2 n - 1) theta, cutoff 20, its select of the three branches)
struct closing_bernoulli_logit_lpmf {

      template <typename N, typename T>
      static double value(operation& op,
                          const long n,
                          const N& outcome,
                          const T& theta) {

            static constexpr const char* function = "bernoulli_logit_lpmf";
            //// (cut MF1 (iv): stock's checks in its order, each kept by check_in_stocks_order)
            check_in_stocks_order(op, !is_one(op.operands[0]), [&]() {
                  stan::math::check_bounded(function, "n", outcome, 0, 1);
            });
            check_in_stocks_order(op, !is_one(op.operands[1]), [&]() {
                  if (may_hold_a_nan(theta)) {
                        stan::math::check_not_nan(function, "Logit transformed probability parameter", theta);
                  }
            });
            if (op.propto && !adjoints_go_to(op, 1)) return 0.0;
            values_t ntheta(op.scratch.col(0).data(), n);
            values_t exp_m_ntheta(op.scratch.col(1).data(), n);
            ntheta = (2.0 * outcome - 1.0) * theta;
            //// (cut EX1: stock's exp(-ntheta) on its array, prim :72, Eigen's own .exp())
            exp_m_ntheta = (-ntheta).exp();
            double logp = 0.0;
            for (long i = 0; i < n; i++) {
                  const double nt = ntheta.coeff(i);
                  logp += nt > 20.0 ? -exp_m_ntheta.coeff(i) : (nt < -20.0 ? nt : -std::log1p(exp_m_ntheta.coeff(i)));
            }
            return logp;

      }
      template <typename N, typename T>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const N& outcome,
                           const T&) {

            double* const ntheta = op.scratch.col(0).data();
            const double* const exp_m_ntheta = op.scratch.col(1).data();
            for (long i = 0; i < n; i++) {
                  const double s = 2.0 * outcome.coeff(i) - 1.0;
                  const double nt = ntheta[i];
                  const double e = exp_m_ntheta[i];
                  ntheta[i] = nt > 20.0 ? -e : (nt >= -20.0 ? s * e / (e + 1.0) : s);
            }
            give(op, 1, b, n, seed, column_t(ntheta, n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_bernoulli_logit_lpmf> : kernel_of_a_closing<closing_bernoulli_logit_lpmf, 2> {};

//// (Stan's poisson_log_lpmf: n >= 0, logp = sum(n * theta - exp(theta) - lgamma(n + 1)), partial n - exp(theta))
struct closing_poisson_log_lpmf {

      template <typename N, typename T>
      static double value(operation& op,
                          const long n,
                          const N& outcome,
                          const T& theta) {

            static constexpr const char* function = "poisson_log_lpmf";
            //// (cut PL2 b: a loop's consumer's state is this chunk's own)
            if (op.its_checks_are_a_loops_rows) op.log_zero_of_stocks_call = 0;
            //// (cut MF1 (iv): stock's checks in its order, each kept by check_in_stocks_order)
            check_in_stocks_order(op, !is_one(op.operands[0]), [&]() {
                  stan::math::check_nonnegative(function, "Random variable", outcome);
            });
            check_in_stocks_order(op, !is_one(op.operands[1]), [&]() {
                  if (may_hold_a_nan(theta)) {
                        stan::math::check_not_nan(function, "Log rate parameter", theta);
                  }
            });
            if (op.propto && !adjoints_go_to(op, 1)) return 0.0;
            values_t exp_theta(op.scratch.col(0).data(), n);
            //// (cut EX1: stock's exp(alpha_val), prim :70-71: Eigen's own .exp() on a column, std::exp on one number)
            if constexpr (std::is_same<T, one_t>::value) {
                  exp_theta.setConstant(std::exp(theta.functor()()));
            } else {
                  exp_theta = theta.exp();
            }
            //// (cut PL1: stock's three lines, prim/prob/poisson_log_lpmf.hpp :73-78: logp = sum(n_val * alpha_val);
            ////  logp -= sum(exp_alpha) * N / size(alpha); logp -= sum(lgamma(n_val + 1.0)) * N / size(n); one number
            ////  is stock's size 1, its sum the number itself)
            double logp = 0.0;
            if constexpr (std::is_same<N, one_t>::value) {
                  logp = (outcome.functor()() * theta).sum();
            } else {
                  logp = (outcome * theta).sum();
            }
            //// (cut SZ1: under the flag the size terms are made once by value_made_once from the sums carried over all
            ////  N; the chunk's own terms are then only for its finite test below. Else, a loop's consumer, as before)
            double the_exp_term_of_the_chunk = 0.0;
            double the_lgamma_term_of_the_chunk = 0.0;
            double sum_of_exp_alpha = 0.0;
            double sum_of_lgamma_of_n = 0.0;
            if constexpr (std::is_same<T, one_t>::value) {
                  the_exp_term_of_the_chunk = std::exp(theta.functor()()) * n;
            } else {
                  sum_of_exp_alpha = exp_theta.sum();
                  the_exp_term_of_the_chunk = sum_of_exp_alpha * n / n;
            }
            if (!op.propto) {
                  if constexpr (std::is_same<N, one_t>::value) {
                        the_lgamma_term_of_the_chunk = stan::math::lgamma(outcome.functor()() + 1.0) * n;
                  } else {
                        sum_of_lgamma_of_n = (outcome + 1.0).unaryExpr([](const double v) { return stan::math::lgamma(v); }).sum();
                        the_lgamma_term_of_the_chunk = sum_of_lgamma_of_n * n / n;
                  }
            }
            double the_value_with_its_terms = logp - the_exp_term_of_the_chunk;
            if (!op.propto) the_value_with_its_terms -= the_lgamma_term_of_the_chunk;
            if (op.its_value_is_made_once) {
                  carry_the_sums_of_the_closing(op, sum_of_exp_alpha, sum_of_lgamma_of_n);
            } else {
                  logp = the_value_with_its_terms;
            }
            if (!std::isfinite(the_value_with_its_terms)) {
                  //// (cut PL2: stock's LOG_ZERO return, prim :55-66: an alpha of +inf, or of -inf with its n not 0)
                  bool met = false;
                  if constexpr (std::is_same<T, one_t>::value) {
                        const double t0 = theta.functor()();
                        if (t0 == stan::math::INFTY) met = true;
                        if (t0 == stan::math::NEGATIVE_INFTY) {
                              if constexpr (std::is_same<N, one_t>::value) met = outcome.functor()() != 0.0;
                              else met = (outcome != 0.0).any();
                        }
                  } else {
                        met = (theta == stan::math::INFTY).any()
                              || ((theta == stan::math::NEGATIVE_INFTY) && (outcome != 0.0)).any();
                  }
                  if (met) {
                        //// (one stock call: the whole call is LOG_ZERO with no partials)
                        if (!op.its_checks_are_a_loops_rows) {
                              op.log_zero_of_stocks_call = 1;
                              return stan::math::LOG_ZERO;
                        }
                        //// (cut PL2 b: a loop's consumer, stock's call a row: a row that met it is LOG_ZERO with no
                        ////  partials, every other row stock's own; the met rows' n alpha and exp(alpha) put to 0, the
                        ////  chunk's value the rows' sum, LOG_ZERO added once)
                        op.log_zero_of_stocks_call = 2;
                        const auto met_by_row
                            = (theta == stan::math::INFTY) || ((theta == stan::math::NEGATIVE_INFTY) && (outcome != 0.0));
                        exp_theta = met_by_row.select(0.0, exp_theta);
                        double logp_by_row = met_by_row.select(0.0, outcome * theta).sum() - exp_theta.sum();
                        if (!op.propto) logp_by_row -= the_lgamma_term_of_the_chunk;
                        return logp_by_row + stan::math::LOG_ZERO;
                  }
            }
            return logp;

      }
      //// (cut PL2: stock's LOG_ZERO return read before the chunks, after stock's propto return (prim :51-53): 1 when an
      ////  alpha is +inf or is -inf with its n not 0, 0 when none, -1 when alpha or n is held)
      static int meets_the_whole_call_return(const operation& op) {

            if (op.propto && !adjoints_go_to(op, 1)) return 0;
            const operand& outcome = op.operands[0];
            const operand& alpha = op.operands[1];
            if (!its_values_are_there_before_the_chunks(alpha) || !its_values_are_there_before_the_chunks(outcome)) {
                  return -1;
            }
            for (long i = 0; i < op.R; i++) {
                  const double a = element_before_the_chunks(alpha, i);
                  if (a == stan::math::INFTY) return 1;
                  if (a == stan::math::NEGATIVE_INFTY && element_before_the_chunks(outcome, i) != 0.0) return 1;
            }
            return 0;

      }
      //// (cut SZ1: stock poisson_log_lpmf :73-78 after the chunks' sum(n_val alpha_val): - (sum(exp_alpha) N) /
      ////  size(alpha); - (sum(lgamma(n_val + 1)) N) / size(n) when not propto; the sums over all N carried, a one
      ////  number's term with size 1)
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            //// (cut PL2, Catch A: a call that met stock's LOG_ZERO return is LOG_ZERO itself, nothing added)
            if (op.log_zero_of_stocks_call == 1) return stan::math::LOG_ZERO;
            const double N = static_cast<double>(op.R);
            const double* const carried = carried_sums_of_the_closing(op);
            double logp = sum_of_the_chunks;
            if (is_one(op.operands[1])) {
                  logp -= (std::exp(number_of(op.operands[1])) * N) / 1.0;
            } else if (carried != nullptr) {
                  logp -= (carried[0] * N) / N;
            }
            if (op.propto == false) {
                  if (is_one(op.operands[0])) {
                        logp -= (stan::math::lgamma(number_of(op.operands[0]) + 1.0) * N) / 1.0;
                  } else if (carried != nullptr) {
                        logp -= (carried[1] * N) / N;
                  }
            }
            return logp;

      }
      template <typename N, typename T>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const N& outcome,
                           const T& theta) {

            if (!adjoints_go_to(op, 1)) return;
            //// (cut PL2: a call that met stock's LOG_ZERO return gives no partials; a loop chunk whose rows met it gives 0
            ////  on those rows, stock's partials on the rest)
            if (op.log_zero_of_stocks_call == 1) return;
            const column_t exp_theta(op.scratch.col(0).data(), n);
            if (op.log_zero_of_stocks_call == 2) {
                  give(op, 1, b, n, seed,
                       ((theta == stan::math::INFTY) || ((theta == stan::math::NEGATIVE_INFTY) && (outcome != 0.0)))
                           .select(0.0, outcome - exp_theta));
                  return;
            }
            give(op, 1, b, n, seed, outcome - exp_theta);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_poisson_log_lpmf> : kernel_of_a_closing<closing_poisson_log_lpmf, 2> {};

////
//// ---- Log GLMs: Stan's predictor, log probability and derivatives on the current rows -----------------------
////
template <::nico::chunked_var::call name>
struct closing_log_glm_lpmf {

      static constexpr bool exists = true;
      static double at(const operand& o,
                       const long index) {

            if (is_one(o)) return number_of(o);
            return o.vars != nullptr ? o.vars[index].vi_->val_ : o.numbers[index];

      }
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value
                || n != (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf ? 5 : 4)) return false;
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  for (const int j : {0, 4}) {
                        if (!(is_one(o[j]) || (o[j].cols == 1
                              && (is_cut(o[j]) || o[j].kind == small_vars || o[j].kind == small_numbers)))) {
                              return false;
                        }
                  }
            } else {
                  if (!(o[0].kind == one_integer || o[0].kind == cut_integers
                        || o[0].kind == small_integers)) return false;
            }
            if (!(o[1].kind == cut_numbers || o[1].kind == small_numbers
                  || o[1].kind == cut_vars || o[1].kind == small_vars
                  || o[1].kind == cut_numbers_with_adjoints || o[1].kind == held_operation
                  || o[1].kind == held_columns)) return false;
            if (!(is_one(o[3]) || o[3].vars != nullptr || o[3].numbers != nullptr
                  || o[3].kind == held_operation)) return false;
            if (!is_one(o[3]) && o[3].cols != 1) return false;
            return is_one(o[2]) || o[2].cols == 1;

      }
      static long choose(operation& op) {

            static constexpr const char* function = name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                                                       ? "poisson_log_glm_lpmf"
                                                       : (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                                                              ? "normal_id_glm_lpdf"
                                                              : "bernoulli_logit_glm_lpmf");
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            //// (cut GLM1: stock's terms made once over all N after the last chunk, and a one-number sigma's partial
            ////  from SS over all N)
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  op.value_made_once_of_the_closing = &value_made_once;
                  op.finish_of_the_one_numbers = &finish_of_the_one_numbers;
            } else if constexpr (name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf) {
                  op.value_made_once_of_the_closing = &value_made_once;
            }
            if (!is_one(y)) {
                  stan::math::check_size_match(function, "Vector of dependent variables", y.rows,
                                              "Rows of x", op.R);
            }
            if (!is_one(alpha)) {
                  stan::math::check_size_match(function, "Vector of intercepts", alpha.rows,
                                              "Rows of x", op.R);
            }
            if (!is_one(beta)) {
                  stan::math::check_size_match(function, "Weight vector", beta.rows, "Columns of x", x.cols);
            }
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  if (!is_one(op.operands[4])) {
                        stan::math::check_size_match(function, "Vector of scale parameters", op.operands[4].rows,
                                                    "Rows of x", op.R);
                  }
            }
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            glm_fused_state* const fused = reinterpret_cast<glm_fused_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            return x.cols;

      }
      struct glm_fused_state {

            long ready_b;
            double deriv_sum;

      };
      static_assert(sizeof(glm_fused_state) <= sizeof(operation::call_object),
                    "glm_fused_state fits in call_object");
      //// (Stan's bernoulli_logit_glm on the chunk's x beta in one scalar pass: theta + alpha times its sign
      //// 2 y - 1, kept in theta's column; Stan's cutoff 20 and three branches directly on exp(-ntheta))
      static double forward_of_the_bernoulli_logit_columns(operation& op,
                                                           const long n,
                                                           const double* outcomes,
                                                           const double* intercepts,
                                                           double* theta,
                                                           double* derivative) {

            static constexpr const char* function = "bernoulli_logit_glm_lpmf";
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const double sign = is_one(y) ? 2.0 * number_of(y) - 1.0 : 0.0;
            const double intercept = is_one(alpha) ? number_of(alpha) : 0.0;
            bool binary = outcomes != nullptr || n == 0 || (number_of(y) >= 0.0 && number_of(y) <= 1.0);
            double logp = 0.0;
            for (long i = 0; i < n; i++) {
                  const double s = outcomes == nullptr ? sign : 2.0 * outcomes[i] - 1.0;
                  if (outcomes != nullptr) binary &= outcomes[i] >= 0.0 && outcomes[i] <= 1.0;
                  theta[i] = (theta[i] + (intercepts == nullptr ? intercept : intercepts[i])) * s;
            }
            //// (cut GL1: stock's exp_m_ytheta = exp(-ytheta), prim :117, one Eigen array assignment (the packet exp),
            ////  held here in the derivative's own room; each element is read below before its derivative is written)
            Eigen::Map<Eigen::Array<double, -1, 1>> exp_m_ytheta(derivative, n);
            exp_m_ytheta = (-Eigen::Map<const Eigen::Array<double, -1, 1>>(theta, n)).exp();
            //// (stock's logp = sum(select(...)), log1p an element; theta_derivative's select: -e, (s e) / (e + 1), s)
            for (long i = 0; i < n; i++) {
                  const double s = outcomes == nullptr ? sign : 2.0 * outcomes[i] - 1.0;
                  const double ntheta = theta[i];
                  const double e = exp_m_ytheta.coeff(i);
                  logp += ntheta > 20.0 ? -e : (ntheta < -20.0 ? ntheta : -std::log1p(e));
                  derivative[i] = ntheta > 20.0 ? -e : (ntheta >= -20.0 ? s * e / (e + 1.0) : s);
            }
            //// (cut MF1 (v): stock's checks, prim/prob/bernoulli_logit_glm_lpmf.hpp :85 and :128-132, each on its whole
            ////  argument as stock (an index in its text), in its order, kept by check_in_stocks_order: the outcomes' bound
            ////  first; then, when the value is not finite, the weights (their own index, no row offset), the intercept,
            ////  and ytheta, the chunk's rows)
            check_in_stocks_order(op, outcomes != nullptr, [&]() {
                  if (binary) return;
                  if (outcomes == nullptr) {
                        stan::math::check_bounded(function, "Vector of dependent variables", number_of(y), 0, 1);
                  } else {
                        stan::math::check_bounded(function, "Vector of dependent variables",
                                                  Eigen::Map<const Eigen::Matrix<double, -1, 1>>(outcomes, n), 0, 1);
                  }
            });
            if (!std::isfinite(logp)) {
                  check_in_stocks_order(op, false, [&]() {
                        stan::math::check_finite(function, "Weight vector",
                                                 Eigen::Map<const Eigen::Matrix<double, -1, 1>>(op.small_values.data(), x.cols));
                  });
                  check_in_stocks_order(op, !is_one(alpha), [&]() {
                        if (is_one(alpha)) {
                              stan::math::check_finite(function, "Intercept", number_of(alpha));
                        } else {
                              stan::math::check_finite(function, "Intercept", column_t(intercepts, n));
                        }
                  });
                  check_in_stocks_order(op, true, [&]() {
                        stan::math::check_finite(function, "Matrix of independent variables",
                                                 Eigen::Map<Eigen::Matrix<double, -1, 1>>(theta, n));
                  });
            }
            return logp;

      }
      static double forward_of_the_bernoulli_logit(operation& op,
                                                   const long b,
                                                   const long n,
                                                   double* theta,
                                                   double* derivative) {

            const operand& y = op.operands[0];
            const operand& alpha = op.operands[2];
            const double* outcomes = is_one(y) ? nullptr : column_of(op, 0, b, n, true);
            const double* intercepts = is_one(alpha) ? nullptr : column_of(op, 2, b, n, true);
            return forward_of_the_bernoulli_logit_columns(op, n, outcomes, intercepts, theta, derivative);

      }
      //// (cut MF1 (v) part 2: stock's checks on a whole argument made before its value, ordinal 0, once on the chunk's
      ////  whole column and before any tile: poisson_log_glm's outcomes nonnegative, normal_id_glm's scale positive and
      ////  finite; Stan's own check made only when one of the values could fail it)
      static void first_checks_of_the_glm(operation& op,
                                          const char* const function,
                                          const double* const outcomes,
                                          const double* const scale,
                                          const long n) {

            if constexpr (name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf) {
                  const operand& y = op.operands[0];
                  const bool passes = outcomes == nullptr ? false : (n == 0 || (column_t(outcomes, n) >= 0.0).all());
                  if (!passes && n > 0) {
                        op.check_ordinal_of_the_chunk = 0;
                        check_in_stocks_order(op, outcomes != nullptr, [&]() {
                              if (outcomes == nullptr) {
                                    stan::math::check_nonnegative(function, "Vector of dependent variables", number_of(y));
                              } else {
                                    stan::math::check_nonnegative(function, "Vector of dependent variables",
                                                                  column_t(outcomes, n));
                              }
                        });
                  }
            }
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  const operand& sigma = op.operands[4];
                  if (n > 0 && scale == nullptr) {
                        op.check_ordinal_of_the_chunk = 0;
                        check_in_stocks_order(op, false, [&]() {
                              stan::math::check_positive_finite(function, "Scale vector", number_of(sigma));
                        });
                  } else if (n > 0 && !((column_t(scale, n) > 0.0) && column_t(scale, n).isFinite()).all()) {
                        op.check_ordinal_of_the_chunk = 0;
                        check_in_stocks_order(op, true, [&]() {
                              stan::math::check_positive_finite(function, "Scale vector", column_t(scale, n));
                        });
                  }
            }

      }
      //// (cut MF1 (v) part 2: stock's checks made when the value is not finite, each with its place in stock's list
      ////  as its ordinal, never a count of calls: normal_id_glm's y (1), then the weights, the intercept and the last
      ////  (the sum of squares, one number); poisson_log_glm's weights (1), intercept (2) and theta (3). The weights are
      ////  the K numbers, their own index in the text; a column's rows from the closing's first row)
      template <typename Last>
      static void finite_checks_of_the_glm(operation& op,
                                           const char* const function,
                                           const double* const outcomes,
                                           const double* const intercepts,
                                           const Last& last,
                                           const long n) {

            const operand& y = op.operands[0];
            const operand& alpha = op.operands[2];
            const long K = op.operands[1].cols;
            int ordinal = 1;
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  op.check_ordinal_of_the_chunk = ordinal++;
                  check_in_stocks_order(op, outcomes != nullptr, [&]() {
                        if (outcomes == nullptr) {
                              stan::math::check_finite(function, "Vector of dependent variables", number_of(y));
                        } else {
                              stan::math::check_finite(function, "Vector of dependent variables", column_t(outcomes, n));
                        }
                  });
            }
            op.check_ordinal_of_the_chunk = ordinal++;
            check_in_stocks_order(op, false, [&]() {
                  stan::math::check_finite(function, "Weight vector", op.small_values.head(K));
            });
            op.check_ordinal_of_the_chunk = ordinal++;
            check_in_stocks_order(op, intercepts != nullptr, [&]() {
                  if (intercepts == nullptr) {
                        stan::math::check_finite(function, "Intercept", number_of(alpha));
                  } else {
                        stan::math::check_finite(function, "Intercept", column_t(intercepts, n));
                  }
            });
            op.check_ordinal_of_the_chunk = ordinal;
            check_in_stocks_order(op, !std::is_arithmetic<Last>::value, [&]() {
                  stan::math::check_finite(function, "Matrix of independent variables", last);
            });

      }
      //// (cut GLM1: stock's terms made once over all N, after the last chunk, given the chunks' sum. normal_id_glm,
      ////  stock's order (:203-213): logp = NEG_LOG_SQRT_TWO_PI N, then - N log(sigma) for a one-number sigma, then the
      ////  chunks' -0.5 SS (a vector sigma's sum of log(sigma) is in the chunks'). poisson_log_glm with a one-number y:
      ////  lgamma(y + 1) once (:128), N times for a closing made of poisson_log_lpmf (count 1))
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  const operand& sigma = op.operands[4];
                  double logp = 0.0;
                  if (!op.propto) logp += stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(op.R);
                  if (is_one(sigma) && (!op.propto || has_adjoints(sigma))) {
                        logp -= static_cast<double>(op.R) * stan::math::log(number_of(sigma));
                  }
                  return logp + sum_of_the_chunks;
            } else if constexpr (name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf) {
                  const operand& y = op.operands[0];
                  if (op.propto || !is_one(y)) return sum_of_the_chunks;
                  const double times = op.count == 1 ? static_cast<double>(op.R) : 1.0;
                  return sum_of_the_chunks - times * stan::math::lgamma(number_of(y) + 1.0);
            } else {
                  return sum_of_the_chunks;
            }

      }
      //// (cut GLM1: a one-number sigma's slot holds SS over all N, seed-free; stock's partial (SS - N) / sigma
      ////  (:181-182) made from it once, before its seed)
      static void finish_of_the_one_numbers(operation& op,
                                            const double) {

            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  if (((op.one_numbers_waiting_for_the_seed >> 4) & 1u) == 0u) return;
                  const double inv_sigma = 1.0 / number_of(op.operands[4]);
                  op.seed_free_sums_of_the_one_numbers[4]
                      = (op.seed_free_sums_of_the_one_numbers[4] - static_cast<double>(op.R)) * inv_sigma;
            }

      }
      //// (cut GLM1: sigma's adjoints of the chunk: a vector sigma's (z^2 - 1) / sigma per row, as before; a one-number
      ////  sigma's chunk sum of squares, kept by the forward in scratch (0, 0), into its slot seed-free while the pass
      ////  waits for the seed, else the chunk's own (SS_k - n) / sigma, seed times it)
      static void give_the_scale_of_the_glm(operation& op,
                                            const long b,
                                            const long n,
                                            const double seed) {

            const operand& sigma = op.operands[4];
            //// (cut GLM1 b: only a one-number sigma while its pass waits for the seed reads SS; a loop's consumer, whose
            ////  rows are stock's calls one by one, gives each row's (z^2 - 1) / sigma, each call's own partial)
            if (is_one(sigma) == false || op.its_one_numbers_wait_for_the_seed == false) {
                  give(op, 4, b, n, seed, column_t(op.scratch.col(0).data(), n));
                  return;
            }
            if (adjoints_go_to(op, 4) == false || n == 0) return;
            give_a_one_number(op, 4, seed, op.scratch.coeff(0, 0));

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            static constexpr const char* function = name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf
                                                       ? "poisson_log_glm_lpmf"
                                                       : (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf
                                                              ? "normal_id_glm_lpdf"
                                                              : "bernoulli_logit_glm_lpmf");
            glm_fused_state* const fused = reinterpret_cast<glm_fused_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            if (beta.vars != nullptr) {
                  for (long k = 0; k < x.cols; k++) op.small_values.coeffRef(k) = beta.vars[k].vi_->val_;
            } else {
                  for (long k = 0; k < x.cols; k++) op.small_values.coeffRef(k) = at(beta, k);
            }
            if (n > 0 && x.kind != held_operation && x.kind != held_clone && !has_adjoints(x)
                && x.leading != 0 && x.numbers != nullptr && op.rows == nullptr && x.cols >= 1) {
                  const double* const intercepts_full = is_one(alpha) ? nullptr : column_of(op, 2, b, n, true);
                  const double* const outcomes_full = is_one(y) ? nullptr : column_of(op, 0, b, n, true);
                  const double* scale_full = nullptr;
                  //// (cut MF1 (v) part 2: the whole-argument checks, poisson's outcomes and normal_id's scale, once on the
                  ////  chunk's whole column with ordinal 0, before the tiles, the checker's (b); in place of the loops of
                  ////  scalar checks that were here)
                  if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                        scale_full = is_one(op.operands[4]) ? nullptr : column_of(op, 4, b, n, true);
                  }
                  first_checks_of_the_glm(op, function, outcomes_full, scale_full, n);
                  const bool save_adjoints
                      = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
                  const bool need_beta_adj = save_adjoints && has_adjoints(beta);
                  const bool stack_tile_only = !save_adjoints
                      || (!adjoints_go_to(op, 0)
                          && (is_one(alpha) || !adjoints_go_to(op, 2))
                          && (name != ::nico::chunked_var::call::of_normal_id_glm_lpdf || !adjoints_go_to(op, 4)));
                  const bool sum_scalar_alpha = save_adjoints && is_one(alpha) && adjoints_go_to(op, 2);
                  //// (cut SS3: the tile's rows from the one calculator, SS1's form: the bytes of one row of the tile's work,
                  ////  its x row and its theta and derivative numbers, in place of a min / max of numbers of our own)
                  const long tile_rows = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(n, 8L * (x.cols + 2L));
                  if (need_beta_adj) op.small_adjoints.setZero();
                  double total_logp = 0.0;
                  double alpha_deriv_sum = 0.0;
                  //// (cut GLM1: the chunk's sum of squares, its tiles' sums, for a one-number sigma's partial)
                  double square_sum_of_the_chunk = 0.0;
                  //// (cut MF1 (v) b: whether a tile's checks failed, its tag caught per tile and passed on after the loop)
                  bool a_tile_failed_its_checks = false;
                  for (long sub = 0; sub < n; sub += tile_rows) {
                        const long sub_n = std::min(tile_rows, n - sub);
                        double* const theta_ptr
                            = stack_tile_only ? op.scratch.col(0).data() : (op.scratch.col(0).data() + sub);
                        double* const deriv_ptr
                            = stack_tile_only ? op.scratch.col(1).data() : (op.scratch.col(1).data() + sub);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_sub(theta_ptr, sub_n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X_sub(
                            x.numbers + b + sub, sub_n, x.cols, Eigen::OuterStride<>(x.leading));
                        theta_sub.noalias() = X_sub * op.small_values;
                        const double* const out_sub
                            = outcomes_full == nullptr ? nullptr : (outcomes_full + sub);
                        const double* const int_sub
                            = intercepts_full == nullptr ? nullptr : (intercepts_full + sub);
                        values_t deriv_sub(deriv_ptr, sub_n);
                        if constexpr (name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf) {
                              //// (cut MF1 (v) b: a tile's checks numbered and placed as a chunk's own: ordinal 0 again, its
                              ////  rows from b + sub; its tag caught here, so every later tile's checks still run, and passed
                              ////  on after the loop. Without a catching driver the real failure leaves as it is)
                              const long first_row_of_the_closings_chunk = op.first_row_of_the_chunk;
                              op.check_ordinal_of_the_chunk = 0;
                              op.first_row_of_the_chunk = first_row_of_the_closings_chunk + sub;
                              try {
                                    total_logp += forward_of_the_bernoulli_logit_columns(op, sub_n, out_sub, int_sub, theta_ptr,
                                                                                         deriv_ptr);
                              } catch (const the_chunk_has_a_failed_check&) {
                                    a_tile_failed_its_checks = true;
                              }
                              op.first_row_of_the_chunk = first_row_of_the_closings_chunk;
                        } else {
                              if (int_sub == nullptr) {
                                    theta_sub.array() += number_of(alpha);
                              } else {
                                    theta_sub.array() += column_t(int_sub, sub_n);
                              }
                              if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                                    const operand& sigma = op.operands[4];
                                    const double* const sc_sub
                                        = scale_full == nullptr ? nullptr : (scale_full + sub);
                                    double square_sum = 0.0;
                                    double log_scale = 0.0;
                                    const auto z_of = [&](const auto& inv_sigma) {
                                          if (out_sub == nullptr) {
                                                deriv_sub = (number_of(y) - theta_sub.array()) * inv_sigma;
                                          } else {
                                                deriv_sub
                                                    = (column_t(out_sub, sub_n) - theta_sub.array())
                                                      * inv_sigma;
                                          }
                                          square_sum = deriv_sub.square().sum();
                                          theta_sub.array() = (deriv_sub.square() - 1.0) * inv_sigma;
                                          deriv_sub *= inv_sigma;
                                    };
                                    //// (cut GLM1: stock's terms made once over all N, NEG_LOG_SQRT_TWO_PI N and a
                                    ////  one-number sigma's N log(sigma), are made after the last chunk by value_made_once,
                                    ////  in stock's order (:203, :210), in place of their sub_n shares in each tile; a vector
                                    ////  sigma's sum of log(sigma) stays here, folded in blocks)
                                    //// (cut GLM1 b: a loop's consumer makes no value once, so its tile keeps its own
                                    ////  terms, as before GLM1)
                                    if (sc_sub == nullptr) {
                                          z_of(1.0 / number_of(sigma));
                                          if (op.its_value_is_made_once == false && (op.propto == false || has_adjoints(sigma))) {
                                                log_scale = sub_n * stan::math::log(number_of(sigma));
                                          }
                                    } else {
                                          z_of(1.0 / column_t(sc_sub, sub_n));
                                          if (!op.propto || has_adjoints(sigma)) {
                                                log_scale = column_t(sc_sub, sub_n).log().sum();
                                          }
                                    }
                                    //// (cut MF1 (v) part 2: the tile's checks with stock's ordinals at the tile's own
                                    ////  rows; its tag caught here, so every later tile's checks still run, passed on
                                    ////  after the loop)
                                    if (!std::isfinite(square_sum)) {
                                          const the_checks_read_the_rows_from rows_of_the_tile(op, sub);
                                          try {
                                                finite_checks_of_the_glm(op, function, out_sub, int_sub, square_sum, sub_n);
                                          } catch (const the_chunk_has_a_failed_check&) {
                                                a_tile_failed_its_checks = true;
                                          }
                                    }
                                    total_logp += -0.5 * square_sum - log_scale
                                        + (op.propto || op.its_value_is_made_once
                                               ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * sub_n);
                                    square_sum_of_the_chunk += square_sum;
                              } else {
                                    deriv_sub = theta_sub.array().exp();
                                    double sub_logp = 0.0;
                                    if (out_sub == nullptr) {
                                          //// (cut GLM1: a y of one number: Stan's poisson_log_glm_lpmf takes
                                          ////  lgamma(y + 1) off ONCE in all, and a closing made of Stan's
                                          ////  poisson_log_lpmf (count 1) N times once; made after the last chunk by
                                          ////  value_made_once, in place of each tile's share by its rows)
                                          //// (cut GLM1 c: not made once only in a loop's consumer, where every row
                                          ////  is one stock call with its own lgamma(y + 1), so sub_n of them)
                                          if (op.propto == false && op.its_value_is_made_once == false) {
                                                sub_logp -= static_cast<double>(sub_n) * stan::math::lgamma(number_of(y) + 1.0);
                                          }
                                          sub_logp += (number_of(y) * theta_sub.array() - deriv_sub).sum();
                                          deriv_sub = number_of(y) - deriv_sub;
                                    } else {
                                          const column_t outcome(out_sub, sub_n);
                                          if (!op.propto) {
                                                sub_logp -= (outcome + 1.0).unaryExpr([](const double v) {
                                                      return stan::math::lgamma(v);
                                                }).sum();
                                          }
                                          sub_logp += (outcome * theta_sub.array() - deriv_sub).sum();
                                          deriv_sub = outcome - deriv_sub;
                                    }
                                    //// (cut MF1 (v) part 2: the tile's checks with stock's ordinals at the tile's own
                                    ////  rows; its tag caught here, passed on after the loop)
                                    if (!std::isfinite(deriv_sub.sum())) {
                                          const the_checks_read_the_rows_from rows_of_the_tile(op, sub);
                                          try {
                                                finite_checks_of_the_glm(op, function, out_sub, int_sub, theta_sub, sub_n);
                                          } catch (const the_chunk_has_a_failed_check&) {
                                                a_tile_failed_its_checks = true;
                                          }
                                    }
                                    total_logp += sub_logp;
                              }
                        }
                        if (sum_scalar_alpha) alpha_deriv_sum += deriv_sub.sum();
                        if (need_beta_adj) {
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d_vec(deriv_ptr, sub_n);
                              op.small_adjoints.noalias() += X_sub.transpose() * d_vec;
                        }
                  }
                  //// (cut MF1 (v) b: a tile's failed checks end the chunk now, after every tile has run its own)
                  if (a_tile_failed_its_checks) throw the_chunk_has_a_failed_check{};
                  //// (cut GLM1: a one-number sigma's partial is stock's (SS - N) / sigma over all N, so its reverse
                  ////  reads the chunk's sum of squares, kept in scratch (0, 0): a one-number sigma reads no row of col 0)
                  if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                        if (is_one(op.operands[4]) && op.its_one_numbers_wait_for_the_seed) {
                              op.scratch.coeffRef(0, 0) = square_sum_of_the_chunk;
                        }
                  }
                  if (save_adjoints) fused->ready_b = stack_tile_only ? (b + 1) : -(b + 2);
                  fused->deriv_sum = alpha_deriv_sum;
                  return total_logp;
            }
            if constexpr (name == ::nico::chunked_var::call::of_poisson_log_glm_lpmf) {
                  //// (cut MF1 (v) part 2: Stan's own check of the outcomes, only when one of the chunk's could fail it,
                  ////  on the whole column with ordinal 0, first_checks_of_the_glm)
                  const double* outcomes = is_one(y) ? nullptr : column_of(op, 0, b, n, true);
                  first_checks_of_the_glm(op, function, outcomes, nullptr, n);
            }
            Eigen::Map<Eigen::Matrix<double, -1, 1>> theta(op.scratch.col(0).data(), n);
            if (x.kind == held_operation || x.kind == held_clone) {
                  theta.array() = column_t(column_of(op, 1, b, n, true), n) * op.small_values.coeff(0);
            } else if (x.leading != 0 && x.numbers != nullptr && op.rows == nullptr) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X(
                      x.numbers + b, n, x.cols, Eigen::OuterStride<>(x.leading));
                  theta.noalias() = X * op.small_values;
            } else {
                  for (long i = 0; i < n; i++) {
                        const long row = x.leading == 0 ? 0 : (op.rows == nullptr ? b + i : op.rows[i]);
                        double predictor = 0.0;
                        for (long k = 0; k < x.cols; k++) {
                              predictor += at(x, row + k * (x.leading == 0 ? 1 : x.leading))
                                           * op.small_values.coeff(k);
                        }
                        theta.coeffRef(i) = predictor;
                  }
            }
            values_t derivative(op.scratch.col(1).data(), n);
            if constexpr (name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf) {
                  return forward_of_the_bernoulli_logit(op, b, n, theta.data(), derivative.data());
            }
            if (is_one(alpha)) {
                  theta.array() += number_of(alpha);
            } else {
                  theta.array() += column_t(column_of(op, 2, b, n, true), n);
            }
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  const operand& sigma = op.operands[4];
                  const double* outcome = is_one(y) ? nullptr : column_of(op, 0, b, n, true);
                  const double* scale = is_one(sigma) ? nullptr : column_of(op, 4, b, n, true);
                  double square_sum = 0.0;
                  double log_scale = 0.0;
                  //// (cut MF1 (v) part 2: Stan's own check of the scale, only when one of the chunk's could fail it, on
                  ////  the whole column with ordinal 0, first_checks_of_the_glm)
                  first_checks_of_the_glm(op, function, outcome, scale, n);
                  //// (z = (y - theta) / sigma in the derivative's column, then the two columns from it)
                  const auto z_of = [&](const auto& inv_sigma) {

                        if (outcome == nullptr) {
                              derivative = (number_of(y) - theta.array()) * inv_sigma;
                        } else {
                              derivative = (column_t(outcome, n) - theta.array()) * inv_sigma;
                        }
                        square_sum = derivative.square().sum();
                        theta.array() = (derivative.square() - 1.0) * inv_sigma;
                        derivative *= inv_sigma;

                  };
                  //// (cut GLM1: NEG_LOG_SQRT_TWO_PI N and a one-number sigma's N log(sigma) made once after the last
                  ////  chunk by value_made_once, stock's :203 and :210, in place of their n shares here; a vector sigma's
                  ////  sum of log(sigma) stays, folded in blocks)
                  if (scale == nullptr) {
                        z_of(1.0 / number_of(sigma));
                        //// (cut GLM1 b: a loop's consumer makes no value once, so its chunk keeps its own terms)
                        if (op.its_value_is_made_once == false && (op.propto == false || has_adjoints(sigma))) {
                              log_scale = n * stan::math::log(number_of(sigma));
                        }
                  } else {
                        z_of(1.0 / column_t(scale, n));
                        if (!op.propto || has_adjoints(sigma)) log_scale = column_t(scale, n).log().sum();
                  }
                  //// (cut MF1 (v) part 2: stock's checks when the sum of squares is not finite, finite_checks_of_the_glm)
                  if (!std::isfinite(square_sum)) {
                        const double* const intercepts = is_one(alpha) ? nullptr : column_of(op, 2, b, n, false);
                        finite_checks_of_the_glm(op, function, outcome, intercepts, square_sum, n);
                  }
                  //// (cut GLM1: a one-number sigma's reverse reads the chunk's sum of squares in scratch (0, 0))
                  if (scale == nullptr && n > 0 && op.its_one_numbers_wait_for_the_seed) op.scratch.coeffRef(0, 0) = square_sum;
                  return -0.5 * square_sum - log_scale
                         + (op.propto || op.its_value_is_made_once ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * n);
            }
            //// (Stan's exp(theta) once, in the derivative's column: the log probability from it, then the
            //// derivative)
            derivative = theta.array().exp();
            double logp = 0.0;
            if (is_one(y)) {
                  //// (cut GLM1: a y of one number: lgamma(y + 1) once in all for Stan's poisson_log_glm_lpmf, N times
                  ////  once for a closing made of Stan's poisson_log_lpmf (count 1); made after the last chunk by
                  ////  value_made_once, in place of each chunk's share by its rows)
                  //// (cut GLM1 c: not made once only in a loop's consumer, every row one stock call, so n of them)
                  if (op.propto == false && op.its_value_is_made_once == false) {
                        logp -= static_cast<double>(n) * stan::math::lgamma(number_of(y) + 1.0);
                  }
                  logp += (number_of(y) * theta.array() - derivative).sum();
                  derivative = number_of(y) - derivative;
            } else {
                  const column_t outcome(op.gathered.col(0).data(), n);
                  if (!op.propto) {
                        logp -= (outcome + 1.0).unaryExpr([](const double v) {

                              return stan::math::lgamma(v);

                        }).sum();
                  }
                  logp += (outcome * theta.array() - derivative).sum();
                  derivative = outcome - derivative;
            }
            //// (cut MF1 (v) part 2: stock's checks when the derivative's sum is not finite, finite_checks_of_the_glm)
            if (!std::isfinite(derivative.sum())) {
                  const double* const intercepts = is_one(alpha) ? nullptr : column_of(op, 2, b, n, false);
                  finite_checks_of_the_glm(op, function, nullptr, intercepts, theta, n);
            }
            return logp;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            glm_fused_state* const fused = reinterpret_cast<glm_fused_state*>(op.call_object);
            const long ready = fused->ready_b;
            fused->ready_b = -1;
            if (ready == b + 1 || ready == -(b + 2)) {
                  if (ready == b + 1) {
                        if (is_one(alpha)) give(op, 2, 0, 1, seed, column_t(&fused->deriv_sum, 1));
                  } else {
                        const column_t derivative(op.scratch.col(1).data(), n);
                        if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                              give(op, 0, b, n, seed, -derivative);
                              //// (cut GLM1: a one-number sigma's partial from SS, stock's (SS - N) / sigma)
                              give_the_scale_of_the_glm(op, b, n, seed);
                        }
                        if (is_one(alpha)) {
                              give(op, 2, 0, 1, seed, column_t(&fused->deriv_sum, 1));
                        } else {
                              give(op, 2, b, n, seed, derivative);
                        }
                  }
                  //// (cut SD1 b: the K sums of x^T d stay seed-free; the seed taken once after the pass while it waits
                  ////  for the seed, stock's adj times beta's partial)
                  // if (has_adjoints(beta)) {
                  //       op.small_adjoints *= seed;
                  //       if (is_one(beta)) {
                  //             beta.node->adj_ += op.small_adjoints.sum();
                  //       } else if (beta.vars != nullptr) {
                  //             for (long k = 0; k < x.cols; k++) {
                  //                   beta.vars[k].vi_->adj_ += op.small_adjoints.coeff(k);
                  //             }
                  //       } else if (beta.adjoints != nullptr) {
                  //             for (long k = 0; k < x.cols; k++) beta.adjoints[k] += op.small_adjoints.coeff(k);
                  //       }
                  // }
                  if (has_adjoints(beta)) {
                        if (is_one(beta)) {
                              give_a_one_number(op, 3, seed, op.small_adjoints.sum());
                        } else if (beta.vars != nullptr || beta.adjoints != nullptr) {
                              give_a_small_operand(op, 3, seed, op.small_adjoints.data(), x.cols, 1L);
                        }
                  }
                  return;
            }
            const column_t derivative(op.scratch.col(1).data(), n);
            if constexpr (name == ::nico::chunked_var::call::of_normal_id_glm_lpdf) {
                  give(op, 0, b, n, seed, -derivative);
                  //// (cut GLM1: a one-number sigma's partial from SS, stock's (SS - N) / sigma)
                  give_the_scale_of_the_glm(op, b, n, seed);
            } else {
                  if (op.propto && !has_adjoints(x) && !has_adjoints(alpha) && !has_adjoints(beta)) return;
            }
            give(op, 2, b, n, seed, derivative);
            if (!has_adjoints(x) && !has_adjoints(beta)) return;
            op.small_adjoints.setZero();
            if (!has_adjoints(x) && x.leading != 0 && x.numbers != nullptr && op.rows == nullptr) {
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X(
                      x.numbers + b, n, x.cols, Eigen::OuterStride<>(x.leading));
                  //// (cut SD1 b: x^T times the derivative, the K sums seed-free in every GLM: stock's beta partial, the
                  ////  seed taken once after the pass while it waits for the seed)
                  // if constexpr (name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf) {
                  //       const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a(derivative.data(), n);
                  //       op.small_adjoints.noalias() = X.transpose() * a;
                  //       op.small_adjoints *= seed;
                  // } else {
                  //       values_t scaled(op.scratch.col(2).data(), n);
                  //       scaled = seed * derivative;
                  //       const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a(scaled.data(), n);
                  //       op.small_adjoints.noalias() = X.transpose() * a;
                  // }
                  const Eigen::Map<const Eigen::Matrix<double, -1, 1>> a(derivative.data(), n);
                  op.small_adjoints.noalias() = X.transpose() * a;
            } else if (x.kind == held_operation || x.kind == held_clone) {
                  if (has_adjoints(beta)) {
                        // op.small_adjoints.coeffRef(0)
                        //     = seed * (column_t(column_of(op, 1, b, n, false), n) * derivative).sum();
                        op.small_adjoints.coeffRef(0) = (column_t(column_of(op, 1, b, n, false), n) * derivative).sum();
                  }
                  give(op, 1, b, n, seed * op.small_values.coeff(0), derivative);
            } else {
                  for (long i = 0; i < n; i++) {
                        const long row = x.leading == 0 ? 0 : (op.rows == nullptr ? b + i : op.rows[i]);
                        const double d = seed * derivative.coeff(i);
                        for (long k = 0; k < x.cols; k++) {
                              const long index = row + k * (x.leading == 0 ? 1 : x.leading);
                              if (x.vars != nullptr) x.vars[index].vi_->adj_ += op.small_values.coeff(k) * d;
                              if (x.adjoints != nullptr) x.adjoints[index] += op.small_values.coeff(k) * d;
                              // if (has_adjoints(beta)) op.small_adjoints.coeffRef(k) += at(x, index) * d;
                              if (has_adjoints(beta)) op.small_adjoints.coeffRef(k) += at(x, index) * derivative.coeff(i);
                        }
                  }
            }
            // if (is_one(beta)) {
            //       if (has_adjoints(beta)) beta.node->adj_ += op.small_adjoints.sum();
            // } else if (beta.vars != nullptr) {
            //       for (long k = 0; k < x.cols; k++) beta.vars[k].vi_->adj_ += op.small_adjoints.coeff(k);
            // } else if (beta.adjoints != nullptr) {
            //       for (long k = 0; k < x.cols; k++) beta.adjoints[k * beta.stride] += op.small_adjoints.coeff(k);
            // }
            if (is_one(beta)) {
                  if (has_adjoints(beta)) give_a_one_number(op, 3, seed, op.small_adjoints.sum());
            } else if (beta.vars != nullptr) {
                  give_a_small_operand(op, 3, seed, op.small_adjoints.data(), x.cols, 1L);
            } else if (beta.adjoints != nullptr) {
                  give_a_small_operand(op, 3, seed, op.small_adjoints.data(), x.cols, beta.stride);
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_poisson_log_glm_lpmf> : closing_log_glm_lpmf<::nico::chunked_var::call::of_poisson_log_glm_lpmf> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf>
    : closing_log_glm_lpmf<::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_normal_id_glm_lpdf> : closing_log_glm_lpmf<::nico::chunked_var::call::of_normal_id_glm_lpdf> {};

////
//// ---- nico_bernoulli_logit_glm_lpmf / nico_poisson_log_glm_lpmf: Stan's GLM closing (its takes, checks,
////      operands and reverse), each chunk's values and partials from the call's own NicoSIMD pass ---------
////
template <::nico::chunked_var::call stan_name>
struct closing_nico_log_glm_lpmf : closing_log_glm_lpmf<stan_name> {

      using base = closing_log_glm_lpmf<stan_name>;
      template <typename Tag = void>
      static long choose(operation& op) {

            const long small_rows = base::choose(op);
            op.forward_of_the_closing = &forward<Tag>;
            return small_rows;

      }
      template <typename Tag = void>
      static double forward(operation& op,
                            const long b,
                            const long n) {

            using fused_state = typename base::glm_fused_state;
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            //// (the pass reads x's rows of numbers in place and the outcomes as integers: else Stan's closing)
            const bool rows_of_numbers = n > 0 && x.kind != held_operation && x.kind != held_clone
                && !has_adjoints(x) && x.leading != 0 && x.numbers != nullptr && op.rows == nullptr
                && x.cols >= 1;
            const bool integer_outcomes = y.kind == cut_integers && y.integers != nullptr;
            if (!rows_of_numbers || !integer_outcomes) return base::forward(op, b, n);
            fused_state* const fused = reinterpret_cast<fused_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            if (beta.vars != nullptr) {
                  for (long k = 0; k < x.cols; k++) op.small_values.coeffRef(k) = beta.vars[k].vi_->val_;
            } else {
                  for (long k = 0; k < x.cols; k++) op.small_values.coeffRef(k) = base::at(beta, k);
            }
            const bool save_adjoints = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
            const double* const intercepts = is_one(alpha) ? nullptr : column_of(op, 2, b, n, true);
            const double intercept = is_one(alpha) ? number_of(alpha) : 0.0;
            double* const partials_of_f
                = save_adjoints && !is_one(alpha) ? op.scratch.col(1).data() : nullptr;
            double* const partials_of_beta
                = save_adjoints && has_adjoints(beta) ? op.small_adjoints.data() : nullptr;
            double* const partial_of_alpha = save_adjoints && is_one(alpha) ? &fused->deriv_sum : nullptr;
            bool bad = false;
            double logp = 0.0;
            if constexpr (stan_name == ::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf) {
                  long pt_k_pad = 0L;
                  const double* const pt
                      = nico_find_or_make_glm_packed_rm<Tag>(x.numbers, op.R, x.cols, x.leading, pt_k_pad);
                  if (pt != nullptr) {
                        logp = ::nico::chunked_var::kernel_nico_glm_packed_rm<Tag>::bernoulli_logit_packed_tile(
                            pt, b, n, x.cols, pt_k_pad, op.small_values.data(), y.integers + b, nullptr,
                            0.0, intercepts, intercept, partials_of_f, partials_of_beta,
                            partial_of_alpha, bad);
                        if (!bad && std::isfinite(logp)
                            && (partial_of_alpha == nullptr || std::isfinite(*partial_of_alpha))) {
                              if (save_adjoints) fused->ready_b = is_one(alpha) ? (b + 1) : -(b + 2);
                              return logp;
                        }
                        bad = false;
                  }
                  logp = ::nico::chunked_var::kernel_nico_log_glm_of_a_chunk::bernoulli_logit(
                      y.integers + b, static_cast<int>(n), static_cast<int>(x.cols), x.numbers + b,
                      static_cast<int>(x.leading), op.small_values.data(), intercepts, intercept,
                      partials_of_f, partials_of_beta, partial_of_alpha, bad);
            } else {
                  if (!stan_calls_chunking_only()) {
                        long pt_k_pad = 0L;
                        const double* const pt
                            = nico_find_or_make_glm_packed_rm<Tag>(x.numbers, op.R, x.cols, x.leading, pt_k_pad);
                        if (pt != nullptr) {
                              logp = ::nico::chunked_var::kernel_nico_glm_packed_rm<Tag>::poisson_log_packed_tile(
                                  pt, b, n, x.cols, pt_k_pad, op.small_values.data(), y.integers + b, 0.0,
                                  intercepts, intercept, op.propto, partials_of_f, partials_of_beta,
                                  partial_of_alpha, bad);
                              if (!bad && std::isfinite(logp)
                                  && (partial_of_alpha == nullptr || std::isfinite(*partial_of_alpha))) {
                                    if (save_adjoints) fused->ready_b = is_one(alpha) ? (b + 1) : -(b + 2);
                                    return logp;
                              }
                              bad = false;
                        }
                  }
                  logp = ::nico::chunked_var::kernel_nico_log_glm_of_a_chunk::poisson_log(
                      y.integers + b, static_cast<int>(n), static_cast<int>(x.cols), x.numbers + b,
                      static_cast<int>(x.leading), op.small_values.data(), intercepts, intercept, op.propto,
                      partials_of_f, partials_of_beta, partial_of_alpha, bad);
            }
            //// (an outcome out of range or a predictor not finite: the chunk again by Stan's closing, whose
            ////  checks throw with Stan's own messages)
            if (bad || !std::isfinite(logp)) return base::forward(op, b, n);
            if (save_adjoints) fused->ready_b = -(b + 2);
            return logp;

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_bernoulli_logit_glm_lpmf>
    : closing_nico_log_glm_lpmf<::nico::chunked_var::call::of_bernoulli_logit_glm_lpmf> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_poisson_log_glm_lpmf>
    : closing_nico_log_glm_lpmf<::nico::chunked_var::call::of_poisson_log_glm_lpmf> {};

#ifdef NICOSTAN_A4_FUSED
////
//// ---- Nico fused GLMs: data rows and small coefficients through the existing numeric pass -----------------
////
template <bool student, bool survival>
struct closing_nico_fused_glm {

      using numeric = ::nico::chunked_var::kernel_nico_fused_glm<student, survival>;
      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 6) return false;
            if (o[0].numbers == nullptr || o[1].numbers == nullptr) return false;
            if (o[0].cols != 1 || !is_one(o[4])) return false;
            if (!(is_one(o[2]) || o[2].cols == 1)) return false;
            if (o[3].cols != 1 || is_one(o[3]) || o[3].kind == held_operation) return false;
            if (o[3].vars == nullptr && o[3].numbers == nullptr) return false;
            if constexpr (student) return is_one(o[5]);
            return is_one(o[5]) || (o[5].numbers != nullptr && o[5].cols == 1);

      }
      static long choose(operation& op) {

            const char* function = student ? "nico_student_t_id_glm_lpdf"
                : (survival ? "nico_weibull_log_glm_lccdf" : "nico_weibull_log_glm_lpdf");
            stan::math::check_size_match(function, "Vector of dependent variables", op.operands[0].rows,
                                         "Rows of x", op.R);
            stan::math::check_size_match(function, "Weight vector", op.operands[3].rows,
                                         "Columns of x", op.operands[1].cols);
            if (!is_one(op.operands[2])) {
                  stan::math::check_size_match(function, "Vector of intercepts", op.operands[2].rows,
                                               "Rows of x", op.R);
            }
            if constexpr (!student) {
                  if (!is_one(op.operands[5])) {
                        stan::math::check_size_match(function, "Log of the random variable", op.operands[5].rows,
                                                     "Rows of x", op.R);
                  }
            }
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return op.operands[1].cols + 5;

      }
      static void prepare(operation& op) {

            const operand& beta = op.operands[3];
            const long K = op.operands[1].cols;
            for (long j = 0; j < K; j++) {
                  op.small_values.coeffRef(j) = beta.vars != nullptr ? beta.vars[j].val() : beta.numbers[j];
            }
            numeric::prepare(number_of(op.operands[4]), student ? number_of(op.operands[5]) : 0.0,
                             op.propto, adjoints_go_to(op, 4),
                             student && adjoints_go_to(op, 5), op.small_values.data() + K + 3);

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const long K = x.cols;
            double scalar_alpha = is_one(alpha) ? number_of(alpha) : 0.0;
            const double* a = is_one(alpha) ? &scalar_alpha : column_of(op, 2, b, n, true);
            const double* y = column_of(op, 0, b, n, true);
            const double* log_y = nullptr;
            if constexpr (!student) {
                  if (!is_one(op.operands[5])) log_y = column_of(op, 5, b, n, true);
            }
            return numeric::forward(y, x.numbers + b, x.leading, static_cast<int>(n), static_cast<int>(K),
                                    a, op.small_values.data(), number_of(op.operands[4]),
                                    student ? number_of(op.operands[5]) : 0.0, log_y, is_one(alpha), op.propto,
                                    has_adjoints(alpha), has_adjoints(beta), adjoints_go_to(op, 4),
                                    student && adjoints_go_to(op, 5), op.small_values.data() + K + 3,
                                    op.scratch.col(0).data(),
                                    op.small_adjoints.data(), op.small_adjoints.data() + K,
                                    op.scratch.col(1).data(), op.scratch.col(2).data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const long K = op.operands[1].cols;
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            if (is_one(alpha)) {
                  //// (cut SD1: through give_a_one_number, seed-free while its pass waits for the seed)
                  // if (has_adjoints(alpha)) alpha.node->adj_ += seed * op.small_adjoints.coeff(K);
                  if (has_adjoints(alpha)) give_a_one_number(op, 2, seed, op.small_adjoints.coeff(K));
            } else {
                  give(op, 2, b, n, seed, column_t(op.scratch.col(0).data(), n));
            }
            if (has_adjoints(beta)) {
                  for (long j = 0; j < K; j++) {
                        const double derivative = seed * op.small_adjoints.coeff(j);
                        if (beta.vars != nullptr) beta.vars[j].vi_->adj_ += derivative;
                        else if (beta.adjoints != nullptr) beta.adjoints[j] += derivative;
                  }
            }
            if (adjoints_go_to(op, 4)) {
                  // op.operands[4].node->adj_ += seed * op.small_adjoints.coeff(K + 1);
                  give_a_one_number(op, 4, seed, op.small_adjoints.coeff(K + 1));
            }
            if constexpr (student) {
                  if (adjoints_go_to(op, 5)) {
                        // op.operands[5].node->adj_ += seed * op.small_adjoints.coeff(K + 2);
                        give_a_one_number(op, 5, seed, op.small_adjoints.coeff(K + 2));
                  }
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_student_t_id_glm_lpdf> : closing_nico_fused_glm<true, false> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_weibull_log_glm_lpdf> : closing_nico_fused_glm<false, false> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_weibull_log_glm_lccdf> : closing_nico_fused_glm<false, true> {};
#endif

//// (nico_normal_id_glm_lpdf: operands y, x (data), alpha (a column or one), beta (vars or numbers, not held),
////  sigma (one); each chunk's rows by NicoSIMD's normal pass; small_values: beta's values)
struct closing_nico_normal_id_glm {

      using numeric = ::nico::chunked_var::kernel_nico_normal_id_glm;
      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 5) return false;
            if (o[0].numbers == nullptr || o[1].numbers == nullptr) return false;
            if (o[0].cols != 1 || !is_one(o[4])) return false;
            if (!(is_one(o[2]) || o[2].cols == 1)) return false;
            if (o[3].cols != 1 || is_one(o[3]) || o[3].kind == held_operation) return false;
            return o[3].vars != nullptr || o[3].numbers != nullptr;

      }
      template <typename Tag = void>
      static long choose(operation& op) {

            const char* function = "nico_normal_id_glm_lpdf";
            stan::math::check_size_match(function, "Vector of dependent variables", op.operands[0].rows,
                                         "Rows of x", op.R);
            stan::math::check_size_match(function, "Weight vector", op.operands[3].rows,
                                         "Columns of x", op.operands[1].cols);
            if (!is_one(op.operands[2])) {
                  stan::math::check_size_match(function, "Vector of intercepts", op.operands[2].rows,
                                               "Rows of x", op.R);
            }
            op.forward_of_the_closing = &forward<Tag>;
            op.reverse_of_the_closing = &reverse;
            return op.operands[1].cols + 2;

      }
      static void prepare(operation& op) {

            const operand& beta = op.operands[3];
            const long K = op.operands[1].cols;
            for (long j = 0; j < K; j++) {
                  op.small_values.coeffRef(j) = beta.vars != nullptr ? beta.vars[j].val() : beta.numbers[j];
            }
            stan::math::check_positive_finite("nico_normal_id_glm_lpdf", "Scale vector",
                                              number_of(op.operands[4]));

      }
      template <typename Tag = void>
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const long K = x.cols;
            double scalar_alpha = is_one(alpha) ? number_of(alpha) : 0.0;
            const double* a = is_one(alpha) ? &scalar_alpha : column_of(op, 2, b, n, true);
            const double* y = column_of(op, 0, b, n, true);
            if (n > 0 && !stan_calls_chunking_only() && !has_adjoints(x) && x.kind != held_operation && x.kind != held_clone
                && x.leading != 0 && x.numbers != nullptr && op.rows == nullptr) {
                  long pt_k_pad = 0L;
                  const double* const pt
                      = nico_find_or_make_glm_packed_rm<Tag>(x.numbers, op.R, K, x.leading, pt_k_pad);
                  if (pt != nullptr) {
                        bool bad = false;
                        const double lp = ::nico::chunked_var::kernel_nico_glm_packed_rm<Tag>::normal_id_packed_tile(
                            pt, b, n, K, pt_k_pad, y, a, op.small_values.data(),
                            number_of(op.operands[4]), is_one(alpha), op.propto,
                            has_adjoints(alpha), has_adjoints(beta), adjoints_go_to(op, 4),
                            op.scratch.col(0).data(), op.small_adjoints.data(),
                            op.small_adjoints.data() + K, bad);
                        if (!bad && std::isfinite(lp)) return lp;
                  }
            }
            return numeric::forward(y, x.numbers + b, x.leading, static_cast<int>(n), static_cast<int>(K),
                                    a, op.small_values.data(), number_of(op.operands[4]), is_one(alpha),
                                    op.propto, has_adjoints(alpha), has_adjoints(beta), adjoints_go_to(op, 4),
                                    op.scratch.col(0).data(), op.small_adjoints.data(),
                                    op.small_adjoints.data() + K);

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const long K = op.operands[1].cols;
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            if (is_one(alpha)) {
                  //// (cut SD1: through give_a_one_number, seed-free while its pass waits for the seed)
                  // if (has_adjoints(alpha)) alpha.node->adj_ += seed * op.small_adjoints.coeff(K);
                  if (has_adjoints(alpha)) give_a_one_number(op, 2, seed, op.small_adjoints.coeff(K));
            } else {
                  give(op, 2, b, n, seed, column_t(op.scratch.col(0).data(), n));
            }
            if (has_adjoints(beta)) {
                  for (long j = 0; j < K; j++) {
                        const double derivative = seed * op.small_adjoints.coeff(j);
                        if (beta.vars != nullptr) beta.vars[j].vi_->adj_ += derivative;
                        else if (beta.adjoints != nullptr) beta.adjoints[j] += derivative;
                  }
            }
            if (adjoints_go_to(op, 4)) {
                  // op.operands[4].node->adj_ += seed * op.small_adjoints.coeff(K + 1);
                  give_a_one_number(op, 4, seed, op.small_adjoints.coeff(K + 1));
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_normal_id_glm_lpdf> : closing_nico_normal_id_glm {};

////
//// ---- Grouped Bernoulli GLM: the connected predictor and NicoSIMD's own value and derivative kernels --------
////
struct closing_nico_grouped_bernoulli_glm {

      using numeric = ::nico::chunked_var::kernel_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf;
      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 5) return false;
            const bool no_features = o[1].cols == 0 && o[4].cols == 0;
            return o[0].integers != nullptr && (no_features || o[1].numbers != nullptr)
                   && o[2].integers != nullptr && (is_one(o[3]) || o[3].cols == 1)
                   && (no_features || o[4].kind == held_columns
                       || o[4].vars != nullptr || o[4].numbers != nullptr);

      }
      static long choose(operation& op) {

            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const double groups = number_of(op.operands[4]);
            //// (Stan's own check of each index, only when one of the chunk's is outside 1 to the number of
            //// groups: the smallest and largest read from the indices where they are, gathered only then)
            const int* indices = op.operands[2].integers;
            const long* r = rows_for(op, 2);
            int smallest = std::numeric_limits<int>::max();
            int largest = std::numeric_limits<int>::min();
            if (r == nullptr) {
                  for (long i = 0; i < n; i++) {
                        smallest = std::min(smallest, indices[b + i]);
                        largest = std::max(largest, indices[b + i]);
                  }
            } else {
                  for (long i = 0; i < n; i++) {
                        smallest = std::min(smallest, indices[r[i]]);
                        largest = std::max(largest, indices[r[i]]);
                  }
            }
            if (n > 0 && (smallest < 1 || largest > groups)) {
                  const double* group = column_of(op, 2, b, n, true);
                  for (long i = 0; i < n; i++) {
                        stan::math::check_bounded("nico_bernoulli_logit_glm_w_coeffs_by_grp_lpmf",
                                                  "Group indices", group[i], 1.0, groups);
                  }
            }
            const double* y = column_of(op, 0, b, n, true);
            const double* predictor = column_of(op, 1, b, n, true);
            return numeric::forward(y, predictor, static_cast<int>(n), op.scratch.col(0).data(),
                                    op.scratch.col(1).data(), op.scratch.col(2).data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            give(op, 1, b, n, seed, column_t(op.scratch.col(2).data(), n));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_coefficients_by_group_lpmf>
    : closing_nico_grouped_bernoulli_glm {};

////
//// ---- Ordered logistic GLM: Stan's cutpoint expressions and derivatives on the current rows ----------------
////
struct closing_ordered_logistic_glm_lpmf {

      static constexpr bool exists = true;
      static double at(const operand& o,
                       const long index) {

            if (is_one(o)) return number_of(o);
            return o.vars != nullptr ? o.vars[index].vi_->val_ : o.numbers[index];

      }
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 4) return false;
            if (!(o[0].kind == one_integer || o[0].kind == cut_integers
                  || o[0].kind == small_integers)) return false;
            if (!(o[1].kind == held_columns || o[1].kind == held_operation
                  || o[1].kind == cut_numbers_with_adjoints || o[1].kind == cut_vars
                  || o[1].kind == small_vars || o[1].kind == cut_numbers || o[1].kind == small_numbers)) {
                  return false;
            }
            if ((o[1].kind == held_operation || o[1].kind == cut_numbers_with_adjoints)
                && o[1].cols != 1) return false;
            if (!(o[2].kind == one_number || o[2].kind == held_operation
                  || o[2].kind == cut_numbers_with_adjoints
                  || o[2].kind == cut_vars || o[2].kind == small_vars
                  || o[2].kind == cut_numbers || o[2].kind == small_numbers)) return false;
            if (!(o[3].kind == cut_vars || o[3].kind == small_vars
                  || o[3].kind == cut_numbers || o[3].kind == small_numbers)) return false;
            return o[2].cols == 1 && o[3].cols == 1;

      }
      struct ordered_glm_fused_state {

            long ready_b;
            bool cuts_prepared;
            bool cut_table_ready;

      };
      static_assert(sizeof(ordered_glm_fused_state) <= sizeof(operation::call_object),
                    "ordered_glm_fused_state fits in call_object");
      static long choose(operation& op) {

            static constexpr const char* function = "ordered_logistic_glm_lpmf";
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& beta = op.operands[2];
            const operand& cuts = op.operands[3];
            stan::math::check_size_match(function, "Weight vector", beta.rows, "Columns of x", x.cols);
            if (!is_one(y)) {
                  stan::math::check_size_match(function, "Vector of dependent variables", y.rows,
                                              "Rows of x", op.R);
            }
            const bool connected_fuse = (x.kind == held_operation || x.kind == held_clone
                || x.kind == cut_numbers_with_adjoints) && beta.rows == 1
                && beta.kind != held_operation && beta.kind != held_clone;
            op.scratch_columns = 16;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            ordered_glm_fused_state* const fused
                = reinterpret_cast<ordered_glm_fused_state*>(op.call_object);
            fused->ready_b = -1;
            fused->cuts_prepared = false;
            fused->cut_table_ready = false;
            //// (cut OC2: scratch column 3 holds the cut-points' sums by category, C + 2 numbers, in every chunk, the
            ////  remainder's too; so the closing's workspace rows are at least C + 2, sized once with the record)
            op.workspace_rows = std::max(op.workspace_rows, cuts.rows + 2);
            //// (one-byte category limit: uint8_t index fits 1..C+1 for C <= 254; C > 254 runs chunk-by-chunk on the ordinary chunked path)
            return x.cols + (cuts.rows <= 254 ? 5 * (cuts.rows + 2) : 0);

      }
      static void prepare(operation& op) {

            static constexpr const char* function = "ordered_logistic_glm_lpmf";
            ordered_glm_fused_state* const fused
                = reinterpret_cast<ordered_glm_fused_state*>(op.call_object);
            const operand& cuts = op.operands[3];
            const long K = op.operands[2].rows;
            const long C = cuts.rows;
            for (long k = 1; k < C; k++) {
                  stan::math::check_greater(function, "Cut-points", at(cuts, k), at(cuts, k - 1));
            }
            if (C > 0) {
                  if (C > 1) stan::math::check_finite(function, "Final cut-point", at(cuts, C - 1));
                  stan::math::check_finite(function, "First cut-point", at(cuts, 0));
            }
            fused->cuts_prepared = true;
            fused->cut_table_ready = false;
            //// (one-byte category limit C <= 254 and nico_-only: A1 stan_calls_chunking_only() never enters; C > 254 runs chunk-by-chunk)
            if (!stan_calls_chunking_only() && C <= 254 && op.R >= C + 2) {
                  const long M = C + 2;
                  double* const padded = op.small_values.data() + K;
                  double* const log_term = padded + M;
                  double* const term_of_d1 = log_term + M;
                  double* const term_of_d2 = term_of_d1 + M;
                  padded[0] = -INFINITY;
                  for (long k = 0; k < C; k++) padded[k + 1] = at(cuts, k);
                  padded[C + 1] = INFINITY;
                  terms_of_categories(padded, padded + 1, log_term + 1, term_of_d1 + 1,
                                      term_of_d2 + 1, C + 1);
                  fused->cut_table_ready = true;
            }

      }
      //// (Stan's own check of each category, only when one of the chunk's is outside 1 to C + 1)
      static void check_the_categories(const char* function,
                                       const operand& y,
                                       const long b,
                                       const long n,
                                       const long C) {

            if (n == 0) return;
            if (is_one(y)) {
                  stan::math::check_bounded(function, "Vector of dependent variables",
                                            static_cast<int>(number_of(y)), 1, C + 1);
                  return;
            }
            const Eigen::Map<const Eigen::Array<int, -1, 1>> categories(y.integers + b, n);
            if (categories.minCoeff() >= 1 && categories.maxCoeff() <= C + 1) return;
            for (long i = 0; i < n; i++) {
                  stan::math::check_bounded(function, "Vector of dependent variables", y.integers[b + i], 1,
                                            C + 1);
            }

      }
      static void terms_of_categories(const double* lower,
                                       const double* upper,
                                       double* log_term,
                                       double* term_of_d1,
                                       double* term_of_d2,
                                       const long n) {

            for (long i = 0; i < n; i++) {
                  const double gap = lower[i] - upper[i];
                  const double e = std::exp(gap);
                  log_term[i] = stan::math::log1m_exp(gap);
                  term_of_d1[i] = e / (e - 1.0);
                  term_of_d2[i] = 1.0 / (1.0 - e);
            }

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            static constexpr const char* function = "ordered_logistic_glm_lpmf";
            ordered_glm_fused_state* const fused
                = reinterpret_cast<ordered_glm_fused_state*>(op.call_object);
            fused->ready_b = -1;
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& beta = op.operands[2];
            const operand& cuts = op.operands[3];
            const long K = beta.rows;
            const long C = cuts.rows;
            //// (cut MF1 (v) part 3, stock ordered_logistic_glm_lpmf :82-88 in its order, through check_in_stocks_order
            ////  with explicit ordinals: y bounded 1 .. C + 1 (0) on the chunk's column; the cut-points ordered (1), the
            ////  final cut-point finite when C > 1 (2), the first finite (3); each Stan check made only when its cheap
            ////  test fails. OC1: check_ordered on the C values, stock's own text, in place of check_greater pair by pair)
            if (n > 0) {
                  bool the_categories_pass = true;
                  if (is_one(y)) {
                        const double category = number_of(y);
                        the_categories_pass = category >= 1.0 && category <= static_cast<double>(C + 1);
                  } else {
                        const Eigen::Map<const Eigen::Array<int, -1, 1>> categories(y.integers + b, n);
                        the_categories_pass = categories.minCoeff() >= 1 && categories.maxCoeff() <= C + 1;
                  }
                  if (the_categories_pass == false) {
                        op.check_ordinal_of_the_chunk = 0;
                        check_in_stocks_order(op, is_one(y) == false, [&]() {
                              if (is_one(y)) {
                                    stan::math::check_bounded(function, "Vector of dependent variables",
                                                              static_cast<int>(number_of(y)), 1, C + 1);
                              } else {
                                    const Eigen::Map<const Eigen::Array<int, -1, 1>> categories(y.integers + b, n);
                                    stan::math::check_bounded(function, "Vector of dependent variables", categories, 1,
                                                              C + 1);
                              }
                        });
                  }
            }
            if (fused->cuts_prepared == false && C > 0) {
                  bool the_cuts_pass = std::isfinite(at(cuts, 0)) && std::isfinite(at(cuts, C - 1));
                  for (long k = 1; k < C && the_cuts_pass; k++) the_cuts_pass = at(cuts, k) > at(cuts, k - 1);
                  if (the_cuts_pass == false) {
                        double* const values_of_the_cuts = numbers_of_the_evaluation(C);
                        for (long k = 0; k < C; k++) values_of_the_cuts[k] = at(cuts, k);
                        const Eigen::Map<const Eigen::Matrix<double, -1, 1>> cut_points(values_of_the_cuts, C);
                        op.check_ordinal_of_the_chunk = 1;
                        check_in_stocks_order(op, false, [&]() {
                              stan::math::check_ordered(function, "Cut-points", cut_points);
                        });
                        if (C > 1) {
                              op.check_ordinal_of_the_chunk = 2;
                              check_in_stocks_order(op, false, [&]() {
                                    stan::math::check_finite(function, "Final cut-point", cut_points.coeff(C - 1));
                              });
                        }
                        op.check_ordinal_of_the_chunk = 3;
                        check_in_stocks_order(op, false, [&]() {
                              stan::math::check_finite(function, "First cut-point", cut_points.coeff(0));
                        });
                  }
            }
            //// (cut MF1 (v) part 3: y is read as an index below, so the chunk ends here when a check failed)
            the_checks_of_this_chunk_are_done(op);
            const bool connected = x.kind == held_operation || x.kind == held_clone
                || x.kind == cut_numbers_with_adjoints;
            const double* predictor = connected ? column_of(op, 1, b, n, true) : nullptr;
            if (C == 0 || (op.propto && !has_adjoints(x) && !has_adjoints(beta) && !has_adjoints(cuts))) {
                  return 0.0;
            }
            const bool dense_x = !connected && !has_adjoints(x) && x.leading != 0
                && x.numbers != nullptr && op.rows == nullptr && K >= 1
                && beta.kind != held_operation && beta.kind != held_clone;
            const bool connected_fuse = connected && K == 1
                && beta.kind != held_operation && beta.kind != held_clone;
            //// (one-byte category limit C <= 254; C > 254 runs chunk-by-chunk on the ordinary chunked path)
            const bool can_fuse = (dense_x || connected_fuse) && C <= 254
                && op.small_adjoints.size() >= K + C + 2;
            const bool use_cut_table = !stan_calls_chunking_only() && n >= C + 2
                && op.scratch.cols() >= 7;
            const long M = C + 2;
            //// (one-byte category limit C <= 254; C > 254 runs chunk-by-chunk without the precomputed table)
            const bool precomputed_cuts = C <= 254 && fused->cut_table_ready && use_cut_table;
            double* padded = precomputed_cuts ? (op.small_values.data() + K)
                : (use_cut_table ? op.scratch.col(3).data() : nullptr);
            double* log_term = precomputed_cuts ? (op.small_values.data() + K + M)
                : (use_cut_table ? op.scratch.col(4).data() : nullptr);
            double* term_of_d1 = precomputed_cuts ? (op.small_values.data() + K + 2 * M)
                : (use_cut_table ? op.scratch.col(5).data() : nullptr);
            double* term_of_d2 = precomputed_cuts ? (op.small_values.data() + K + 3 * M)
                : (use_cut_table ? op.scratch.col(6).data() : nullptr);
            if (use_cut_table && !precomputed_cuts) {
                  padded[0] = -INFINITY;
                  for (long k = 0; k < C; k++) padded[k + 1] = at(cuts, k);
                  padded[C + 1] = INFINITY;
                  terms_of_categories(padded, padded + 1, log_term + 1, term_of_d1 + 1,
                                      term_of_d2 + 1, C + 1);
            }
            const bool save_adjoints = can_fuse;
            const bool save_x_deriv = connected_fuse && has_adjoints(x);
            const bool need_beta_adj = save_adjoints && has_adjoints(beta);
            const bool need_cuts_adj = save_adjoints && cuts.vars != nullptr;
            if (dense_x) {
                  for (long k = 0; k < K; k++) op.small_values.coeffRef(k) = at(beta, k);
            }
            if (need_beta_adj) op.small_adjoints.head(K).setZero();
            if (need_cuts_adj) op.small_adjoints.segment(K, C + 2).setZero();
            //// (cut SS3: the tile's rows from the one calculator, SS1's form: the bytes of one row of the tile's work, its
            ////  x row, its theta and derivative numbers and the two cut-point columns, in place of numbers of our own)
            const long tile_rows = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(n, 8L * (K + 4L));
            double* const cuts_y1_stack = op.scratch.col(7).data();
            double* const cuts_y2_stack = op.scratch.col(8).data();
            double* const cut1_stack = op.scratch.col(9).data();
            double* const cut2_stack = op.scratch.col(10).data();
            double* const log_terms_stack = op.scratch.col(11).data();
            double* const terms_of_d1_stack = op.scratch.col(12).data();
            double* const terms_of_d2_stack = op.scratch.col(13).data();
            double* const m_log_1p_exp_cut1_stack = op.scratch.col(14).data();
            double* const m_log_1p_exp_m_cut2_stack = op.scratch.col(15).data();
            const int category = is_one(y) ? static_cast<int>(number_of(y)) : 0;
            double logp = 0.0;
            double location_sum = 0.0;
            for (long sub = 0; sub < n; sub += tile_rows) {
                  const long sub_n = std::min(tile_rows, n - sub);
                  double* const loc_ptr = (can_fuse && !save_x_deriv)
                      ? op.scratch.col(0).data() : (op.scratch.col(0).data() + sub);
                  double* const d1_ptr = can_fuse ? op.scratch.col(1).data() : (op.scratch.col(1).data() + sub);
                  double* const d2_ptr = can_fuse ? op.scratch.col(2).data() : (op.scratch.col(2).data() + sub);
                  values_t location(loc_ptr, sub_n);
                  values_t d1(d1_ptr, sub_n);
                  values_t d2(d2_ptr, sub_n);
                  values_t cuts_y1(cuts_y1_stack, sub_n);
                  values_t cuts_y2(cuts_y2_stack, sub_n);
                  values_t cut1(cut1_stack, sub_n);
                  values_t cut2(cut2_stack, sub_n);
                  values_t log_terms(log_terms_stack, sub_n);
                  values_t terms_of_d1(terms_of_d1_stack, sub_n);
                  values_t terms_of_d2(terms_of_d2_stack, sub_n);
                  values_t m_log_1p_exp_cut1(m_log_1p_exp_cut1_stack, sub_n);
                  values_t m_log_1p_exp_m_cut2(m_log_1p_exp_m_cut2_stack, sub_n);
                  if (use_cut_table) {
                        if (is_one(y)) {
                              cuts_y1.setConstant(padded[category]);
                              cuts_y2.setConstant(padded[category - 1]);
                              log_terms.setConstant(log_term[category]);
                              terms_of_d1.setConstant(term_of_d1[category]);
                              terms_of_d2.setConstant(term_of_d2[category]);
                        } else {
                              const int* const categories = y.integers + b + sub;
                              for (long i = 0; i < sub_n; i++) {
                                    const int c = categories[i];
                                    cuts_y1_stack[i] = padded[c];
                                    cuts_y2_stack[i] = padded[c - 1];
                                    log_terms_stack[i] = log_term[c];
                                    terms_of_d1_stack[i] = term_of_d1[c];
                                    terms_of_d2_stack[i] = term_of_d2[c];
                              }
                        }
                  } else {
                        for (long i = 0; i < sub_n; i++) {
                              const int c = is_one(y) ? category : y.integers[b + sub + i];
                              cuts_y1_stack[i] = c != C + 1 ? at(cuts, c - 1) : INFINITY;
                              cuts_y2_stack[i] = c != 1 ? at(cuts, c - 2) : -INFINITY;
                        }
                        terms_of_categories(cuts_y2_stack, cuts_y1_stack, log_terms_stack,
                                            terms_of_d1_stack, terms_of_d2_stack, sub_n);
                  }
                  if (connected) {
                        const double b0 = at(beta, 0);
                        if (b0 == 1.0) location = column_t(predictor + sub, sub_n);
                        else location = column_t(predictor + sub, sub_n) * b0;
                  } else if (dense_x) {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> loc_vec(loc_ptr, sub_n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X_sub(
                            x.numbers + b + sub, sub_n, K, Eigen::OuterStride<>(x.leading));
                        loc_vec.noalias() = X_sub * op.small_values.head(K);
                  } else {
                        for (long i = 0; i < sub_n; i++) {
                              const long row = b + sub + i;
                              double sum = 0.0;
                              for (long k = 0; k < K; k++) {
                                    const long stride = x.leading == 0 ? 1 : x.leading;
                                    sum += at(x, (x.leading == 0 ? 0 : row) + k * stride) * at(beta, k);
                              }
                              loc_ptr[i] = sum;
                        }
                  }
                  location_sum += location.sum();
                  cut2 = location - cuts_y2;
                  cut1 = location - cuts_y1;
                  for (long i = 0; i < sub_n; i++) {
                        const double c1 = cut1_stack[i];
                        const double c2 = cut2_stack[i];
                        const double e1 = std::exp(-std::abs(c1));
                        const double e2 = std::exp(-std::abs(c2));
                        const double r1 = 1.0 / (1.0 + e1);
                        const double r2 = 1.0 / (1.0 + e2);
                        m_log_1p_exp_cut1_stack[i] = -(std::max(c1, 0.0) + std::log1p(e1));
                        m_log_1p_exp_m_cut2_stack[i] = std::min(c2, 0.0) - std::log1p(e2);
                        //// (cut OG1: stock's exp_m_cut / (1 + exp_m_cut) where the cut is above 0, a division)
                        const double a1 = (c2 > 0.0 ? e2 / (1.0 + e2) : r2) - terms_of_d1_stack[i];
                        const double a2 = terms_of_d2_stack[i] - (c1 > 0.0 ? e1 / (1.0 + e1) : r1);
                        d1_ptr[i] = a1;
                        d2_ptr[i] = a2;
                        loc_ptr[i] = a1 - a2;
                  }
                  if (category == 1) {
                        logp += m_log_1p_exp_cut1.sum();
                  } else if (category == C + 1) {
                        logp += m_log_1p_exp_m_cut2.sum();
                  } else {
                        //// (cut OG1: stock's log1m_exp(cut1 - cut2) on the rows, never the cut gap's table)
                        log_terms = (cut1 - cut2).unaryExpr([](const double v) { return stan::math::log1m_exp(v); });
                        double sub_logp = (m_log_1p_exp_m_cut2 + log_terms + m_log_1p_exp_cut1).sum();
                        if (!std::isfinite(sub_logp)) {
                              if (is_one(y)) {
                                    sub_logp = (m_log_1p_exp_m_cut2 + log_terms + m_log_1p_exp_cut1).sum();
                              } else {
                                    const Eigen::Map<const Eigen::Array<int, -1, 1>> cats(
                                        y.integers + b + sub, sub_n);
                                    sub_logp = (cats == 1).select(m_log_1p_exp_cut1,
                                        (cats == static_cast<int>(C + 1)).select(m_log_1p_exp_m_cut2,
                                            m_log_1p_exp_m_cut2 + log_terms + m_log_1p_exp_cut1)).sum();
                              }
                        }
                        logp += sub_logp;
                  }
                  if (need_beta_adj) {
                        if (connected_fuse) {
                              op.small_adjoints.coeffRef(0)
                                  += (column_t(predictor + sub, sub_n)
                                      * column_t(loc_ptr, sub_n)).sum();
                        } else {
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d_vec(
                                  loc_ptr, sub_n);
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0,
                                               Eigen::OuterStride<>> X_sub(
                                  x.numbers + b + sub, sub_n, K,
                                  Eigen::OuterStride<>(x.leading));
                              op.small_adjoints.head(K).noalias() += X_sub.transpose() * d_vec;
                        }
                  }
                  if (need_cuts_adj) {
                        double* const by_cut = op.small_adjoints.data() + K;
                        if (is_one(y)) {
                              by_cut[category] += column_t(d2_ptr, sub_n).sum();
                              by_cut[category - 1] -= column_t(d1_ptr, sub_n).sum();
                        } else {
                              const int* const categories = y.integers + b + sub;
                              for (long q = 0; q < sub_n; q++) {
                                    const int c = categories[q];
                                    by_cut[c] += d2_ptr[q];
                                    by_cut[c - 1] -= d1_ptr[q];
                              }
                        }
                  }
            }
            //// (cut MF1 (v) part 3, stock :125-126 when the location sum is not finite: the weight vector (4), then the
            ////  matrix of independent variables (5), each one whole check as stock's, in place of element by element)
            if (!std::isfinite(location_sum)) {
                  for (long k = 0; k < K; k++) op.small_values.coeffRef(k) = at(beta, k);
                  op.check_ordinal_of_the_chunk = 4;
                  check_in_stocks_order(op, false, [&]() {
                        stan::math::check_finite(function, "Weight vector", op.small_values.head(K));
                  });
                  op.check_ordinal_of_the_chunk = 5;
                  if (connected) {
                        check_in_stocks_order(op, true, [&]() {
                              stan::math::check_finite(function, "Matrix of independent variables", column_t(predictor, n));
                        });
                  } else if (x.leading != 0 && x.numbers != nullptr && op.rows == nullptr) {
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X_of_the_chunk(x.numbers + b,
                                                                                                                      n,
                                                                                                                      K,
                                                                                                                      Eigen::OuterStride<>(x.leading));
                        check_in_stocks_order(op, true, [&]() {
                              stan::math::check_finite(function, "Matrix of independent variables", X_of_the_chunk);
                        });
                  } else {
                        check_in_stocks_order(op, false, [&]() {
                              for (long k = 0; k < K; k++) {
                                    for (long i = 0; i < n; i++) {
                                          const long row = x.leading == 0 ? 0 : b + i;
                                          const long stride = x.leading == 0 ? 1 : x.leading;
                                          stan::math::check_finite(function, "Matrix of independent variables",
                                                                   at(x, row + k * stride));
                                    }
                              }
                        });
                  }
            }
            if (save_adjoints) fused->ready_b = b + 1;
            return logp;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& beta = op.operands[2];
            const operand& cuts = op.operands[3];
            const long K = beta.rows;
            const long C = cuts.rows;
            if (C == 0 || (op.propto && !has_adjoints(x) && !has_adjoints(beta) && !has_adjoints(cuts))) {
                  return;
            }
            const bool connected = x.kind == held_operation || x.kind == held_clone
                || x.kind == cut_numbers_with_adjoints;
            ordered_glm_fused_state* const fused
                = reinterpret_cast<ordered_glm_fused_state*>(op.call_object);
            const long ready = fused->ready_b;
            fused->ready_b = -1;
            if (ready == b + 1) {
                  if (has_adjoints(beta)) give_beta_adjoints(op, K, seed);
                  if (cuts.vars != nullptr) {
                        const double* const by_cut = op.small_adjoints.data() + K;
                        //// (cut SD1 b: the C sums seed-free while the pass waits for the seed)
                        give_a_small_operand(op, 3, seed, by_cut + 1, C, 1L);
                  }
                  if (connected && has_adjoints(x)) {
                        const column_t derivative(op.scratch.col(0).data(), n);
                        //// (cut OC2: stock's x partial d beta^T, then adj times it: seed (d_i beta_0), the product first)
                        add_into_the_operand(op, 1, b, n, seed * (derivative * at(beta, 0)));
                  }
                  return;
            }
            if (!connected) {
                  if (!has_adjoints(x) && x.leading != 0 && x.numbers != nullptr && op.rows == nullptr
                      && K >= 1 && beta.kind != held_operation && beta.kind != held_clone) {
                        if (has_adjoints(beta)) {
                              const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>
                                  X(x.numbers + b, n, K, Eigen::OuterStride<>(x.leading));
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d_vec(
                                  op.scratch.col(0).data(), n);
                              op.small_adjoints.head(K).noalias() = X.transpose() * d_vec;
                              give_beta_adjoints(op, K, seed);
                        }
                  } else {
                        //// (cut OC2: stock's beta partial x^T d, seed-free summed, then adj times it once through
                        ////  give_beta_adjoints; stock's x partial d beta^T, so x takes seed (d_i beta_k), the product first)
                        const bool beta_takes_adjoints = has_adjoints(beta);
                        if (beta_takes_adjoints) op.small_adjoints.head(K).setZero();
                        for (long i = 0; i < n; i++) {
                              const long row = b + i;
                              const double d = op.scratch.coeff(i, 0);
                              for (long k = 0; k < K; k++) {
                                    const long stride = x.leading == 0 ? 1 : x.leading;
                                    const long index = (x.leading == 0 ? 0 : row) + k * stride;
                                    if (x.vars != nullptr) x.vars[index].vi_->adj_ += seed * (d * at(beta, k));
                                    if (beta_takes_adjoints) op.small_adjoints.coeffRef(k) += at(x, index) * d;
                              }
                        }
                        if (beta_takes_adjoints) give_beta_adjoints(op, K, seed);
                  }
            }
            give_cuts_adjoints(op, b, n, seed);
            if (connected) {
                  //// (beta's adjoint: the chunk's predictor times each row's derivative, summed)
                  const column_t derivative(op.scratch.col(0).data(), n);
                  //// (cut OC2: beta's sum seed-free, adj times it once through give_beta_adjoints; x seed (d beta_0))
                  if (has_adjoints(beta)) {
                        op.small_adjoints.coeffRef(0) = (column_t(column_of(op, 1, b, n, false), n) * derivative).sum();
                        give_beta_adjoints(op, 1, seed);
                  }
                  if (has_adjoints(x)) add_into_the_operand(op, 1, b, n, seed * (derivative * at(beta, 0)));
            }

      }
      static void give_beta_adjoints(operation& op,
                                     const long K,
                                     const double seed) {

            const operand& beta = op.operands[2];
            //// (cut SD1 b: the K sums seed-free while the pass waits for the seed, stock's adj times beta's partial once)
            if (is_one(beta)) {
                  give_a_one_number(op, 2, seed, op.small_adjoints.coeff(0));
            } else if (beta.vars != nullptr || beta.adjoints != nullptr) {
                  give_a_small_operand(op, 2, seed, op.small_adjoints.data(), K, 1L);
            }

      }
      static void give_cuts_adjoints(operation& op,
                                     const long b,
                                     const long n,
                                     const double seed) {

            const operand& y = op.operands[0];
            const operand& cuts = op.operands[3];
            const long C = cuts.rows;
            if (cuts.vars == nullptr) return;
            //// (cut SD1 b: the chunk's C sums below go through give_a_small_operand, seed-free while the pass waits)
            //// (each cut-point's sum over the chunk's rows in the free scratch column 3, between the two
            //// slots the categories 1 and C + 1 write to, then into its adjoint once; cut OC2: in every chunk, the
            //// scratch having C + 2 rows by the choose)
            const double* d1 = op.scratch.col(1).data();
            const double* d2 = op.scratch.col(2).data();
            if (op.scratch.rows() >= C + 2) {
                  double* const by_cut = op.scratch.col(3).data();
                  std::fill(by_cut, by_cut + C + 2, 0.0);
                  if (is_one(y)) {
                        const int c = static_cast<int>(number_of(y));
                        by_cut[c] += column_t(d2, n).sum();
                        by_cut[c - 1] -= column_t(d1, n).sum();
                  } else {
                        const int* categories = y.integers + b;
                        for (long i = 0; i < n; i++) {
                              by_cut[categories[i]] += d2[i];
                              by_cut[categories[i] - 1] -= d1[i];
                        }
                  }
                  // for (long k = 0; k < C; k++) cuts.vars[k].vi_->adj_ += seed * by_cut[k + 1];
                  give_a_small_operand(op, 3, seed, by_cut + 1, C, 1L);
            } else {
                  //// (cut OC2: the scratch has C + 2 rows by the choose, so this is never met; a named error if it is,
                  ////  in place of the row-by-row adds of seed d, which mixed seed s_k into a pass waiting for the seed)
                  throw std::domain_error("auto-chunking: ordered_logistic_glm_lpmf's workspace has fewer rows than its "
                                          "cut-points + 2 for their sums by category");
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_ordered_logistic_glm_lpmf> : closing_ordered_logistic_glm_lpmf {};

struct closing_nico_ordered_logistic_glm_lpmf : closing_ordered_logistic_glm_lpmf {

      using numeric = ::nico::chunked_var::kernel_nico_ordered_logistic_glm_lpmf;
      template <typename Tag = void>
      static long choose(operation& op) {

            (void)closing_ordered_logistic_glm_lpmf::choose(op);
            op.scratch_columns = 6;
            op.forward_of_the_closing = &forward<Tag>;
            op.reverse_of_the_closing = &reverse<Tag>;
            //// (beta values followed by cut-points, the kernel's 2 C + 1 constants, padded cuts)
            return op.operands[2].rows
                   + (op.operands[3].rows < most_rows_of_a_chunk_of_any_length() ? 4 * op.operands[3].rows + 3 : 0);

      }
      static void prepare(operation& op) {

            const long K = op.operands[2].rows;
            if (op.small_values.size() <= K) return;
            const operand& cuts = op.operands[3];
            static constexpr const char* function = "nico_ordered_logistic_glm_lpmf";
            for (long k = 1; k < cuts.rows; k++) {
                  stan::math::check_greater(function, "Cut-points", at(cuts, k), at(cuts, k - 1));
            }
            if (cuts.rows > 0) {
                  if (cuts.rows > 1) {
                        stan::math::check_finite(function, "Final cut-point", at(cuts, cuts.rows - 1));
                  }
                  stan::math::check_finite(function, "First cut-point", at(cuts, 0));
            }
            double* const cuts_base = op.small_values.data() + K;
            for (long k = 0; k < cuts.rows; k++) cuts_base[k] = at(cuts, k);
            numeric::prepare(cuts_base, static_cast<int>(cuts.rows), cuts_base + cuts.rows);
            double* padded = cuts_base + 3 * cuts.rows + 1;
            padded[0] = -INFINITY;
            for (long k = 0; k < cuts.rows; k++) padded[k + 1] = cuts_base[k];
            padded[cuts.rows + 1] = INFINITY;

      }
      template <typename Tag = void>
      static double forward(operation& op,
                            const long b,
                            const long n) {

            static constexpr const char* function = "nico_ordered_logistic_glm_lpmf";
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& beta = op.operands[2];
            const operand& cuts = op.operands[3];
            const long K = beta.rows;
            const long C = cuts.rows;
            for (long k = 1; k < C; k++) {
                  stan::math::check_greater(function, "Cut-points", at(cuts, k), at(cuts, k - 1));
            }
            if (C > 0) {
                  if (C > 1) stan::math::check_finite(function, "Final cut-point", at(cuts, C - 1));
                  stan::math::check_finite(function, "First cut-point", at(cuts, 0));
            }
            const int* categories = is_one(y) ? nullptr : y.integers + b;
            const int category = is_one(y) ? static_cast<int>(number_of(y)) : 0;
            check_the_categories(function, y, b, n, C);
            if (C == 0 || (op.propto && !has_adjoints(x) && !has_adjoints(beta)
                            && !has_adjoints(cuts))) return 0.0;
            const bool connected = x.kind == held_operation || x.kind == held_clone
                || x.kind == cut_numbers_with_adjoints;
            const double* connected_values = connected ? column_of(op, 1, b, n, true) : nullptr;
            double* u = op.scratch.col(3).data();
            double* v = op.scratch.col(4).data();
            double* gap = op.scratch.col(5).data();
            const double* constants = op.small_values.size() <= K
                ? nullptr : op.small_values.data() + K + C;
            //// (the cut-points: prepare's copy of their values after beta's K slots, where it made one)
            const double* cut_values = constants == nullptr ? nullptr : op.small_values.data() + K;
            const double beta_of_the_connected_column = connected ? at(beta, 0) : 0.0;
            const bool dense_x = !connected && !has_adjoints(x) && x.leading != 0
                && x.numbers != nullptr && op.rows == nullptr && K >= 1
                && beta.kind != held_operation && beta.kind != held_clone;
            double* loc_buf = nullptr;
            if (dense_x && n > 0) {
                  for (long k = 0; k < K; k++) op.small_values.coeffRef(k) = at(beta, k);
                  loc_buf = op.scratch.col(0).data();
                  const double* packed_base = nullptr;
                  long packed_k_pad = 0L;
                  if (!stan_calls_chunking_only()) {
                        packed_base = nico_find_or_make_glm_packed_rm<Tag>(
                            x.numbers, op.R, K, x.leading, packed_k_pad);
                  }
                  if (packed_base != nullptr) {
                        ::nico::chunked_var::kernel_nico_glm_packed_rm<Tag>::matvec(
                            packed_base, b, n, K, packed_k_pad, op.small_values.data(), loc_buf);
                  } else {
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> loc_map(loc_buf, n);
                        const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X(
                            x.numbers + b, n, K, Eigen::OuterStride<>(x.leading));
                        loc_map.noalias() = X * op.small_values.head(K);
                  }
            }
            double location_sum = 0.0;
            //// (a connected predictor and a vector of categories: each row's two cut-points read by its category
            //// from the cut-points between -inf and +inf, no test of the category)
            const bool by_the_padded_cuts = connected && categories != nullptr && constants != nullptr;
            if (by_the_padded_cuts) {
                  const double* padded = constants + 2 * C + 1;
                  for (long i = 0; i < n; i++) {
                        const double location = connected_values[i] * beta_of_the_connected_column;
                        const int c = categories[i];
                        u[i] = location - padded[c - 1];
                        v[i] = location - padded[c];
                  }
                  location_sum = column_t(connected_values, n).sum() * beta_of_the_connected_column;
            }
            for (long i = 0; !by_the_padded_cuts && i < n; i++) {
                  double location = connected ? connected_values[i] * beta_of_the_connected_column
                                              : (loc_buf != nullptr ? loc_buf[i] : 0.0);
                  if (!connected && loc_buf == nullptr) {
                        for (long k = 0; k < beta.rows; k++) {
                              const long row = x.leading == 0 ? 0 : b + i;
                              location += at(x, row + k * (x.leading == 0 ? 1 : x.leading)) * at(beta, k);
                        }
                  }
                  const int c = categories == nullptr ? category : static_cast<int>(categories[i]);
                  const double lower = c == 1 ? -INFINITY
                                              : (cut_values == nullptr ? at(cuts, c - 2) : cut_values[c - 2]);
                  const double upper = c == C + 1 ? INFINITY
                                                  : (cut_values == nullptr ? at(cuts, c - 1) : cut_values[c - 1]);
                  u[i] = location - lower;
                  v[i] = location - upper;
                  if (constants == nullptr) gap[i] = lower - upper;
                  location_sum += location;
            }
            if (!std::isfinite(location_sum)) {
                  for (long k = 0; k < beta.rows; k++) {
                        stan::math::check_finite(function, "Weight vector", at(beta, k));
                        for (long i = 0; i < n; i++) {
                              const long row = x.leading == 0 ? 0 : b + i;
                              stan::math::check_finite(function, "Matrix of independent variables",
                                  connected ? connected_values[i]
                                            : at(x, row + k * (x.leading == 0 ? 1 : x.leading)));
                        }
                  }
            }
            return numeric::forward(u, v, gap, categories, constants, category,
                                    static_cast<int>(C), static_cast<int>(n),
                                    op.scratch.col(0).data(), op.scratch.col(1).data(), op.scratch.col(2).data());

      }
      template <typename Tag = void>
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const operand& x = op.operands[1];
            const operand& beta = op.operands[2];
            const operand& cuts = op.operands[3];
            const long K = beta.rows;
            const long C = cuts.rows;
            if (C == 0 || (op.propto && !has_adjoints(x) && !has_adjoints(beta) && !has_adjoints(cuts))) {
                  return;
            }
            const bool connected = x.kind == held_operation || x.kind == held_clone
                || x.kind == cut_numbers_with_adjoints;
            if (!connected && !has_adjoints(x) && x.leading != 0 && x.numbers != nullptr
                && op.rows == nullptr && !stan_calls_chunking_only() && has_adjoints(beta)
                && beta.kind != held_operation && beta.kind != held_clone) {
                  long packed_k_pad = 0L;
                  const double* const packed_base = nico_find_or_make_glm_packed_rm<Tag>(
                      x.numbers, op.R, K, x.leading, packed_k_pad);
                  if (packed_base != nullptr) {
                        ::nico::chunked_var::kernel_nico_glm_packed_rm<Tag>::rmatvec(
                            packed_base, b, n, K, packed_k_pad, op.scratch.col(0).data(),
                            op.small_adjoints.data(), true);
                        give_beta_adjoints(op, K, seed);
                        give_cuts_adjoints(op, b, n, seed);
                        return;
                  }
            }
            closing_ordered_logistic_glm_lpmf::reverse(op, b, n, seed);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_ordered_logistic_glm_lpmf> : closing_nico_ordered_logistic_glm_lpmf {};

////
//// ---- NicoSIMD's row sums: its kernel's chunk(in, d, n, settings, work) on the rows of the chunk ------------------
////
//// (scratch column j: the derivatives of the chunk's terms by operand j, written by the forward, given by the reverse
//// of the same chunk; column count + j: a one-value operand j as a column; the kernel's work after them; its settings,
//// and what its nico_ function adds beside the kernel's terms, from row_sum_of_NicoSIMD<K>)
template <typename K>
struct row_sum_of_NicoSIMD;

template <typename K, int count>
struct kernel_of_a_row_sum_of_NicoSIMD {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != count) return false;
            for (int j = 0; j < n; j++) {
                  if (!((is_cut(o[j]) && o[j].cols == 1) || is_one(o[j]))) return false;
            }
            return true;

      }
      static long choose(operation& op) {

            op.scratch_columns = std::max(3, 2 * count + K::n_work);
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const double* in[count];
            double* d[count];
            for (int j = 0; j < count; j++) {
                  const operand& o = op.operands[j];
                  if (is_one(o)) {
                        double* c = op.scratch.col(count + j).data();
                        const double v = number_of(o);
                        for (long i = 0; i < n; i++) c[i] = v;
                        in[j] = c;
                  } else {
                        in[j] = column_of(op, j, b, n, true);
                  }
                  d[j] = has_adjoints(o) ? op.scratch.col(j).data() : nullptr;
            }
            typename K::settings s;
            row_sum_of_NicoSIMD<K>::settings_of(op, s);
            return K::chunk(in, d, static_cast<int>(n), s, op.scratch.col(2 * count).data())
                   + row_sum_of_NicoSIMD<K>::beside_the_terms(op, n);

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            for (int j = 0; j < count; j++) {
                  if (!adjoints_go_to(op, j)) continue;
                  Eigen::Map<Eigen::Array<double, -1, 1>> g(op.scratch.col(j).data(), n);
                  if (seed != 1.0) g *= seed;
                  add_into_the_operand(op, j, b, n, g);
            }

      }

};

//// (nico_normal_lpdf: log(sigma) per row when propto is false or sigma is a parameter, NEG_LOG_SQRT_TWO_PI per row
//// when propto is false, as fused_normal_log_density)
template <>
struct row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_normal_lpdf> {

      template <typename S>
      static void settings_of(const operation& op,
                              S& s) {

            s.include_log_sigma = !op.propto || adjoints_go_to(op, 2);

      }
      static double beside_the_terms(const operation& op,
                                     const long n) {

            return op.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(n);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_normal_lpdf>
    : kernel_of_a_row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_normal_lpdf, 3> {};

//// (nico_normal_log_scale_lpdf: log_scale per row when propto is false or log_scale is a parameter,
//// NEG_LOG_SQRT_TWO_PI per row when propto is false, as the fused normal with a log scale)
template <>
struct row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_normal_log_scale_lpdf> {

      template <typename S>
      static void settings_of(const operation& op,
                              S& s) {

            s.include_log_sigma = !op.propto || adjoints_go_to(op, 2);

      }
      static double beside_the_terms(const operation& op,
                                     const long n) {

            return op.propto ? 0.0 : stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(n);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_normal_log_scale_lpdf>
    : kernel_of_a_row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_normal_log_scale_lpdf, 3> {};

template <>
struct row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_beta_lpdf> {

      template <typename S>
      static void settings_of(const operation& op,
                              S& s) {

            const bool y_var = adjoints_go_to(op, 0);
            const bool a_var = adjoints_go_to(op, 1);
            const bool b_var = adjoints_go_to(op, 2);
            s.include_lgamma_a = !op.propto || a_var;
            s.include_lgamma_b = !op.propto || b_var;
            s.include_log_y = !op.propto || y_var || a_var;
            s.include_log1m_y = !op.propto || y_var || b_var;
            s.include_lgamma_a_plus_b = !op.propto || a_var || b_var;

      }
      static double beside_the_terms(const operation&,
                                     const long) {

            return 0.0;

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_beta_lpdf>
    : kernel_of_a_row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_beta_lpdf, 3> {};

////
//// ---- NicoSIMD's row maps: each row of a column of the result from the same rows of the columns it reads, its
//// kernel's values on the rows of the chunk ---------------------------------------------------------------------
////
//// (operands: column, value, ..., column, value, then the mean and f's switch, one number each; forward: K's
//// values into the operation's values; reverse: K's derivative w of the adjoints into the first column of the
//// scratch, then w times value j into column j, the sum of w times column j into value j, the sum of w into the
//// mean)
template <typename K>
struct kernel_of_a_row_map_of_NicoSIMD {

      static int terms_of(const operation& op) {

            return (op.n_operands - 2) / 2;

      }
      static bool exponentiates(const operation& op) {

            return number_of(op.operands[op.n_operands - 1]) != 0.0;

      }
      static void forward(operation& op,
                          const long b,
                          const long n) {

            const int terms = terms_of(op);
            const double* columns[max_operands / 2];
            double coefficients[max_operands / 2];
            for (int j = 0; j < terms; j++) {
                  columns[j] = column_of(op, 2 * j, b, n, true);
                  coefficients[j] = number_of(op.operands[2 * j + 1]);
            }
            K::values(columns, coefficients, terms, number_of(op.operands[2 * terms]), exponentiates(op),
                      static_cast<int>(n), op.values.data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n) {

            const int terms = terms_of(op);
            double* const w = op.scratch.col(0).data();
            K::derivative(op.values.data(), op.adjoints.data(), exponentiates(op), static_cast<int>(n), w);
            const column_t g(w, n);
            for (int j = 0; j < terms; j++) {
                  if (adjoints_go_to(op, 2 * j)) {
                        add_into_the_operand(op, 2 * j, b, n, g * number_of(op.operands[2 * j + 1]));
                  }
                  if (adjoints_go_to(op, 2 * j + 1)) {
                        const column_t x(column_of(op, 2 * j, b, n, false), n);
                        add_into_the_operand(op, 2 * j + 1, b, n, g * x);
                  }
            }
            if (adjoints_go_to(op, 2 * terms)) add_into_the_operand(op, 2 * terms, b, n, g);

      }

};

////
//// ---- Stan's Weibull lpdf and lccdf: (y / sigma)^alpha as exp(alpha z), z = log(y) - log(sigma) ------------
////
//// (scalar std::log and std::exp per row, in place of Stan's pow, log(y), log(sigma) and
//// inv(sigma); one value given n times: its one log. Stan's checks are made where one could refuse: alpha
//// outside its range, or a log that is not finite, i.e. y or sigma outside theirs; the scratch: w in column 0,
//// z in column 1)
struct closing_weibull {

      template <typename V>
      static auto log_of(const V& v) {

            //// (cut WL1 / EX1: stock's log of a container is Eigen's own .log(); of one number, std::log)
            if constexpr (std::is_same<V, one_t>::value) {
                  return Eigen::Array<double, -1, 1>::Constant(v.rows(), std::log(v.functor()()));
            } else {
                  return v.log();
            }

      }
      template <typename A>
      static bool shape_may_be_refused(const A& alpha) {

            if constexpr (std::is_same<A, one_t>::value) {
                  const double a = alpha.functor()();
                  return !(a > 0.0 && std::isfinite(a));
            } else {
                  return may_hold_a_value_not_positive(alpha) || may_hold_a_value_not_finite(alpha);
            }

      }
      template <typename Y, typename A, typename S>
      static void checks(const operation& op,
                         const bool is_lccdf,
                         const Y& y,
                         const A& alpha,
                         const S& sigma) {

            const char* function = is_lccdf ? "weibull_lccdf" : "weibull_lpdf";
            check_once_or_each(op, 0, y, [&](const auto& v) {
                  if (is_lccdf) stan::math::check_nonnegative(function, "Random variable", v);
                  else stan::math::check_finite(function, "Random variable", v);
            });
            check_once_or_each(op, 1, alpha, [&](const auto& v) {
                  stan::math::check_positive_finite(function, "Shape parameter", v);
            });
            check_once_or_each(op, 2, sigma, [&](const auto& v) {
                  stan::math::check_positive_finite(function, "Scale parameter", v);
            });

      }

};

//// (logp = -sum(w) + log(alpha) + (alpha - 1) log(y) - alpha log(sigma), each term when Stan includes it; a
//// negative y gives Stan's LOG_ZERO and no partials (w's first row NaN for the reverse); partials
//// (alpha (1 - w) - 1) / y, 1 / alpha + (1 - w) z and alpha (w - 1) / sigma, as Stan writes them)
struct closing_weibull_lpdf : closing_weibull {

      template <typename Y, typename A, typename S>
      static double value(operation& op,
                          const long n,
                          const Y& y,
                          const A& alpha,
                          const S& sigma) {

            //// (cut PL2 b: a loop's consumer's state is this chunk's own)
            if (op.its_checks_are_a_loops_rows) op.log_zero_of_stocks_call = 0;
            if (shape_may_be_refused(alpha)) checks(op, false, y, alpha, sigma);
            values_t w(op.scratch.col(0).data(), n);
            values_t z(op.scratch.col(1).data(), n);
            //// (log(y) in w and log(sigma) in z, their sums, then z = log(y) - log(sigma) and w = exp(alpha z))
            w = log_of(y);
            z = log_of(sigma);
            const double sum_of_log_y = w.sum();
            const double sum_of_log_sigma = z.sum();
            if (!std::isfinite(sum_of_log_y) || !std::isfinite(sum_of_log_sigma)) {
                  checks(op, false, y, alpha, sigma);
                  bool negative = false;
                  if constexpr (std::is_same<Y, one_t>::value) negative = y.functor()() < 0.0;
                  else negative = (y < 0.0).any();
                  if (negative) {
                        //// (cut PL2: one stock call, stock :73-75: the whole call is LOG_ZERO with no partials)
                        if (!op.its_checks_are_a_loops_rows) {
                              op.log_zero_of_stocks_call = 1;
                              return stan::math::LOG_ZERO;
                        }
                        //// (cut PL2 b: a loop's consumer, stock's call a row: a row with y < 0 is LOG_ZERO with no
                        ////  partials, every other row stock's own; its log y put to 0 here and its pow below, and
                        ////  LOG_ZERO added once to the rows' sum. One y: every row met it)
                        op.log_zero_of_stocks_call = 2;
                        if constexpr (std::is_same<Y, one_t>::value) {
                              return stan::math::LOG_ZERO;
                        } else {
                              w = (y < 0.0).select(0.0, w);
                        }
                  }
            }
            //// (cut WL1: stock's prim weibull_lpdf, prim/prob/weibull_lpdf.hpp :76-117, line for line: w =
            ////  pow(y * inv_sigma, alpha) an element by std::pow; logp = -sum(w); += sum(log(alpha)) N / size(alpha);
            ////  += sum((alpha - 1) log_y) N / max_size(alpha, y); -= sum(alpha log_sigma) N / max_size(alpha, sigma);
            ////  the chunk's n for N, a size n for a column and 1 for one number; log_y - log_sigma kept for the reverse)
            (void)sum_of_log_y;
            (void)sum_of_log_sigma;
            const bool shape_has_adjoints = adjoints_go_to(op, 1);
            constexpr bool alpha_one = std::is_same<A, one_t>::value;
            const double size_of_alpha = alpha_one ? 1.0 : static_cast<double>(n);
            const double size_of_alpha_and_y = (alpha_one && std::is_same<Y, one_t>::value) ? 1.0 : static_cast<double>(n);
            const double size_of_alpha_and_sigma
                = (alpha_one && std::is_same<S, one_t>::value) ? 1.0 : static_cast<double>(n);
            //// (cut SZ1 c, Catch B: each term's sum made only under its own include test, stock's include_summand, and
            ////  not when it is a size-1 term made once by value_made_once from the one numbers)
            const bool made_once = op.its_value_is_made_once;
            const bool term_of_alpha = !op.propto || shape_has_adjoints;
            const bool term_of_y = !op.propto || adjoints_go_to(op, 0) || shape_has_adjoints;
            const bool term_of_sigma = !op.propto || shape_has_adjoints || adjoints_go_to(op, 2);
            double sum_of_log_alpha = 0.0;
            if (term_of_alpha && !(made_once && size_of_alpha == 1.0)) {
                  if constexpr (alpha_one) {
                        sum_of_log_alpha = std::log(alpha.functor()());
                  } else {
                        sum_of_log_alpha = alpha.log().sum();
                  }
            }
            double sum_of_alpha_m1_log_y = 0.0;
            if (term_of_y && !(made_once && size_of_alpha_and_y == 1.0)) {
                  sum_of_alpha_m1_log_y = size_of_alpha_and_y == 1.0 ? ((alpha - 1.0) * w).coeff(0) : ((alpha - 1.0) * w).sum();
            }
            double sum_of_alpha_log_sigma = 0.0;
            if (term_of_sigma && !(made_once && size_of_alpha_and_sigma == 1.0)) {
                  sum_of_alpha_log_sigma = size_of_alpha_and_sigma == 1.0 ? (alpha * z).coeff(0) : (alpha * z).sum();
            }
            z = w - z;
            w = (y * inverse_of(sigma)).binaryExpr(alpha, [](const double u, const double a) { return std::pow(u, a); });
            //// (cut PL2 b: the met rows' pow put to 0, so no NaN of pow(y < 0, alpha) is in the rows' sum)
            const bool by_row = op.log_zero_of_stocks_call == 2;
            if constexpr (!std::is_same<Y, one_t>::value) {
                  if (by_row) w = (y < 0.0).select(0.0, w);
            }
            double logp = -w.sum();
            //// (cut SZ1 c: under the flag, stock's three size terms are made once by value_made_once; a column term's
            ////  sum over all N is carried chunk by chunk, a size-1 term's from its one numbers there. Else, a loop's
            ////  consumer, the chunk's own terms as before)
            if (made_once) {
                  carry_the_sums_of_the_closing(op, size_of_alpha == 1.0 ? 0.0 : sum_of_log_alpha,
                                                size_of_alpha_and_y == 1.0 ? 0.0 : sum_of_alpha_m1_log_y,
                                                size_of_alpha_and_sigma == 1.0 ? 0.0 : sum_of_alpha_log_sigma);
                  return logp;
            }
            if (term_of_alpha) logp += sum_of_log_alpha * n / size_of_alpha;
            if (term_of_y) logp += sum_of_alpha_m1_log_y * n / size_of_alpha_and_y;
            if (term_of_sigma) logp -= sum_of_alpha_log_sigma * n / size_of_alpha_and_sigma;
            if (by_row) logp += stan::math::LOG_ZERO;
            return logp;

      }
      //// (cut PL2: stock's LOG_ZERO return read before the chunks, after stock's propto return (prim :67-69): 1 when a
      ////  y is < 0, 0 when none, -1 when y is held)
      static int meets_the_whole_call_return(const operation& op) {

            if (op.propto && !adjoints_go_to(op, 0) && !adjoints_go_to(op, 1) && !adjoints_go_to(op, 2)) return 0;
            const operand& y = op.operands[0];
            if (!its_values_are_there_before_the_chunks(y)) return -1;
            for (long i = 0; i < op.R; i++) {
                  if (element_before_the_chunks(y, i) < 0.0) return 1;
            }
            return 0;

      }
      //// (cut SZ1 c: stock weibull_lpdf :86-97 after the chunks' -sum(w), in its order: + (sum(log(alpha)) N) /
      ////  size(alpha); + (sum((alpha - 1) log_y) N) / max_size(alpha, y); - (sum(alpha log_sigma) N) /
      ////  max_size(alpha, sigma); each S carried over all N, or for a size 1 made from the one numbers)
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            //// (cut PL2, Catch A: a call that met stock's LOG_ZERO return is LOG_ZERO itself, nothing added)
            if (op.log_zero_of_stocks_call == 1) return stan::math::LOG_ZERO;
            const double N = static_cast<double>(op.R);
            const double* const carried = carried_sums_of_the_closing(op);
            const bool alpha_one = is_one(op.operands[1]);
            const bool alpha_and_y_one = alpha_one && is_one(op.operands[0]);
            const bool alpha_and_sigma_one = alpha_one && is_one(op.operands[2]);
            const bool shape_has_adjoints = adjoints_go_to(op, 1);
            double logp = sum_of_the_chunks;
            if (op.propto == false || shape_has_adjoints) {
                  const double S = alpha_one ? std::log(number_of(op.operands[1])) : (carried != nullptr ? carried[0] : 0.0);
                  logp += (S * N) / (alpha_one ? 1.0 : N);
            }
            if (op.propto == false || adjoints_go_to(op, 0) || shape_has_adjoints) {
                  const double S = alpha_and_y_one
                      ? (number_of(op.operands[1]) - 1.0) * std::log(number_of(op.operands[0]))
                      : (carried != nullptr ? carried[1] : 0.0);
                  logp += (S * N) / (alpha_and_y_one ? 1.0 : N);
            }
            if (op.propto == false || shape_has_adjoints || adjoints_go_to(op, 2)) {
                  const double S = alpha_and_sigma_one
                      ? number_of(op.operands[1]) * std::log(number_of(op.operands[2]))
                      : (carried != nullptr ? carried[2] : 0.0);
                  logp -= (S * N) / (alpha_and_sigma_one ? 1.0 : N);
            }
            return logp;

      }
      template <typename Y, typename A, typename S>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const Y& y,
                           const A& alpha,
                           const S& sigma) {

            //// (cut WL1: stock's partials, :103-115: (alpha (1 - w) - 1.0) / y; inv(alpha) + (1.0 - w) (log_y -
            ////  log_sigma); alpha inv_sigma (w - 1.0))
            const column_t w(op.scratch.col(0).data(), n);
            const column_t z(op.scratch.col(1).data(), n);
            //// (cut PL2: a call that met stock's LOG_ZERO return gives no partials; a loop chunk whose rows met it gives
            ////  0 on the rows with y < 0, stock's partials on the rest; one y, every row met it)
            if (op.log_zero_of_stocks_call == 1) return;
            if (op.log_zero_of_stocks_call == 2) {
                  if constexpr (!std::is_same<Y, one_t>::value) {
                        const auto met = (y < 0.0);
                        give(op, 0, b, n, seed, met.select(0.0, (alpha * (1.0 - w) - 1.0) / y));
                        give(op, 1, b, n, seed, met.select(0.0, inverse_of(alpha) + (1.0 - w) * z));
                        give(op, 2, b, n, seed, met.select(0.0, alpha * inverse_of(sigma) * (w - 1.0)));
                  }
                  return;
            }
            give(op, 0, b, n, seed, (alpha * (1.0 - w) - 1.0) / y);
            give(op, 1, b, n, seed, inverse_of(alpha) + (1.0 - w) * z);
            give(op, 2, b, n, seed, alpha * inverse_of(sigma) * (w - 1.0));

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_weibull_lpdf> : kernel_of_a_closing<closing_weibull_lpdf, 3> {};

//// (log S = -sum(w), z = log(y / sigma) (a one-value sigma: log(y) - log(sigma)); partials -alpha w / y, -z w
//// and alpha w / sigma, as Stan writes them; Stan's checks when alpha may be refused or a z is not finite)
struct closing_weibull_lccdf : closing_weibull {

      template <typename Y, typename A, typename S>
      static double value(operation& op,
                          const long n,
                          const Y& y,
                          const A& alpha,
                          const S& sigma) {

            if (shape_may_be_refused(alpha)) checks(op, true, y, alpha, sigma);
            //// (cut WL1: stock's prim weibull_lccdf, prim/prob/weibull_lccdf.hpp :67-81: pow_n = pow(y / sigma, alpha)
            ////  an element by std::pow, ccdf_log = -sum(pow_n); log(y / sigma) kept for alpha's partial, Eigen's own
            ////  .log() on a column, std::log on one number)
            values_t w(op.scratch.col(0).data(), n);
            values_t z(op.scratch.col(1).data(), n);
            if constexpr (std::is_same<Y, one_t>::value && std::is_same<S, one_t>::value) {
                  z.setConstant(std::log(y.functor()() / sigma.functor()()));
            } else {
                  z = (y / sigma).log();
            }
            if (!std::isfinite(z.sum())) checks(op, true, y, alpha, sigma);
            w = (y / sigma).binaryExpr(alpha, [](const double u, const double a) { return std::pow(u, a); });
            return -w.sum();

      }
      template <typename Y, typename A, typename S>
      static void adjoints(operation& op,
                           const long b,
                           const long n,
                           const double seed,
                           const Y& y,
                           const A& alpha,
                           const S& sigma) {

            //// (cut WL1: stock's partials, :72-80: -alpha / y pow_n; -log(y / sigma) pow_n; alpha / sigma pow_n)
            const column_t w(op.scratch.col(0).data(), n);
            const column_t z(op.scratch.col(1).data(), n);
            give(op, 0, b, n, seed, (-alpha / y) * w);
            give(op, 1, b, n, seed, (-z) * w);
            give(op, 2, b, n, seed, (alpha / sigma) * w);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_weibull_lccdf> : kernel_of_a_closing<closing_weibull_lccdf, 3> {};

////
//// ---- Self-contained L2-tiled auto-fused Student-t and Weibull GLMs (no NicoSIMD dependency) -------------
////
struct closing_student_t_glm {

      struct glm_state {
            long ready_b;
            double deriv_sum;
      };
      static_assert(sizeof(glm_state) <= sizeof(operation::call_object),
                    "student_t_glm state fits in call_object");
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 6) return false;
            if (!(is_one(o[0]) || (o[0].numbers != nullptr && o[0].cols == 1))) return false;
            if (o[1].kind != cut_numbers || o[1].numbers == nullptr || o[1].leading == 0
                || o[1].cols < 1) {
                  return false;
            }
            if (!(is_one(o[2]) || o[2].cols == 1)) return false;
            if (is_one(o[3]) || (o[3].kind != small_vars && o[3].kind != small_numbers)
                || o[3].cols != 1 || o[3].stride != 1 || o[3].rows != o[1].cols) {
                  return false;
            }
            return is_one(o[4]) && is_one(o[5]);

      }
      //// (cut ST2: stock student_t_lpdf's size terms (:107-117), made once over all N after the chunks' sum of
      ////  -sum((half_nu + 0.5) log1p_val), in stock's order; a one-number nu's and sigma's terms (c N) / 1, as stock's
      ////  sum over a size-1 operand)
      static double value_made_once(const operation& op,
                                    const double sum_of_the_chunks) {

            const long K = op.operands[1].cols;
            const double N = static_cast<double>(op.R);
            double logp = sum_of_the_chunks;
            if (op.propto == false) logp -= stan::math::LOG_SQRT_PI * N;
            if (op.propto == false || adjoints_go_to(op, 4)) logp += op.small_values.coeff(K) * N;
            if (op.propto == false || adjoints_go_to(op, 5)) logp -= op.small_values.coeff(K + 2) * N;
            return logp;

      }
      static long choose(operation& op) {

            op.scratch_columns = 3;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            //// (cut ST2: stock's size terms made once after the last chunk)
            op.value_made_once_of_the_closing = &value_made_once;
            glm_state* const fused = reinterpret_cast<glm_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            return op.operands[1].cols + 4;

      }
      static void prepare(operation& op) {

            const operand& beta = op.operands[3];
            const long K = op.operands[1].cols;
            for (long k = 0; k < K; k++) {
                  op.small_values.coeffRef(k)
                      = beta.vars != nullptr ? beta.vars[k].vi_->val_ : beta.numbers[k];
            }
            const double v = number_of(op.operands[4]);
            const double s = number_of(op.operands[5]);
            op.small_values.coeffRef(K) = 0.0;
            op.small_values.coeffRef(K + 1) = 0.0;
            op.small_values.coeffRef(K + 2) = 0.0;
            if (v > 0.0 && std::isfinite(v)) {
                  op.small_values.coeffRef(K) = stan::math::lgamma(0.5 * v + 0.5)
                      - stan::math::lgamma(0.5 * v) - 0.5 * std::log(v);
                  if (adjoints_go_to(op, 4)) {
                        op.small_values.coeffRef(K + 1)
                            = stan::math::digamma(0.5 * v + 0.5) - stan::math::digamma(0.5 * v);
                  }
            }
            if (s > 0.0 && std::isfinite(s)) {
                  op.small_values.coeffRef(K + 2) = std::log(s);
            }

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            static constexpr const char* function = "student_t_lpdf";
            glm_state* const fused = reinterpret_cast<glm_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const long K = x.cols;
            const double v = number_of(op.operands[4]);
            const double s = number_of(op.operands[5]);
            const double* const y_full = is_one(y) ? nullptr : column_of(op, 0, b, n, true);
            const double* const a_full = is_one(alpha) ? nullptr : column_of(op, 2, b, n, true);
            for (long k = 0; k < K; k++) {
                  op.small_values.coeffRef(k)
                      = beta.vars != nullptr ? beta.vars[k].vi_->val_ : beta.numbers[k];
            }
            //// (cut MF1 (v) part 3: stock student_t_lpdf's checks (:82-85) in its order, through check_in_stocks_order
            ////  with explicit ordinals: y not_nan 0 and nu 1 here, on the chunk's whole column, before the tiles; mu,
            ////  2, in each tile when its sums are not finite (the predictor's weights, intercept and theta); sigma, 3,
            ////  after the tiles, so a tile's mu failure is kept before it, as stock's mu check runs before sigma's)
            const bool the_scales_fail = (s > 0.0 && std::isfinite(s)) == false;
            if ((v > 0.0 && std::isfinite(v)) == false || the_scales_fail) {
                  op.check_ordinal_of_the_chunk = 0;
                  check_in_stocks_order(op, y_full != nullptr, [&]() {
                        if (y_full == nullptr) stan::math::check_not_nan(function, "Random variable", number_of(y));
                        else stan::math::check_not_nan(function, "Random variable", column_t(y_full, n));
                  });
                  op.check_ordinal_of_the_chunk = 1;
                  check_in_stocks_order(op, false, [&]() {
                        stan::math::check_positive_finite(function, "Degrees of freedom parameter", v);
                  });
            }
            const double inv_s = 1.0 / s;
            const double inv_v = 1.0 / v;
            const double factor = (v + 1.0) * inv_s * inv_s * inv_v;
            const bool save_adjoints = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
            const bool need_beta_adj = save_adjoints && has_adjoints(beta);
            const bool stack_tile_only = !save_adjoints || is_one(alpha) || !adjoints_go_to(op, 2);
            const bool sum_scalar_alpha = save_adjoints && is_one(alpha) && adjoints_go_to(op, 2);
            const bool need_d = save_adjoints && (need_beta_adj || sum_scalar_alpha || !stack_tile_only);
            //// (cut SS3: the tile's rows from the one calculator, SS1's form: the bytes of one row of the tile's work, its
            ////  x row and its theta and derivative numbers, in place of a min / max of numbers of our own)
            const long tile_rows = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(n, 8L * (K + 2L));
            double* const theta_stack = op.scratch.col(1).data();
            if (need_beta_adj) op.small_adjoints.head(K).setZero();
            //// (cut ST2: the chunk's sums of stock's terms, and stock's digamma(half_nu + 0.5) - digamma(half_nu), made
            ////  once with the closing's prepare in small_values (K + 1))
            double sum_of_the_value_terms = 0.0;
            double sum_of_the_partials_of_nu = 0.0;
            double sum_of_the_partials_of_sigma = 0.0;
            const double difference_of_the_digammas = op.small_values.coeff(K + 1);
            double alpha_deriv_sum = 0.0;
            //// (cut MF1 (v) part 3: whether a tile's checks failed, its tag caught per tile and passed on after the loop)
            bool a_tile_failed_its_checks = false;
            for (long sub = 0; sub < n; sub += tile_rows) {
                  const long sub_n = std::min(tile_rows, n - sub);
                  double* const d_ptr = stack_tile_only ? op.scratch.col(0).data() : (op.scratch.col(0).data() + sub);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_sub(theta_stack, sub_n);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X_sub(
                      x.numbers + b + sub, sub_n, K, Eigen::OuterStride<>(x.leading));
                  theta_sub.noalias() = X_sub * op.small_values.head(K);
                  const double* const out_sub = y_full == nullptr ? nullptr : (y_full + sub);
                  const double* const int_sub = a_full == nullptr ? nullptr : (a_full + sub);
                  if (int_sub == nullptr) theta_sub.array() += number_of(alpha);
                  else theta_sub.array() += column_t(int_sub, sub_n);
                  const column_t theta_col(theta_stack, sub_n);
                  //// (cut ST2: each observation in stock's exact expressions, terms_of_each_observation)
                  double tile_value_terms = 0.0;
                  double tile_partials_of_nu = 0.0;
                  double tile_partials_of_sigma = 0.0;
                  if (out_sub == nullptr) {
                        const one_t y_one = Eigen::Array<double, -1, 1>::Constant(sub_n, number_of(y));
                        closing_student_t_lpdf::terms_of_each_observation(y_one, theta_col, sub_n, v, s,
                                                                          difference_of_the_digammas, d_ptr,
                                                                          tile_value_terms, tile_partials_of_nu,
                                                                          tile_partials_of_sigma);
                  } else {
                        const column_t y_col(out_sub, sub_n);
                        closing_student_t_lpdf::terms_of_each_observation(y_col, theta_col, sub_n, v, s,
                                                                          difference_of_the_digammas, d_ptr,
                                                                          tile_value_terms, tile_partials_of_nu,
                                                                          tile_partials_of_sigma);
                  }
                  if (!std::isfinite(tile_value_terms)) {
                        //// (cut MF1 (v) part 3: stock's y (0) and mu (2) checks at the tile's own rows, the tag caught
                        ////  here so every later tile's checks still run)
                        const the_checks_read_the_rows_from rows_of_the_tile(op, sub);
                        try {
                              op.check_ordinal_of_the_chunk = 0;
                              check_in_stocks_order(op, out_sub != nullptr, [&]() {
                                    if (out_sub == nullptr) {
                                          stan::math::check_not_nan(function, "Random variable", number_of(y));
                                    } else {
                                          stan::math::check_not_nan(function, "Random variable", column_t(out_sub, sub_n));
                                    }
                              });
                              //// (cut MF1 (v) part 3, condition (a): stock sees one vector mu, so its one check on the
                              ////  tile's mu, theta = x beta + alpha, gives stock's text at mu's own element)
                              op.check_ordinal_of_the_chunk = 2;
                              check_in_stocks_order(op, true, [&]() {
                                    stan::math::check_finite(function, "Location parameter", theta_col);
                              });
                        } catch (const the_chunk_has_a_failed_check&) {
                              a_tile_failed_its_checks = true;
                        }
                  }
                  //// (cut ST2: the chunk's sums of the tiles' stock terms; d is stock's mu partial, never scaled after)
                  sum_of_the_value_terms += tile_value_terms;
                  sum_of_the_partials_of_nu += tile_partials_of_nu;
                  sum_of_the_partials_of_sigma += tile_partials_of_sigma;
                  if (need_d) {
                        values_t d_arr(d_ptr, sub_n);
                        if (sum_scalar_alpha) alpha_deriv_sum += d_arr.sum();
                        if (need_beta_adj) {
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d_vec(d_ptr, sub_n);
                              op.small_adjoints.head(K).noalias() += X_sub.transpose() * d_vec;
                        }
                  }
            }
            //// (cut MF1 (v) part 3: sigma's check, 3, after every tile's mu check; then a failed tile ends the chunk)
            if (the_scales_fail) {
                  try {
                        op.check_ordinal_of_the_chunk = 3;
                        check_in_stocks_order(op, false, [&]() {
                              stan::math::check_positive_finite(function, "Scale parameter", s);
                        });
                  } catch (const the_chunk_has_a_failed_check&) {
                        a_tile_failed_its_checks = true;
                  }
            }
            if (a_tile_failed_its_checks) throw the_chunk_has_a_failed_check{};
            //// (cut ST2: the chunk's sums of nu's and sigma's partials, seed-free, for the reverse)
            op.small_adjoints.coeffRef(K) = sum_of_the_partials_of_nu;
            op.small_adjoints.coeffRef(K + 1) = sum_of_the_partials_of_sigma;
            if (save_adjoints) fused->ready_b = stack_tile_only ? (b + 1) : -(b + 2);
            fused->deriv_sum = alpha_deriv_sum;
            //// (cut ST1: stock's -sum((half_nu + 0.5) log1p_val), each row's product summed; the size terms made once
            ////  after the last chunk by value_made_once, in stock's order, and here only where the value is not made
            ////  once, a loop's consumer, whose rows are stock's calls one by one)
            double logp = -sum_of_the_value_terms;
            if (op.its_value_is_made_once == false) {
                  if (op.propto == false) logp -= stan::math::LOG_SQRT_PI * n;
                  if (op.propto == false || adjoints_go_to(op, 4)) logp += op.small_values.coeff(K) * n;
                  if (op.propto == false || adjoints_go_to(op, 5)) logp -= op.small_values.coeff(K + 2) * n;
            }
            return logp;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const long K = x.cols;
            glm_state* const fused = reinterpret_cast<glm_state*>(op.call_object);
            const long ready = fused->ready_b;
            fused->ready_b = -1;
            if (ready == -(b + 2)) {
                  give(op, 2, b, n, seed, column_t(op.scratch.col(0).data(), n));
            } else if (is_one(alpha) && adjoints_go_to(op, 2)) {
                  give(op, 2, 0, 1, seed, column_t(&fused->deriv_sum, 1));
            }
            //// (cut ST2 / SD1 b: beta's K sums x^T d, nu's and sigma's chunk sums of stock's own partials, each through
            ////  SD1's give, seed-free while the pass waits for the seed; stock's broadcast sums nu's and sigma's terms
            ////  over the observations, and takes adj times each sum once)
            if (has_adjoints(beta) && (beta.vars != nullptr || beta.adjoints != nullptr)) {
                  give_a_small_operand(op, 3, seed, op.small_adjoints.data(), K, 1L);
            }
            if (adjoints_go_to(op, 4)) give_a_one_number(op, 4, seed, op.small_adjoints.coeff(K));
            if (adjoints_go_to(op, 5)) give_a_one_number(op, 5, seed, op.small_adjoints.coeff(K + 1));

      }

};

template <bool is_lccdf>
struct closing_weibull_glm {

      struct glm_state {
            long ready_b;
            double deriv_sum;
      };
      static_assert(sizeof(glm_state) <= sizeof(operation::call_object),
                    "weibull_glm state fits in call_object");
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 6) return false;
            if (!(is_one(o[0]) || (o[0].numbers != nullptr && o[0].cols == 1))) return false;
            if (o[1].kind != cut_numbers || o[1].numbers == nullptr || o[1].leading == 0
                || o[1].cols < 1) {
                  return false;
            }
            if (!(is_one(o[2]) || o[2].cols == 1)) return false;
            if (is_one(o[3]) || (o[3].kind != small_vars && o[3].kind != small_numbers)
                || o[3].cols != 1 || o[3].stride != 1 || o[3].rows != o[1].cols) {
                  return false;
            }
            return is_one(o[4]);

      }
      static long choose(operation& op) {

            op.scratch_columns = 4;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            glm_state* const fused = reinterpret_cast<glm_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            return op.operands[1].cols + 2;

      }
      static void prepare(operation& op) {

            const operand& beta = op.operands[3];
            const long K = op.operands[1].cols;
            for (long k = 0; k < K; k++) {
                  op.small_values.coeffRef(k)
                      = beta.vars != nullptr ? beta.vars[k].vi_->val_ : beta.numbers[k];
            }
            const double sh = number_of(op.operands[4]);
            op.small_values.coeffRef(K) = (sh > 0.0 && std::isfinite(sh)) ? std::log(sh) : 0.0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            static constexpr const char* function = is_lccdf ? "weibull_lccdf" : "weibull_lpdf";
            glm_state* const fused = reinterpret_cast<glm_state*>(op.call_object);
            fused->ready_b = -1;
            fused->deriv_sum = 0.0;
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const long K = x.cols;
            const double sh = number_of(op.operands[4]);
            const double* const y_full = is_one(y) ? nullptr : column_of(op, 0, b, n, true);
            const double* const a_full = is_one(alpha) ? nullptr : column_of(op, 2, b, n, true);
            for (long k = 0; k < K; k++) {
                  op.small_values.coeffRef(k)
                      = beta.vars != nullptr ? beta.vars[k].vi_->val_ : beta.numbers[k];
            }
            if (!(sh > 0.0 && std::isfinite(sh))) {
                  if (y_full == nullptr) {
                        if constexpr (is_lccdf) {
                              stan::math::check_nonnegative(
                                  function, "Random variable", number_of(y));
                        } else {
                              stan::math::check_finite(function, "Random variable", number_of(y));
                        }
                  } else {
                        if constexpr (is_lccdf) {
                              stan::math::check_nonnegative(
                                  function, "Random variable", column_t(y_full, n));
                        } else {
                              stan::math::check_finite(
                                  function, "Random variable", column_t(y_full, n));
                        }
                  }
                  stan::math::check_positive_finite(function, "Shape parameter", sh);
            }
            const bool save_adjoints = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
            const bool need_beta_adj = save_adjoints && has_adjoints(beta);
            const bool need_shape_adj = save_adjoints && adjoints_go_to(op, 4);
            const bool stack_tile_only = !save_adjoints || is_one(alpha) || !adjoints_go_to(op, 2);
            const bool sum_scalar_alpha = save_adjoints && is_one(alpha) && adjoints_go_to(op, 2);
            const bool need_d = save_adjoints && (need_beta_adj || sum_scalar_alpha || !stack_tile_only);
            //// (cut SS3: the tile's rows from the one calculator, SS1's form: the bytes of one row of the tile's work, its
            ////  x row and its theta and derivative numbers, in place of a min / max of numbers of our own)
            const long tile_rows = ::nico::chunked_functions::rows_of_a_chunk_by_the_calculator(n, 8L * (K + 2L));
            double* const theta_stack = op.scratch.col(1).data();
            double* const w_stack = op.scratch.col(2).data();
            double* const z_stack = op.scratch.col(3).data();
            if (need_beta_adj) op.small_adjoints.head(K).setZero();
            double sum_log_y = 0.0;
            double sum_theta = 0.0;
            double sum_w = 0.0;
            double sum_z_w = 0.0;
            double alpha_deriv_sum = 0.0;
            const double log_y0 = y_full == nullptr ? std::log(number_of(y)) : 0.0;
            for (long sub = 0; sub < n; sub += tile_rows) {
                  const long sub_n = std::min(tile_rows, n - sub);
                  double* const d_ptr = stack_tile_only ? op.scratch.col(0).data() : (op.scratch.col(0).data() + sub);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> theta_sub(theta_stack, sub_n);
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> X_sub(
                      x.numbers + b + sub, sub_n, K, Eigen::OuterStride<>(x.leading));
                  theta_sub.noalias() = X_sub * op.small_values.head(K);
                  const double* const out_sub = y_full == nullptr ? nullptr : (y_full + sub);
                  const double* const int_sub = a_full == nullptr ? nullptr : (a_full + sub);
                  if (int_sub == nullptr) theta_sub.array() += number_of(alpha);
                  else theta_sub.array() += column_t(int_sub, sub_n);
                  values_t z_arr(z_stack, sub_n);
                  values_t w_arr(w_stack, sub_n);
                  double tile_log_y = 0.0;
                  if (out_sub == nullptr) {
                        tile_log_y = static_cast<double>(sub_n) * log_y0;
                        z_arr = log_y0 - theta_sub.array();
                  } else {
                        z_arr = each_log(column_t(out_sub, sub_n));
                        tile_log_y = z_arr.sum();
                        z_arr -= theta_sub.array();
                  }
                  w_arr = each_exp(sh * z_arr);
                  const double tile_w = w_arr.sum();
                  if (!std::isfinite(tile_log_y) || !std::isfinite(tile_w)) {
                        if (out_sub == nullptr) {
                              if constexpr (is_lccdf) {
                                    stan::math::check_nonnegative(function, "Random variable", number_of(y));
                              } else {
                                    stan::math::check_finite(function, "Random variable", number_of(y));
                              }
                        } else {
                              if constexpr (is_lccdf) {
                                    stan::math::check_nonnegative(function, "Random variable",
                                                                  column_t(out_sub, sub_n));
                              } else {
                                    stan::math::check_finite(function, "Random variable",
                                                             column_t(out_sub, sub_n));
                              }
                        }
                        for (long k = 0; k < K; k++) {
                              stan::math::check_finite(function, "Weight vector", op.small_values.coeff(k));
                        }
                        if (int_sub == nullptr) {
                              stan::math::check_finite(function, "Intercept", number_of(alpha));
                        } else {
                              stan::math::check_finite(function, "Intercept", column_t(int_sub, sub_n));
                        }
                        for (long i = 0; i < sub_n; i++) {
                              stan::math::check_positive_finite(
                                  function, "Scale parameter", std::exp(theta_sub.coeff(i)));
                        }
                        if constexpr (!is_lccdf) {
                              const bool neg = out_sub == nullptr
                                  ? number_of(y) < 0.0
                                  : (column_t(out_sub, sub_n) < 0.0).any();
                              if (neg) {
                                    op.small_adjoints.head(K + 1).setZero();
                                    if (!stack_tile_only) op.scratch.col(0).head(n).setZero();
                                    fused->deriv_sum = 0.0;
                                    if (save_adjoints) fused->ready_b = stack_tile_only ? (b + 1) : -(b + 2);
                                    return stan::math::LOG_ZERO;
                              }
                        }
                  }
                  sum_log_y += tile_log_y;
                  sum_theta += theta_sub.array().sum();
                  sum_w += tile_w;
                  if (need_shape_adj) sum_z_w += (z_arr * w_arr).sum();
                  if (need_d) {
                        values_t d_arr(d_ptr, sub_n);
                        if constexpr (is_lccdf) d_arr = sh * w_arr;
                        else d_arr = sh * (w_arr - 1.0);
                        if (sum_scalar_alpha) alpha_deriv_sum += d_arr.sum();
                        if (need_beta_adj) {
                              const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d_vec(d_ptr, sub_n);
                              op.small_adjoints.head(K).noalias() += X_sub.transpose() * d_vec;
                        }
                  }
            }
            if (need_shape_adj) {
                  op.small_adjoints.coeffRef(K) = is_lccdf
                      ? (-sum_z_w)
                      : (static_cast<double>(n) / sh + (sum_log_y - sum_theta) - sum_z_w);
            }
            if (save_adjoints) fused->ready_b = stack_tile_only ? (b + 1) : -(b + 2);
            fused->deriv_sum = alpha_deriv_sum;
            if constexpr (is_lccdf) return -sum_w;
            double logp = -sh * sum_theta - sum_w;
            if (!op.propto || adjoints_go_to(op, 4)) {
                  logp += static_cast<double>(n) * op.small_values.coeff(K) + (sh - 1.0) * sum_log_y;
            }
            return logp;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const long K = x.cols;
            glm_state* const fused = reinterpret_cast<glm_state*>(op.call_object);
            const long ready = fused->ready_b;
            fused->ready_b = -1;
            if (ready == -(b + 2)) {
                  give(op, 2, b, n, seed, column_t(op.scratch.col(0).data(), n));
            } else if (is_one(alpha) && adjoints_go_to(op, 2)) {
                  give(op, 2, 0, 1, seed, column_t(&fused->deriv_sum, 1));
            }
            //// (cut SD1 b: the K sums seed-free while the pass waits for the seed)
            if (has_adjoints(beta) && (beta.vars != nullptr || beta.adjoints != nullptr)) {
                  give_a_small_operand(op, 3, seed, op.small_adjoints.data(), K, 1L);
            }
            if (adjoints_go_to(op, 4)) {
                  // op.operands[4].node->adj_ += seed * op.small_adjoints.coeff(K);
                  give_a_one_number(op, 4, seed, op.small_adjoints.coeff(K));
            }

      }

};

////
//// ---- NicoSIMD's Weibull lpdf and lccdf: its fused pass on the rows of the chunk ----------------------------
////
//// (scratch column j: the partials of the chunk's rows by a cut operand j, or a one-value operand's summed
//// partial in its first row, written by the forward, given by the reverse of the same chunk; column 3: a
//// one-value y as a column)
template <typename K, bool is_lccdf>
struct kernel_of_a_nico_weibull {

      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 3) return false;
            for (int j = 0; j < n; j++) {
                  if (!((is_cut(o[j]) && o[j].cols == 1) || is_one(o[j]))) return false;
            }
            return true;

      }
      static long choose(operation& op) {

            op.scratch_columns = 4;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            return 0;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            const double* in[3];
            double* d[3];
            double one_value[3] = {0.0, 0.0, 0.0};
            for (int j = 0; j < 3; j++) {
                  const operand& o = op.operands[j];
                  if (is_one(o)) {
                        one_value[j] = number_of(o);
                        in[j] = one_value + j;
                  } else {
                        in[j] = column_of(op, j, b, n, true);
                  }
                  d[j] = has_adjoints(o) ? op.scratch.col(j).data() : nullptr;
            }
            if (is_one(op.operands[0])) {
                  double* c = op.scratch.col(3).data();
                  for (long i = 0; i < n; i++) c[i] = one_value[0];
                  in[0] = c;
            }
            typename K::settings s;
            s.alpha_is_one = is_one(op.operands[1]);
            s.sigma_is_one = is_one(op.operands[2]);
            if constexpr (!is_lccdf) {
                  const bool shape_has_adjoints = adjoints_go_to(op, 1);
                  s.include_log_alpha_term = !op.propto || shape_has_adjoints;
                  s.include_log_y_term = !op.propto || adjoints_go_to(op, 0) || shape_has_adjoints;
                  s.include_log_sigma_term = !op.propto || shape_has_adjoints || adjoints_go_to(op, 2);
            }
            const double value = K::chunk(in, d, static_cast<int>(n), s);
            //// (a one-value y: its partials of the chunk's rows summed into the first)
            if (is_one(op.operands[0]) && d[0] != nullptr) {
                  op.scratch.coeffRef(0, 0) = Eigen::Map<Eigen::Array<double, -1, 1>>(d[0], n).sum();
            }
            return value;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            for (int j = 0; j < 3; j++) {
                  const operand& o = op.operands[j];
                  if (!has_adjoints(o)) continue;
                  if (is_one(o)) {
                        // o.node->adj_ += seed * op.scratch.coeff(0, j);
                        give_a_one_number(op, j, seed, op.scratch.coeff(0, j));
                        continue;
                  }
                  Eigen::Map<Eigen::Array<double, -1, 1>> g(op.scratch.col(j).data(), n);
                  if (seed != 1.0) g *= seed;
                  add_into_the_operand(op, j, b, n, g);
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_weibull_lpdf>
    : kernel_of_a_nico_weibull<::nico::chunked_var::kernel_nico_weibull_lpdf, false> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_weibull_lccdf>
    : kernel_of_a_nico_weibull<::nico::chunked_var::kernel_nico_weibull_lccdf, true> {};

#ifdef NICOSTAN_A4_FUSED
////
//// ---- nico_prop_hazards_log_lik_w_piecewise_baseline --------
////
struct closing_nico_proportional_hazards_on_a_grid {

      using numeric = ::nico::chunked_var::kernel_nico_proportional_hazards_on_a_grid;
      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 7) return false;
            const long R = o[1].rows;
            const long K = o[1].cols;
            const long M = o[5].rows;
            if (R <= 1 || K < 0 || M < 1) return false;
            if (o[0].rows != R || o[3].rows != R || o[4].rows != R || o[2].rows != K || o[6].rows != M + 1) {
                  return false;
            }
            if (o[0].kind != cut_integers || o[0].integers == nullptr || o[0].cols != 1 || has_adjoints(o[0])) {
                  return false;
            }
            if (o[1].kind != cut_numbers || has_adjoints(o[1])
                || (K > 0 && (o[1].numbers == nullptr || o[1].leading == 0))) {
                  return false;
            }
            if (o[2].cols != 1 || o[2].stride != 1) return false;
            if (K > 0) {
                  const bool beta_ok = is_one(o[2])
                      || (o[2].kind == small_vars && o[2].vars != nullptr)
                      || (o[2].kind == small_numbers && o[2].numbers != nullptr)
                      || ph_held_can_be_made_whole(o[2]);
                  if (!beta_ok) return false;
            }
            if (o[3].kind != cut_integers || o[3].integers == nullptr || o[3].cols != 1 || has_adjoints(o[3])) {
                  return false;
            }
            if (o[4].kind != cut_numbers || o[4].numbers == nullptr || o[4].cols != 1 || o[4].stride != 1
                || has_adjoints(o[4])) {
                  return false;
            }
            if (o[5].cols != 1 || o[5].stride != 1 || has_adjoints(o[5])) return false;
            if (!(is_one(o[5]) || (o[5].kind == small_numbers && o[5].numbers != nullptr))) return false;
            if (o[6].cols != 1 || o[6].stride != 1) return false;
            const bool h_ok = (o[6].kind == small_vars && o[6].vars != nullptr)
                || (o[6].kind == small_numbers && o[6].numbers != nullptr)
                || ph_held_can_be_made_whole(o[6]);
            if (!h_ok) return false;
            return (K > 0 && has_adjoints(o[2])) || has_adjoints(o[6]);

      }
      static long choose(operation& op) {

            op.scratch_columns = 4;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            const long K = op.operands[1].cols;
            const long M = op.operands[5].rows;
            return K + 3 * M + 1;

      }
      static void prepare(operation& op) {

            const long K = op.operands[1].cols;
            const long M = op.operands[5].rows;
            double* const sv = op.small_values.data();
            double* const beta_dst = sv;
            double* const h_dst = sv + K;
            double* const w_dst = h_dst + M + 1;
            double* const H_dst = w_dst + M;

            const operand& beta = op.operands[2];
            if (K > 0) {
                  if (is_one(beta)) {
                        beta_dst[0] = number_of(beta);
                  } else if (beta.vars != nullptr) {
                        for (long k = 0; k < K; k++) beta_dst[k] = beta.vars[k].val();
                  } else {
                        for (long k = 0; k < K; k++) beta_dst[k] = beta.numbers[k];
                  }
            }
            const operand& h = op.operands[6];
            if (h.vars != nullptr) {
                  for (long m = 0; m <= M; m++) h_dst[m] = h.vars[m].val();
            } else {
                  for (long m = 0; m <= M; m++) h_dst[m] = h.numbers[m];
            }
            const operand& widths = op.operands[5];
            if (is_one(widths)) {
                  w_dst[0] = number_of(widths);
            } else {
                  for (long m = 0; m < M; m++) w_dst[m] = widths.numbers[m];
            }
            numeric::prepare(w_dst, h_dst, M, H_dst);
            op.small_adjoints.head(K + 2 * M + 1).setZero();

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            if (n <= 0) return 0.0;
            const long K = op.operands[1].cols;
            const long M = op.operands[5].rows;
            const double* const sv = op.small_values.data();
            const double* const beta = sv;
            const double* const h = sv + K;
            const double* const widths = h + M + 1;
            const double* const H_grid = widths + M;

            const bool save_adjoints = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
            const bool need_beta_adj = save_adjoints && K > 0 && has_adjoints(op.operands[2]);
            const bool need_h_adj = save_adjoints && has_adjoints(op.operands[6]);

            double* const sa = op.small_adjoints.data();
            double* const partials_beta = sa;
            double* const partials_h = sa + K;
            double* const S_cells = partials_h + M + 1;

            return numeric::forward(
                op.operands[0].integers,
                op.operands[1].numbers,
                op.operands[1].leading,
                beta,
                op.operands[3].integers,
                op.operands[4].numbers,
                widths,
                h,
                H_grid,
                b,
                n,
                K,
                M,
                need_beta_adj,
                need_h_adj,
                op.scratch.col(0).data(),
                op.scratch.col(1).data(),
                op.scratch.col(2).data(),
                op.scratch.col(3).data(),
                partials_beta,
                partials_h,
                S_cells);

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            if (b + n != op.R) return;
            const long K = op.operands[1].cols;
            const long M = op.operands[5].rows;
            const double* const widths = op.small_values.data() + K + (M + 1);
            double* const sa = op.small_adjoints.data();
            const operand& beta = op.operands[2];
            if (K > 0 && has_adjoints(beta)) {
                  if (is_one(beta)) {
                        // beta.node->adj_ += seed * sa[0];
                        give_a_one_number(op, static_cast<int>(&beta - op.operands), seed, sa[0]);
                  //// (cut SD1 b: the K weights through give_a_small_operand, seed-free while the pass waits for the seed)
                  // } else if (beta.vars != nullptr) {
                  //       for (long k = 0; k < K; k++) beta.vars[k].vi_->adj_ += seed * sa[k];
                  // } else if (beta.adjoints != nullptr) {
                  //       for (long k = 0; k < K; k++) beta.adjoints[k] += seed * sa[k];
                  // }
                  } else if (beta.vars != nullptr || beta.adjoints != nullptr) {
                        give_a_small_operand(op, static_cast<int>(&beta - op.operands), seed, sa, K, 1L);
                  }
            }
            const operand& h = op.operands[6];
            if (has_adjoints(h)) {
                  double* const partials_h = sa + K;
                  double* const S_cells = partials_h + M + 1;
                  if (M >= 2) {
                        double running = 0.0;
                        for (long k = M - 2; k >= 0; k--) {
                              running += S_cells[k + 1];
                              const double dh_trap = -0.5 * widths[k] * running;
                              partials_h[k] += dh_trap;
                              partials_h[k + 1] += dh_trap;
                        }
                  }
                  if (h.vars != nullptr) {
                        for (long m = 0; m <= M; m++) h.vars[m].vi_->adj_ += seed * partials_h[m];
                  } else if (h.adjoints != nullptr) {
                        for (long m = 0; m <= M; m++) h.adjoints[m] += seed * partials_h[m];
                  }
            }
            std::fill(sa, sa + K + 2 * M + 1, 0.0);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_proportional_hazards_log_likelihood_with_a_piecewise_linear_baseline_hazard_on_a_grid>
    : closing_nico_proportional_hazards_on_a_grid {};

////
//// ---- Tensor-product Bernoulli GLM (logit / probit): beta and weights (P x Q) in small_values/small_adjoints
////
template <bool is_probit>
struct closing_nico_tensor_product_bernoulli_glm {

      using numeric = ::nico::chunked_var::kernel_nico_tensor_product_bernoulli_glm<is_probit>;
      static constexpr bool exists = true;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 7) return false;
            const long R = o[1].rows;
            const long K = o[1].cols;
            const long P = o[4].cols;
            const long Q = o[5].cols;
            if (R <= 1 || K < 0 || P < 1 || Q < 1) return false;
            if (o[0].rows != R || o[4].rows != R || o[5].rows != R) return false;
            if (o[3].rows != K || o[6].rows != P || o[6].cols != Q) return false;
            if (o[0].kind != cut_integers || o[0].integers == nullptr || o[0].cols != 1 || has_adjoints(o[0])) {
                  return false;
            }
            if (o[1].kind != cut_numbers || has_adjoints(o[1])
                || (K > 0 && (o[1].numbers == nullptr || o[1].leading == 0))) {
                  return false;
            }
            if (!is_one(o[2]) && !(is_cut(o[2]) && o[2].cols == 1 && o[2].rows == R)) return false;
            if (o[3].cols != 1 || o[3].stride != 1) return false;
            if (K > 0) {
                  const bool beta_ok = is_one(o[3])
                      || (o[3].kind == small_vars && o[3].vars != nullptr)
                      || (o[3].kind == small_numbers && o[3].numbers != nullptr)
                      || ph_held_can_be_made_whole(o[3]);
                  if (!beta_ok) return false;
            }
            if (o[4].kind != cut_numbers || o[4].numbers == nullptr || o[4].leading == 0 || has_adjoints(o[4])) {
                  return false;
            }
            if (o[5].kind != cut_numbers || o[5].numbers == nullptr || o[5].leading == 0 || has_adjoints(o[5])) {
                  return false;
            }
            if (o[6].stride != 1 || o[6].leading < P) {
                  if (!(o[6].kind == held_columns && small_matrix_weights_can_be_made_whole(o[6]))) return false;
            }
            const bool weights_ok = (o[6].kind == small_vars && o[6].vars != nullptr)
                || (o[6].kind == small_numbers && o[6].numbers != nullptr)
                || (o[6].kind == held_columns && small_matrix_weights_can_be_made_whole(o[6]));
            if (!weights_ok) return false;
            return has_adjoints(o[2]) || (K > 0 && has_adjoints(o[3])) || has_adjoints(o[6]);

      }
      static long choose(operation& op) {

            op.scratch_columns = 1;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            const long K = op.operands[1].cols;
            const long P = op.operands[6].rows;
            const long Q = op.operands[6].cols;
            return K + P * Q + 1;

      }
      static void prepare(operation& op) {

            const long K = op.operands[1].cols;
            const long P = op.operands[6].rows;
            const long Q = op.operands[6].cols;
            double* const sv = op.small_values.data();
            const operand& beta = op.operands[3];
            if (K > 0) {
                  if (is_one(beta)) {
                        sv[0] = number_of(beta);
                  } else if (beta.vars != nullptr) {
                        for (long k = 0; k < K; k++) sv[k] = beta.vars[k].val();
                  } else {
                        for (long k = 0; k < K; k++) sv[k] = beta.numbers[k];
                  }
            }
            const operand& weights = op.operands[6];
            double* const w_dst = sv + K;
            if (weights.vars != nullptr) {
                  for (long j = 0; j < Q; j++) {
                        for (long i = 0; i < P; i++) {
                              w_dst[j * P + i] = weights.vars[j * weights.leading + i].val();
                        }
                  }
            } else {
                  for (long j = 0; j < Q; j++) {
                        for (long i = 0; i < P; i++) {
                              w_dst[j * P + i] = weights.numbers[j * weights.leading + i];
                        }
                  }
            }
            op.small_adjoints.head(K + P * Q + 1).setZero();

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            if (n <= 0) return 0.0;
            const operand& y = op.operands[0];
            const operand& x = op.operands[1];
            const operand& alpha = op.operands[2];
            const operand& beta = op.operands[3];
            const operand& basis_1 = op.operands[4];
            const operand& basis_2 = op.operands[5];
            const operand& weights = op.operands[6];
            const long K = x.cols;
            const long P = weights.rows;
            const long Q = weights.cols;

            const bool save_adjoints = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
            const double* const alpha_vec = is_one(alpha) ? nullptr : column_of(op, 2, b, n, true);
            const double alpha_scalar = is_one(alpha) ? number_of(alpha) : 0.0;
            double* const partials_of_f
                = (save_adjoints && !is_one(alpha) && adjoints_go_to(op, 2))
                    ? op.scratch.col(0).data() : nullptr;
            double* const sa = op.small_adjoints.data();
            double* const partials_beta
                = (save_adjoints && K > 0 && has_adjoints(beta)) ? sa : nullptr;
            double* const partials_weights
                = (save_adjoints && has_adjoints(weights)) ? (sa + K) : nullptr;
            double* const partial_alpha_scalar
                = (save_adjoints && is_one(alpha) && adjoints_go_to(op, 2)) ? (sa + K + P * Q) : nullptr;

            bool bad_y = false;
            bool bad_f = false;
            const double* const sv = op.small_values.data();
            const double sum = numeric::forward(
                y.integers + b,
                K > 0 ? x.numbers + b : nullptr,
                x.leading,
                sv,
                alpha_vec,
                alpha_scalar,
                basis_1.numbers + b,
                basis_1.leading,
                basis_2.numbers + b,
                basis_2.leading,
                sv + K,
                static_cast<int>(n),
                static_cast<int>(K),
                static_cast<int>(P),
                static_cast<int>(Q),
                partials_of_f,
                partials_beta,
                partial_alpha_scalar,
                partials_weights,
                bad_y,
                bad_f);

            static constexpr const char* fn = is_probit
                ? "nico_bernoulli_probit_glm_w_tensor_basis_lpmf"
                : "nico_bernoulli_logit_glm_w_tensor_basis_lpmf";
            if (bad_y) {
                  for (long i = 0; i < n; i++) {
                        stan::math::check_bounded(fn, "Vector of dependent variables", y.integers[b + i], 0, 1);
                  }
            }
            if (!std::isfinite(sum) || bad_f) {
                  if (K > 0) stan::math::check_finite(fn, "Weight vector", Eigen::Map<const Eigen::Matrix<double, -1, 1>>(sv, K));
                  if (is_one(alpha)) {
                        stan::math::check_finite(fn, "Intercept", alpha_scalar);
                  } else {
                        stan::math::check_finite(fn, "Intercept", column_t(alpha_vec, n));
                  }
                  stan::math::check_finite(fn, "Weights of the tensor-product basis",
                                           Eigen::Map<const Eigen::Matrix<double, -1, 1>>(sv + K, P * Q));
                  if (K > 0) {
                        stan::math::check_finite(
                            fn, "Matrix of independent variables",
                            Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
                                x.numbers + b, n, K, Eigen::OuterStride<>(x.leading)));
                  }
                  stan::math::check_finite(
                      fn, "Basis 1",
                      Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
                          basis_1.numbers + b, n, P, Eigen::OuterStride<>(basis_1.leading)));
                  stan::math::check_finite(
                      fn, "Basis 2",
                      Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>>(
                          basis_2.numbers + b, n, Q, Eigen::OuterStride<>(basis_2.leading)));
            }
            return sum;

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            const operand& alpha = op.operands[2];
            if (!is_one(alpha) && adjoints_go_to(op, 2)) {
                  give(op, 2, b, n, seed, column_t(op.scratch.col(0).data(), n));
            }
            if (b + n != op.R) return;
            const long K = op.operands[1].cols;
            const operand& beta = op.operands[3];
            const operand& weights = op.operands[6];
            const long P = weights.rows;
            const long Q = weights.cols;
            double* const sa = op.small_adjoints.data();
            if (is_one(alpha) && adjoints_go_to(op, 2)) {
                  // alpha.node->adj_ += seed * sa[K + P * Q];
                  give_a_one_number(op, 2, seed, sa[K + P * Q]);
            }
            if (K > 0 && has_adjoints(beta)) {
                  if (is_one(beta)) {
                        // beta.node->adj_ += seed * sa[0];
                        give_a_one_number(op, static_cast<int>(&beta - op.operands), seed, sa[0]);
                  //// (cut SD1 b: the K weights through give_a_small_operand, seed-free while the pass waits for the seed)
                  // } else if (beta.vars != nullptr) {
                  //       for (long k = 0; k < K; k++) beta.vars[k].vi_->adj_ += seed * sa[k];
                  // } else if (beta.adjoints != nullptr) {
                  //       for (long k = 0; k < K; k++) beta.adjoints[k] += seed * sa[k];
                  // }
                  } else if (beta.vars != nullptr || beta.adjoints != nullptr) {
                        give_a_small_operand(op, static_cast<int>(&beta - op.operands), seed, sa, K, 1L);
                  }
            }
            if (has_adjoints(weights)) {
                  const double* const w_sa = sa + K;
                  if (weights.vars != nullptr) {
                        for (long j = 0; j < Q; j++) {
                              for (long i = 0; i < P; i++) {
                                    weights.vars[j * weights.leading + i].vi_->adj_ += seed * w_sa[j * P + i];
                              }
                        }
                  } else if (weights.adjoints != nullptr) {
                        for (long j = 0; j < Q; j++) {
                              for (long i = 0; i < P; i++) {
                                    weights.adjoints[j * weights.leading + i] += seed * w_sa[j * P + i];
                              }
                        }
                  }
            }
            std::fill(sa, sa + K + P * Q + 1, 0.0);

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_bernoulli_logit_glm_with_a_tensor_product_basis_lpmf>
    : closing_nico_tensor_product_bernoulli_glm<false> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_bernoulli_probit_glm_with_a_tensor_product_basis_lpmf>
    : closing_nico_tensor_product_bernoulli_glm<true> {};

////
//// ---- nico_dot_product_exp_of_affine_predictor_(at_quadrature_nodes_)by_column: chunked over subjects [0..n)
////
template <bool at_quad_nodes>
struct closing_nico_dot_product_exp_by_column {

      using numeric = ::nico::chunked_var::kernel_nico_dot_product_exp_by_column<at_quad_nodes>;
      static constexpr bool exists = true;
      static constexpr int idx_X = at_quad_nodes ? 4 : 2;
      static constexpr int idx_a = at_quad_nodes ? 5 : 3;
      static constexpr int idx_b = at_quad_nodes ? 6 : 4;
      static constexpr int idx_beta = at_quad_nodes ? 7 : 5;
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            constexpr int expected = at_quad_nodes ? 8 : 6;
            if (!std::is_same<Plain, stan::math::var>::value || n != expected) return false;
            const long R = o[idx_a].rows;
            const long K = o[idx_X].cols;
            if (R <= 1 || K < 0 || o[idx_b].rows != R || o[idx_beta].rows != K) return false;
            long Q = 0;
            if constexpr (!at_quad_nodes) {
                  const long M = o[0].rows;
                  if (M < R || M % R != 0 || o[1].rows != M || o[2].rows != M) return false;
                  Q = M / R;
                  for (const int j : {0, 1}) {
                        if (o[j].kind != cut_numbers || o[j].numbers == nullptr || o[j].cols != 1
                            || o[j].stride != 1 || has_adjoints(o[j])) {
                              return false;
                        }
                  }
            } else {
                  Q = o[0].rows;
                  if (Q < 1 || o[1].rows != Q || o[2].rows != R || o[3].rows != R
                      || o[4].rows != Q * R) {
                        return false;
                  }
                  for (const int j : {0, 1}) {
                        if (o[j].cols != 1 || o[j].stride != 1 || has_adjoints(o[j])) return false;
                        if (!(is_one(o[j]) || (o[j].kind == small_numbers && o[j].numbers != nullptr))) {
                              return false;
                        }
                  }
                  for (const int j : {2, 3}) {
                        if (o[j].kind != cut_numbers || o[j].numbers == nullptr || o[j].cols != 1
                            || o[j].stride != 1 || has_adjoints(o[j])) {
                              return false;
                        }
                  }
            }
            if (o[idx_X].kind != cut_numbers || has_adjoints(o[idx_X])
                || (K > 0 && (o[idx_X].numbers == nullptr || o[idx_X].leading < Q * R))) {
                  return false;
            }
            for (const int j : {idx_a, idx_b}) {
                  if (!is_cut(o[j]) || o[j].cols != 1 || o[j].rows != R) return false;
            }
            if (o[idx_beta].cols != 1 || o[idx_beta].stride != 1) return false;
            if (K > 0) {
                  const bool beta_ok = is_one(o[idx_beta])
                      || (o[idx_beta].kind == small_vars && o[idx_beta].vars != nullptr)
                      || (o[idx_beta].kind == small_numbers && o[idx_beta].numbers != nullptr)
                      || ph_held_can_be_made_whole(o[idx_beta]);
                  if (!beta_ok) return false;
            }
            return has_adjoints(o[idx_a]) || has_adjoints(o[idx_b])
                || (K > 0 && has_adjoints(o[idx_beta]));

      }
      static long choose(operation& op) {

            op.scratch_columns = 2;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            const long K = op.operands[idx_X].cols;
            const long Q = at_quad_nodes ? op.operands[0].rows : 0L;
            return K + 2 * Q;

      }
      static void prepare(operation& op) {

            const long K = op.operands[idx_X].cols;
            double* const sv = op.small_values.data();
            const operand& beta = op.operands[idx_beta];
            if (K > 0) {
                  if (is_one(beta)) {
                        sv[0] = number_of(beta);
                  } else if (beta.vars != nullptr) {
                        for (long k = 0; k < K; k++) sv[k] = beta.vars[k].val();
                  } else {
                        for (long k = 0; k < K; k++) sv[k] = beta.numbers[k];
                  }
            }
            if constexpr (at_quad_nodes) {
                  const long Q = op.operands[0].rows;
                  double* const nw_dst = sv + K;
                  double* const np_dst = nw_dst + Q;
                  for (long q = 0; q < Q; q++) {
                        nw_dst[q] = is_one(op.operands[0]) ? number_of(op.operands[0]) : op.operands[0].numbers[q];
                        np_dst[q] = is_one(op.operands[1]) ? number_of(op.operands[1]) : op.operands[1].numbers[q];
                  }
            }
            if (K > 0) op.small_adjoints.head(K).setZero();

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            if (n <= 0) return 0.0;
            const long K = op.operands[idx_X].cols;
            const long Q = at_quad_nodes ? op.operands[0].rows : (op.operands[0].rows / op.R);
            const double* const sv = op.small_values.data();
            const double* const beta = sv;
            const double* const a_chunk = column_of(op, idx_a, b, n, true);
            const double* const b_chunk = column_of(op, idx_b, b, n, true);
            const bool save_adjoints = (op.seed_of_the_closing != 0.0) || state_of_this_thread().reverse_ran;
            const bool need_a = save_adjoints && adjoints_go_to(op, idx_a);
            const bool need_b = save_adjoints && adjoints_go_to(op, idx_b);
            const bool need_beta = save_adjoints && K > 0 && has_adjoints(op.operands[idx_beta]);
            return numeric::forward(
                at_quad_nodes ? (sv + K) : op.operands[0].numbers,
                at_quad_nodes ? (sv + K + Q) : op.operands[1].numbers,
                at_quad_nodes ? op.operands[2].numbers : nullptr,
                at_quad_nodes ? op.operands[3].numbers : nullptr,
                K > 0 ? op.operands[idx_X].numbers : nullptr,
                op.operands[idx_X].leading,
                beta,
                a_chunk,
                b_chunk,
                b,
                n,
                Q,
                K,
                need_a,
                need_b,
                need_beta,
                need_a ? op.scratch.col(0).data() : nullptr,
                need_b ? op.scratch.col(1).data() : nullptr,
                need_beta ? op.small_adjoints.data() : nullptr);

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            if (adjoints_go_to(op, idx_a)) give(op, idx_a, b, n, seed, column_t(op.scratch.col(0).data(), n));
            if (adjoints_go_to(op, idx_b)) give(op, idx_b, b, n, seed, column_t(op.scratch.col(1).data(), n));
            if (b + n != op.R) return;
            const long K = op.operands[idx_X].cols;
            if (K > 0 && has_adjoints(op.operands[idx_beta])) {
                  const operand& beta = op.operands[idx_beta];
                  double* const sa = op.small_adjoints.data();
                  if (is_one(beta)) {
                        // beta.node->adj_ += seed * sa[0];
                        give_a_one_number(op, static_cast<int>(&beta - op.operands), seed, sa[0]);
                  //// (cut SD1 b: the K weights through give_a_small_operand, seed-free while the pass waits for the seed)
                  // } else if (beta.vars != nullptr) {
                  //       for (long k = 0; k < K; k++) beta.vars[k].vi_->adj_ += seed * sa[k];
                  // } else if (beta.adjoints != nullptr) {
                  //       for (long k = 0; k < K; k++) beta.adjoints[k] += seed * sa[k];
                  // }
                  } else if (beta.vars != nullptr || beta.adjoints != nullptr) {
                        give_a_small_operand(op, static_cast<int>(&beta - op.operands), seed, sa, K, 1L);
                  }
                  std::fill(sa, sa + K, 0.0);
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_by_column>
    : closing_nico_dot_product_exp_by_column<false> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_dot_product_exp_of_affine_predictor_at_quadrature_nodes_by_column>
    : closing_nico_dot_product_exp_by_column<true> {};
#endif

////
//// ---- nico_student_t_lpdf: non-GLM row sum over NicoSIMD's SIMD Student-t kernel ------------------------
////
template <>
struct row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_student_t_lpdf> {

      template <typename S>
      static void settings_of(const operation& op,
                              S& s) {

            s.include_log_sqrt_pi = !op.propto;
            s.include_nu_terms = !op.propto || adjoints_go_to(op, 1);
            s.include_log_sigma = !op.propto || adjoints_go_to(op, 3);
            s.nu_is_scalar = is_one(op.operands[1]);
            s.sigma_is_scalar = is_one(op.operands[3]);

      }
      static double beside_the_terms(const operation&,
                                     const long) {

            return 0.0;

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_student_t_lpdf>
    : kernel_of_a_row_sum_of_NicoSIMD<::nico::chunked_var::kernel_nico_student_t_lpdf, 4> {};

////
//// ---- nico_ordered_logistic_lpmf (one shared cutpoint vector c): chunked over responses [0..n) ----------
////
struct closing_nico_ordered_logistic_lpmf {

      using numeric = ::nico::chunked_var::kernel_nico_ordered_logistic_lpmf;
      static constexpr bool exists = true;
      static double at(const operand& o,
                       const long index) {

            return o.vars != nullptr ? o.vars[index].vi_->val_ : o.numbers[index];

      }
      template <typename Plain>
      static bool takes(const operand* o,
                        const int n) {

            if (!std::is_same<Plain, stan::math::var>::value || n != 3) return false;
            if (!(o[0].kind == one_integer || o[0].kind == cut_integers || o[0].kind == small_integers)) {
                  return false;
            }
            if (!is_one(o[0]) && (o[0].cols != 1 || o[0].rows != o[1].rows)) return false;
            if (!is_cut(o[1]) || o[1].cols != 1 || o[1].rows <= 1) return false;
            if (o[2].cols != 1 || o[2].stride != 1 || o[2].rows < 1) return false;
            const bool cuts_ok = (o[2].kind == small_vars && o[2].vars != nullptr)
                || (o[2].kind == small_numbers && o[2].numbers != nullptr)
                || ph_held_can_be_made_whole(o[2]);
            if (!cuts_ok) return false;
            return has_adjoints(o[1]) || has_adjoints(o[2]);

      }
      static long choose(operation& op) {

            op.scratch_columns = 6;
            op.forward_of_the_closing = &forward;
            op.reverse_of_the_closing = &reverse;
            const long C = op.operands[2].rows;
            //// (nico_ordered_logistic_lpmf only, caller operations_piece_01.hpp:1379; A1 never reaches it; cuts > min(50, chunk_size) run chunk-by-chunk without precomputed table)
            return !bigger_than_min_of_50_and_chunk_size(C) ? 4 * C + 3 : 0;

      }
      static void prepare(operation& op) {

            const operand& cuts = op.operands[2];
            const long C = cuts.rows;
            static constexpr const char* function = "nico_ordered_logistic";
            for (long k = 1; k < C; k++) {
                  stan::math::check_greater(function, "Cut-points", at(cuts, k), at(cuts, k - 1));
            }
            if (C > 0) {
                  if (C > 1) stan::math::check_finite(function, "Final cut-point", at(cuts, C - 1));
                  stan::math::check_finite(function, "First cut-point", at(cuts, 0));
            }
            if (op.small_values.size() == 0) return;
            for (long k = 0; k < C; k++) op.small_values.coeffRef(k) = at(cuts, k);
            numeric::prepare(op.small_values.data(), static_cast<int>(C), op.small_values.data() + C);
            double* const padded = op.small_values.data() + 3 * C + 1;
            padded[0] = -INFINITY;
            for (long k = 0; k < C; k++) padded[k + 1] = op.small_values.coeff(k);
            padded[C + 1] = INFINITY;

      }
      static double forward(operation& op,
                            const long b,
                            const long n) {

            if (n <= 0) return 0.0;
            static constexpr const char* function = "nico_ordered_logistic";
            const operand& y = op.operands[0];
            const operand& eta = op.operands[1];
            const operand& cuts = op.operands[2];
            const long C = cuts.rows;
            if (op.small_values.size() == 0) {
                  for (long k = 1; k < C; k++) {
                        stan::math::check_greater(function, "Cut-points", at(cuts, k), at(cuts, k - 1));
                  }
                  if (C > 0) {
                        if (C > 1) stan::math::check_finite(function, "Final cut-point", at(cuts, C - 1));
                        stan::math::check_finite(function, "First cut-point", at(cuts, 0));
                  }
            }
            const double* const eta_vals = column_of(op, 1, b, n, true);
            if (!std::isfinite(column_t(eta_vals, n).sum())) {
                  stan::math::check_finite(function, "Location parameter", column_t(eta_vals, n));
            }
            if (is_one(y)) {
                  stan::math::check_bounded(function, "Random variable", static_cast<int>(number_of(y)), 1,
                                            static_cast<int>(C + 1));
            } else {
                  const Eigen::Map<const Eigen::Array<int, -1, 1>> categories_map(y.integers + b, n);
                  if (categories_map.minCoeff() < 1 || categories_map.maxCoeff() > C + 1) {
                        for (long i = 0; i < n; i++) {
                              stan::math::check_bounded(function, "Random variable", y.integers[b + i], 1,
                                                        static_cast<int>(C + 1));
                        }
                  }
            }
            if (C == 0 || (op.propto && !has_adjoints(eta) && !has_adjoints(cuts))) return 0.0;

            double* const u = op.scratch.col(3).data();
            double* const v = op.scratch.col(4).data();
            double* const gap = op.scratch.col(5).data();
            const double* const constants = op.small_values.size() == 0 ? nullptr : (op.small_values.data() + C);
            const int* const categories = is_one(y) ? nullptr : (y.integers + b);
            const int category = is_one(y) ? static_cast<int>(number_of(y)) : 0;

            if (constants != nullptr && categories != nullptr) {
                  const double* const padded = constants + 2 * C + 1;
                  for (long i = 0; i < n; i++) {
                        const int c = categories[i];
                        const double e = eta_vals[i];
                        u[i] = e - padded[c - 1];
                        v[i] = e - padded[c];
                  }
            } else {
                  for (long i = 0; i < n; i++) {
                        const int c = categories == nullptr ? category : categories[i];
                        const double lower = c == 1 ? -INFINITY : at(cuts, c - 2);
                        const double upper = c == C + 1 ? INFINITY : at(cuts, c - 1);
                        const double e = eta_vals[i];
                        u[i] = e - lower;
                        v[i] = e - upper;
                        if (constants == nullptr) gap[i] = lower - upper;
                  }
            }
            return numeric::forward(u, v, gap, categories, constants, category, static_cast<int>(C),
                                    static_cast<int>(n), op.scratch.col(0).data(),
                                    op.scratch.col(1).data(), op.scratch.col(2).data());

      }
      static void reverse(operation& op,
                          const long b,
                          const long n,
                          const double seed) {

            if (n <= 0) return;
            if (adjoints_go_to(op, 1)) give(op, 1, b, n, seed, column_t(op.scratch.col(0).data(), n));
            const operand& cuts = op.operands[2];
            if (cuts.vars == nullptr) return;
            const operand& y = op.operands[0];
            const long C = cuts.rows;
            const double* const d1 = op.scratch.col(1).data();
            const double* const d2 = op.scratch.col(2).data();
            if (n >= C + 2) {
                  double* const by_cut = op.scratch.col(3).data();
                  std::fill(by_cut, by_cut + C + 2, 0.0);
                  if (is_one(y)) {
                        const int c = static_cast<int>(number_of(y));
                        by_cut[c] += column_t(d2, n).sum();
                        by_cut[c - 1] -= column_t(d1, n).sum();
                  } else {
                        const int* const categories = y.integers + b;
                        for (long i = 0; i < n; i++) {
                              by_cut[categories[i]] += d2[i];
                              by_cut[categories[i] - 1] -= d1[i];
                        }
                  }
                  for (long k = 0; k < C; k++) cuts.vars[k].vi_->adj_ += seed * by_cut[k + 1];
            } else {
                  for (long i = 0; i < n; i++) {
                        const int c = is_one(y) ? static_cast<int>(number_of(y)) : y.integers[b + i];
                        if (c != C + 1) cuts.vars[c - 1].vi_->adj_ += seed * d2[i];
                        if (c != 1) cuts.vars[c - 2].vi_->adj_ -= seed * d1[i];
                  }
            }

      }

};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_ordered_logistic_lpmf> : closing_nico_ordered_logistic_lpmf {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_binomial_lpmf> : kernel_of<::nico::chunked_var::call::of_binomial_lpmf> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_bernoulli_logit_lpmf> : kernel_of<::nico::chunked_var::call::of_bernoulli_logit_lpmf> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_log_sum_exp> : kernel_of<::nico::chunked_var::call::of_log_sum_exp> {};
template <>
struct kernel_of<::nico::chunked_var::call::of_nico_multiply> : kernel_of<::nico::chunked_var::call::of_multiply> {};

}  // namespace auto_chunking
}  // namespace nico
