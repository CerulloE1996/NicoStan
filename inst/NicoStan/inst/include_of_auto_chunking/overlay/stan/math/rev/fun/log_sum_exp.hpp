#ifndef STAN_MATH_REV_FUN_LOG_SUM_EXP_HPP
#define STAN_MATH_REV_FUN_LOG_SUM_EXP_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/inv_logit.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <cmath>
#include <vector>

namespace nico {
namespace chunked_var {

//// the largest value of a column vector of var of R rows, read piece by piece (defined with the connection)
template <typename T>
inline double nico_max_of_the_values(const T& x);

}  // namespace chunked_var
}  // namespace nico

namespace stan {
namespace math {
namespace internal {

class log_sum_exp_vv_vari : public op_vv_vari {
 public:
  log_sum_exp_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(log_sum_exp(avi->val_, bvi->val_), avi, bvi) {}
  void chain() {
    avi_->adj_ += adj_ * inv_logit(avi_->val_ - bvi_->val_);
    bvi_->adj_ += adj_ * inv_logit(bvi_->val_ - avi_->val_);
  }
};
class log_sum_exp_vd_vari : public op_vd_vari {
 public:
  log_sum_exp_vd_vari(vari* avi, double b)
      : op_vd_vari(log_sum_exp(avi->val_, b), avi, b) {}
  void chain() {
    if (val_ == NEGATIVE_INFTY) {
      avi_->adj_ += adj_;
    } else {
      avi_->adj_ += adj_ * inv_logit(avi_->val_ - bd_);
    }
  }
};
}  // namespace internal

/**
 * Returns the log sum of exponentials.
 */
inline var log_sum_exp(const var& a, const var& b) {
  return var(new internal::log_sum_exp_vv_vari(a.vi_, b.vi_));
}
/**
 * Returns the log sum of exponentials.
 */
inline var log_sum_exp(const var& a, double b) {
  return var(new internal::log_sum_exp_vd_vari(a.vi_, b));
}
/**
 * Returns the log sum of exponentials.
 */
inline var log_sum_exp(double a, const var& b) {
  return var(new internal::log_sum_exp_vd_vari(b.vi_, a));
}

/**
 * Returns the log sum of exponentials of the input.
 *
 * @tparam T A type inheriting from EigenBase with scalar type var
 * @param v input
 */
template <typename T, require_eigen_st<is_var, T>* = nullptr,
          require_not_var_matrix_t<T>* = nullptr>
inline var log_sum_exp(const T& v) {
  //// cut: each piece's own log_sum_exp, shifted by the largest value M (a constant: the result does not depend
  //// on it), so that M + log(sum of exp(log_sum_exp(piece) - M)) is the log_sum_exp of every row. M +inf or
  //// -inf is the call's value: the pieces whose largest value is M (or NaN) give it, with their derivatives
  //// exp(row - M) as Stan's (0, or NaN at a row of M). A piece that adds nothing gives 0 and makes no node
  //// (a node of Stan's own with no adjoint would still give its rows 0 * NaN in the sweep of the piece)
  if (nico::chunked_var::nico_takes_over(v)) {
    const double M = nico::chunked_var::nico_max_of_the_values(v);
    var of_the_pieces = nico::chunked_var::nico_close_rowwise([M](const auto& v_) {
      const double largest = v_.val().template maxCoeff<Eigen::PropagateNaN>();
      if (std::isfinite(M)) {
        if (largest == NEGATIVE_INFTY) return var(0.0);
        return stan::math::exp(stan::math::log_sum_exp(v_) - M);
      }
      if (largest == M || std::isnan(largest)) return stan::math::log_sum_exp(v_);
      return var(0.0);
    }, v);
    if (!std::isfinite(M)) return of_the_pieces;
    return M + stan::math::log(of_the_pieces);
  }
  arena_t<decltype(v)> arena_v = v;
  arena_t<decltype(v.val())> arena_v_val = arena_v.val();
  var res = log_sum_exp(arena_v_val);

  reverse_pass_callback([arena_v, arena_v_val, res]() mutable {
    arena_v.adj()
        += res.adj() * (arena_v_val.array().val() - res.val()).exp().matrix();
  });

  return res;
}

/**
 * Returns the log sum of exponentials of the input.
 *
 * @tparam T A `var_value` with an input vector or matrix
 * @param x input
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline var log_sum_exp(const T& x) {
  return make_callback_vari(log_sum_exp(x.val()), [x](const auto& res) mutable {
    x.adj() += res.adj() * (x.val().array().val() - res.val()).exp().matrix();
  });
}

/**
 * Returns the log sum of exponentials.
 *
 * @tparam T Type of input vector or matrix.
 * @param x matrix
 */
template <typename T, require_std_vector_st<is_var, T>* = nullptr>
inline auto log_sum_exp(const T& x) {
  return apply_vector_unary<T>::reduce(
      x, [](const auto& v) { return log_sum_exp(v); });
}

}  // namespace math
}  // namespace stan
#endif
