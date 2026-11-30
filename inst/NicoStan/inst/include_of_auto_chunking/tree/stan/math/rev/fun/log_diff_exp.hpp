#ifndef STAN_MATH_REV_FUN_LOG_DIFF_EXP_HPP
#define STAN_MATH_REV_FUN_LOG_DIFF_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/expm1.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>

namespace stan {
namespace math {

namespace internal {
class log_diff_exp_vv_vari : public op_vv_vari {
 public:
  log_diff_exp_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(log_diff_exp(avi->val_, bvi->val_), avi, bvi) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    avi_->adj_ -= adj_ / expm1(bvi_->val_ - avi_->val_);
    bvi_->adj_ -= adj_ / expm1(avi_->val_ - bvi_->val_);
  }
};
class log_diff_exp_vd_vari : public op_vd_vari {
 public:
  log_diff_exp_vd_vari(vari* avi, double b)
      : op_vd_vari(log_diff_exp(avi->val_, b), avi, b) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    if (val_ == NEGATIVE_INFTY) {
      avi_->adj_ += (bd_ == NEGATIVE_INFTY) ? adj_ : adj_ * INFTY;
    } else {
      avi_->adj_ -= adj_ / expm1(bd_ - avi_->val_);
    }
  }
};
class log_diff_exp_dv_vari : public op_dv_vari {
 public:
  log_diff_exp_dv_vari(double a, vari* bvi)
      : op_dv_vari(log_diff_exp(a, bvi->val_), a, bvi) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    if (val_ == NEGATIVE_INFTY) {
      bvi_->adj_ -= adj_ * INFTY;
    } else {
      bvi_->adj_ -= adj_ / expm1(ad_ - bvi_->val_);
    }
  }
};
}  // namespace internal

/**
 * Returns the log difference of the exponentiated arguments.
 *
 * @param[in] a First argument.
 * @param[in] b Second argument.
 * @return Log difference of the exponentiated arguments.
 */
inline var log_diff_exp(const var& a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_log_diff_exp>(a, b);
  }
  auto* const avi = a.vi_.plain();
  auto* const bvi = b.vi_.plain();
  const double av = avi->val_;
  const double bv = bvi->val_;
  if (std::isfinite(av) && std::isfinite(bv) && av > bv) {
    const double diff = bv - av;
    double out_v = 0.0;
    double da = 0.0;
    double db = 0.0;
    if (diff < -0.693147) {
      const double e = std::exp(diff);
      const double inv_1me = 1.0 / (1.0 - e);
      out_v = av + std::log1p(-e);
      da = inv_1me;
      db = -e * inv_1me;
    } else {
      const double em1 = std::expm1(diff);
      out_v = av + std::log(-em1);
      da = -1.0 / em1;
      db = -(1.0 + em1) / em1;
    }
    return make_callback_var(out_v, [avi, bvi, da, db](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * da;
      bvi->adj_ += vi.adj_ * db;
    });
  }
#endif
  return var(new internal::log_diff_exp_vv_vari(a.vi_, b.vi_));
}

/**
 * Returns the log difference of the exponentiated arguments.
 *
 * @param[in] a First argument.
 * @param[in] b Second argument.
 * @return Log difference of the exponentiated arguments.
 */
inline var log_diff_exp(const var& a, double b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_log_diff_exp>(a, b);
  }
  auto* const avi = a.vi_.plain();
  const double av = avi->val_;
  if (std::isfinite(av) && std::isfinite(b) && av > b) {
    const double diff = b - av;
    double out_v = 0.0;
    double da = 0.0;
    if (diff < -0.693147) {
      const double e = std::exp(diff);
      out_v = av + std::log1p(-e);
      da = 1.0 / (1.0 - e);
    } else {
      const double em1 = std::expm1(diff);
      out_v = av + std::log(-em1);
      da = -1.0 / em1;
    }
    return make_callback_var(out_v, [avi, da](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * da;
    });
  }
#endif
  return var(new internal::log_diff_exp_vd_vari(a.vi_, b));
}

/**
 * Returns the log difference of the exponentiated arguments.
 *
 * @param[in] a First argument.
 * @param[in] b Second argument.
 * @return Log difference of the exponentiated arguments.
 */
inline var log_diff_exp(double a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_log_diff_exp>(a, b);
  }
  auto* const bvi = b.vi_.plain();
  const double bv = bvi->val_;
  if (std::isfinite(a) && std::isfinite(bv) && a > bv) {
    const double diff = bv - a;
    double out_v = 0.0;
    double db = 0.0;
    if (diff < -0.693147) {
      const double e = std::exp(diff);
      out_v = a + std::log1p(-e);
      db = -e / (1.0 - e);
    } else {
      const double em1 = std::expm1(diff);
      out_v = a + std::log(-em1);
      db = -(1.0 + em1) / em1;
    }
    return make_callback_var(out_v, [bvi, db](auto& vi) noexcept {
      bvi->adj_ += vi.adj_ * db;
    });
  }
#endif
  return var(new internal::log_diff_exp_dv_vari(a, b.vi_));
}

}  // namespace math
}  // namespace stan
#endif
