#ifndef STAN_MATH_REV_FUN_LOG_INV_LOGIT_DIFF_HPP
#define STAN_MATH_REV_FUN_LOG_INV_LOGIT_DIFF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/expm1.hpp>
#include <stan/math/rev/fun/inv_logit.hpp>
#include <stan/math/rev/fun/inv.hpp>
#include <stan/math/prim/fun/log_inv_logit_diff.hpp>

namespace stan {
namespace math {

/**
 * Returns the natural logarithm of the difference of the
 * inverse logits of the specified arguments and its gradients.
 *
   \f[
     \mathrm{log\_inv\_logit\_diff}(x,y) =
      \ln\left(\frac{1}{1+\exp(-x)}-\frac{1}{1+\exp(-y)}\right)
   \f]

   \f[
    \frac{\partial }{\partial x} = -\frac{e^x}{e^y-e^x}-\frac{e^x}{e^x+1}
   \f]

   \f[
    \frac{\partial }{\partial x} = -\frac{e^y}{e^x-e^y}-\frac{e^y}{e^y+1}
   \f]
 *
 * @tparam T1 Type of x argument
 * @tparam T2 Type of y argument
 * @param a Argument
 * @param b Argument
 * @return Result of log difference of inverse logits of arguments
 *          and gradients
 */
namespace internal {
class log_inv_logit_diff_vv_vari : public op_vv_vari {
 public:
  log_inv_logit_diff_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(log_inv_logit_diff(avi->val_, bvi->val_), avi, bvi) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    avi_->adj_
        -= adj_ * (inv(expm1(bvi_->val_ - avi_->val_)) + inv_logit(avi_->val_));

    bvi_->adj_
        -= adj_ * (inv(expm1(avi_->val_ - bvi_->val_)) + inv_logit(bvi_->val_));
  }
};

class log_inv_logit_diff_vd_vari : public op_vd_vari {
 public:
  log_inv_logit_diff_vd_vari(vari* avi, double b)
      : op_vd_vari(log_inv_logit_diff(avi->val_, b), avi, b) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    avi_->adj_ -= adj_ * (inv(expm1(bd_ - avi_->val_)) + inv_logit(avi_->val_));
  }
};

class log_inv_logit_diff_dv_vari : public op_dv_vari {
 public:
  log_inv_logit_diff_dv_vari(double a, vari* bvi)
      : op_dv_vari(log_inv_logit_diff(a, bvi->val_), a, bvi) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    bvi_->adj_ -= adj_ * (inv(expm1(ad_ - bvi_->val_)) + inv_logit(bvi_->val_));
  }
};
}  // namespace internal

inline var log_inv_logit_diff(const var& a, double b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_log_inv_logit_diff>(a, b);
  }
  auto* const avi = a.vi_.plain();
  const double av = avi->val_;
  if (std::isfinite(av) && std::isfinite(b) && av > b) {
    const double ea = std::exp(-std::abs(av));
    const double eb = std::exp(-std::abs(b));
    const double l1pa = std::log1p(ea);
    const double l1pb = std::log1p(eb);
    const double log_il_a = (av >= 0.0) ? (-l1pa) : (av - l1pa);
    const double il_a = (av >= 0.0) ? (1.0 / (1.0 + ea)) : (ea / (1.0 + ea));
    const double log_1m_il_b = (b >= 0.0) ? (-b - l1pb) : (-l1pb);
    const double diff = b - av;
    double log1m_ed = 0.0;
    double inv_em1_ba = 0.0;
    if (diff < -0.693147) {
      const double ed = std::exp(diff);
      log1m_ed = std::log1p(-ed);
      inv_em1_ba = -1.0 / (1.0 - ed);
    } else {
      const double em1 = std::expm1(diff);
      log1m_ed = std::log(-em1);
      inv_em1_ba = 1.0 / em1;
    }
    const double out_v = log_il_a + log_1m_il_b + log1m_ed;
    const double da = -(inv_em1_ba + il_a);
    return make_callback_var(out_v, [avi, da](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * da;
    });
  }
#endif
  return var(new internal::log_inv_logit_diff_vd_vari(a.vi_, b));
}

inline var log_inv_logit_diff(const var& a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_log_inv_logit_diff>(a, b);
  }
  auto* const avi = a.vi_.plain();
  auto* const bvi = b.vi_.plain();
  const double av = avi->val_;
  const double bv = bvi->val_;
  if (std::isfinite(av) && std::isfinite(bv) && av > bv) {
    const double ea = std::exp(-std::abs(av));
    const double eb = std::exp(-std::abs(bv));
    const double l1pa = std::log1p(ea);
    const double l1pb = std::log1p(eb);
    const double log_il_a = (av >= 0.0) ? (-l1pa) : (av - l1pa);
    const double il_a = (av >= 0.0) ? (1.0 / (1.0 + ea)) : (ea / (1.0 + ea));
    const double log_1m_il_b = (bv >= 0.0) ? (-bv - l1pb) : (-l1pb);
    const double il_b = (bv >= 0.0) ? (1.0 / (1.0 + eb)) : (eb / (1.0 + eb));
    const double diff = bv - av;
    double log1m_ed = 0.0;
    double inv_em1_ba = 0.0;
    double inv_em1_ab = 0.0;
    if (diff < -0.693147) {
      const double ed = std::exp(diff);
      const double inv_1med = 1.0 / (1.0 - ed);
      log1m_ed = std::log1p(-ed);
      inv_em1_ba = -inv_1med;
      inv_em1_ab = ed * inv_1med;
    } else {
      const double em1 = std::expm1(diff);
      log1m_ed = std::log(-em1);
      inv_em1_ba = 1.0 / em1;
      inv_em1_ab = -(1.0 + em1) / em1;
    }
    const double out_v = log_il_a + log_1m_il_b + log1m_ed;
    const double da = -(inv_em1_ba + il_a);
    const double db = -(inv_em1_ab + il_b);
    return make_callback_var(out_v, [avi, bvi, da, db](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * da;
      bvi->adj_ += vi.adj_ * db;
    });
  }
#endif
  return var(new internal::log_inv_logit_diff_vv_vari(a.vi_, b.vi_));
}

inline var log_inv_logit_diff(double a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_log_inv_logit_diff>(a, b);
  }
  auto* const bvi = b.vi_.plain();
  const double bv = bvi->val_;
  if (std::isfinite(a) && std::isfinite(bv) && a > bv) {
    const double ea = std::exp(-std::abs(a));
    const double eb = std::exp(-std::abs(bv));
    const double l1pa = std::log1p(ea);
    const double l1pb = std::log1p(eb);
    const double log_il_a = (a >= 0.0) ? (-l1pa) : (a - l1pa);
    const double log_1m_il_b = (bv >= 0.0) ? (-bv - l1pb) : (-l1pb);
    const double il_b = (bv >= 0.0) ? (1.0 / (1.0 + eb)) : (eb / (1.0 + eb));
    const double diff = bv - a;
    double log1m_ed = 0.0;
    double inv_em1_ab = 0.0;
    if (diff < -0.693147) {
      const double ed = std::exp(diff);
      log1m_ed = std::log1p(-ed);
      inv_em1_ab = ed / (1.0 - ed);
    } else {
      const double em1 = std::expm1(diff);
      log1m_ed = std::log(-em1);
      inv_em1_ab = -(1.0 + em1) / em1;
    }
    const double out_v = log_il_a + log_1m_il_b + log1m_ed;
    const double db = -(inv_em1_ab + il_b);
    return make_callback_var(out_v, [bvi, db](auto& vi) noexcept {
      bvi->adj_ += vi.adj_ * db;
    });
  }
#endif
  return var(new internal::log_inv_logit_diff_dv_vari(a, b.vi_));
}

}  // namespace math
}  // namespace stan
#endif
