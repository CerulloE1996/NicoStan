#ifndef STAN_MATH_REV_FUN_GAMMA_Q_HPP
#define STAN_MATH_REV_FUN_GAMMA_Q_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/digamma.hpp>
#include <stan/math/rev/fun/tgamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>

#include <boost/math/special_functions/gamma.hpp>

namespace stan {
namespace math {

namespace internal {
class gamma_q_vv_vari : public op_vv_vari {
 public:
  gamma_q_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(gamma_q(avi->val_, bvi->val_), avi, bvi) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
    const double av = avi_->val_;
    const double bv = bvi_->val_;
    avi_->adj_ += adj_ * grad_reg_inc_gamma(av, bv, tgamma(av), digamma(av));
    bvi_->adj_ -= adj_ * boost::math::gamma_p_derivative(av, bv);
#else
    avi_->adj_ += adj_
                  * grad_reg_inc_gamma(avi_->val_, bvi_->val_,
                                       tgamma(avi_->val_), digamma(avi_->val_));
    bvi_->adj_
        -= adj_ * boost::math::gamma_p_derivative(avi_->val_, bvi_->val_);
#endif
  }
};

class gamma_q_vd_vari : public op_vd_vari {
 public:
  gamma_q_vd_vari(vari* avi, double b)
      : op_vd_vari(gamma_q(avi->val_, b), avi, b) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
    const double av = avi_->val_;
    avi_->adj_ += adj_ * grad_reg_inc_gamma(av, bd_, tgamma(av), digamma(av));
#else
    avi_->adj_ += adj_
                  * grad_reg_inc_gamma(avi_->val_, bd_, tgamma(avi_->val_),
                                       digamma(avi_->val_));
#endif
  }
};

class gamma_q_dv_vari : public op_dv_vari {
 public:
  gamma_q_dv_vari(double a, vari* bvi)
      : op_dv_vari(gamma_q(a, bvi->val_), a, bvi) {}
  void chain() {
#ifdef NICOSTAN_AUTO_CHUNKING
    if (adj_ == 0.0) {
      return;
    }
#endif
    bvi_->adj_ -= adj_ * boost::math::gamma_p_derivative(ad_, bvi_->val_);
  }
};
}  // namespace internal

inline var gamma_q(const var& a, const var& b) {
  return var(new internal::gamma_q_vv_vari(a.vi_, b.vi_));
}

inline var gamma_q(const var& a, double b) {
  return var(new internal::gamma_q_vd_vari(a.vi_, b));
}

inline var gamma_q(double a, const var& b) {
  return var(new internal::gamma_q_dv_vari(a, b.vi_));
}

}  // namespace math
}  // namespace stan
#endif
