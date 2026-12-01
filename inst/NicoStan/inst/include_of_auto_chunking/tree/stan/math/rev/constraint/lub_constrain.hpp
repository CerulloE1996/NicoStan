#ifndef STAN_MATH_REV_CONSTRAINT_LUB_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_LUB_CONSTRAIN_HPP

#include <stan/math/rev/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/rev/constraint/lb_constrain.hpp>
#include <stan/math/prim/constraint/lub_constrain.hpp>
#include <stan/math/rev/constraint/ub_constrain.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_constrain_run_by_chunks_declared.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the lower and upper-bounded scalar derived by
 * transforming the specified free scalar given the specified
 * lower and upper bounds.
 *
 * <p>The transform is the transformed and scaled inverse logit,
 *
 * <p>\f$f(x) = L + (U - L) \mbox{logit}^{-1}(x)\f$
 *
 * @tparam T Scalar.
 * @tparam L Scalar.
 * @tparam U Scalar.
 * @param[in] x Free scalar to transform.
 * @param[in] lb Lower bound.
 * @param[in] ub Upper bound.
 * @return Lower- and upper-bounded scalar derived from transforming
 *   the free scalar.
 * @throw std::domain_error if ub <= lb
 */
template <typename T, typename L, typename U,
          require_all_stan_scalar_t<T, L, U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub) {
  using std::exp;
  const auto lb_val = value_of(lb);
  const auto ub_val = value_of(ub);
  const bool is_lb_inf = lb_val == NEGATIVE_INFTY;
  const bool is_ub_inf = ub_val == INFTY;
  if (unlikely(is_ub_inf && is_lb_inf)) {
    return identity_constrain(x, ub, lb);
  } else if (unlikely(is_ub_inf)) {
    return lb_constrain(identity_constrain(x, ub), lb);
  } else if (unlikely(is_lb_inf)) {
    return ub_constrain(identity_constrain(x, lb), ub);
  } else {
    check_less("lub_constrain", "lb", lb_val, ub_val);
    auto diff = ub_val - lb_val;
    double inv_logit_x = inv_logit(value_of(x));
    return make_callback_var(
        diff * inv_logit_x + lb_val,
        [x, ub, lb, diff, inv_logit_x](auto& vi) mutable {
          if (!is_constant<T>::value) {
            forward_as<var>(x).adj()
                += vi.adj() * diff * inv_logit_x * (1.0 - inv_logit_x);
          }
          if (!is_constant<L>::value) {
            forward_as<var>(lb).adj() += vi.adj() * (1.0 - inv_logit_x);
          }
          if (!is_constant<U>::value) {
            forward_as<var>(ub).adj() += vi.adj() * inv_logit_x;
          }
        });
  }
}

/**
 * Return the lower- and upper-bounded scalar derived by
 * transforming the specified free scalar given the specified
 * lower and upper bounds and increment the specified log
 * density with the log absolute Jacobian determinant.
 *
 * <p>The transform is as defined in
 * <code>lub_constrain(T, double, double)</code>.  The log absolute
 * Jacobian determinant is given by
 *
 * <p>\f$\log \left| \frac{d}{dx} \left(
 *                L + (U-L) \mbox{logit}^{-1}(x) \right)
 *            \right|\f$
 *
 * <p>\f$ {} = \log |
 *         (U-L)
 *         \, (\mbox{logit}^{-1}(x))
 *         \, (1 - \mbox{logit}^{-1}(x)) |\f$
 *
 * <p>\f$ {} = \log (U - L) + \log (\mbox{logit}^{-1}(x))
 *                          + \log (1 - \mbox{logit}^{-1}(x))\f$
 *
 * @tparam T Scalar.
 * @tparam L Scalar.
 * @tparam U Scalar.
 * @param[in] x Free scalar to transform.
 * @param[in] lb Lower bound.
 * @param[in] ub Upper bound.
 * @param[in,out] lp Log probability scalar reference.
 * @return Lower- and upper-bounded scalar derived from transforming
 *   the free scalar.
 * @throw std::domain_error if ub <= lb
 */
template <typename T, typename L, typename U,
          require_all_stan_scalar_t<T, L, U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub,
                          return_type_t<T, L, U>& lp) {
  using std::exp;
  const auto lb_val = value_of(lb);
  const auto ub_val = value_of(ub);
  const bool is_lb_inf = lb_val == NEGATIVE_INFTY;
  const bool is_ub_inf = ub_val == INFTY;
  if (unlikely(is_ub_inf && is_lb_inf)) {
    return identity_constrain(x, ub, lb);
  } else if (unlikely(is_ub_inf)) {
    return lb_constrain(identity_constrain(x, ub), lb, lp);
  } else if (unlikely(is_lb_inf)) {
    return ub_constrain(identity_constrain(x, lb), ub, lp);
  } else {
    check_less("lub_constrain", "lb", lb_val, ub_val);
    auto neg_abs_x = -abs(value_of(x));
    auto diff = ub_val - lb_val;
    double inv_logit_x = inv_logit(value_of(x));
    lp += (log(diff) + (neg_abs_x - (2.0 * log1p_exp(neg_abs_x))));
    return make_callback_var(
        diff * inv_logit_x + lb_val,
        [x, ub, lb, diff, lp, inv_logit_x](auto& vi) mutable {
          if (!is_constant<T>::value) {
            forward_as<var>(x).adj()
                += vi.adj() * diff * inv_logit_x * (1.0 - inv_logit_x)
                   + lp.adj() * (1.0 - 2.0 * inv_logit_x);
          }
          if (!is_constant<L>::value && !is_constant<U>::value) {
            const auto one_over_diff = 1.0 / diff;
            forward_as<var>(lb).adj()
                += vi.adj() * (1.0 - inv_logit_x) + -one_over_diff * lp.adj();
            forward_as<var>(ub).adj()
                += vi.adj() * inv_logit_x + one_over_diff * lp.adj();
          } else if (!is_constant<L>::value) {
            forward_as<var>(lb).adj()
                += vi.adj() * (1.0 - inv_logit_x) + (-1.0 / diff) * lp.adj();
          } else if (!is_constant<U>::value) {
            forward_as<var>(ub).adj()
                += vi.adj() * inv_logit_x + (1.0 / diff) * lp.adj();
          }
        });
  }
}

/**
 * Specialization for Eigen matrix and scalar bounds.
 */
template <typename T, typename L, typename U, require_matrix_t<T>* = nullptr,
          require_all_stan_scalar_t<L, U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars with finite lower and upper bounds of numbers: Stan's own lub_constrain chunk by chunk,
  ////  functions/lub_constrain.hpp, no lp; stock's check_less first, as below)
  if constexpr ((std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                 || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value)
                && std::is_arithmetic<std::decay_t<L>>::value && std::is_arithmetic<std::decay_t<U>>::value) {
    if (static_cast<double>(lb) != NEGATIVE_INFTY && static_cast<double>(ub) != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_less("lub_constrain", "lb", static_cast<double>(lb), static_cast<double>(ub));
      return ::nico::chunked_functions::lub_constrain_by_chunks<false>(static_cast<double>(lb),
                                                                      static_cast<double>(ub), x, nullptr);
    }
  }
  //// (#3 26 Nov: a matrix of vars that holds its own vars (not held by the engine in columns or rows), the same
  ////  route over its elements column-major; the matrix it returns is held over the two stores of the evaluation)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, -1>>::value
                && std::is_arithmetic<std::decay_t<L>>::value && std::is_arithmetic<std::decay_t<U>>::value) {
    //// (the storage of a plain matrix of vars, ac::var_matrix_storage; a gp-tagged matrix is held in columns, so
    ////  !nico_in_columns() already rules it out, operations_piece_01.hpp 13-16)
    const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<var_value<double>, -1, -1, -1, 0>&>(x);
    if (static_cast<double>(lb) != NEGATIVE_INFTY && static_cast<double>(ub) != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
      check_less("lub_constrain", "lb", static_cast<double>(lb), static_cast<double>(ub));
      return ::nico::chunked_functions::lub_constrain_by_chunks<false>(static_cast<double>(lb),
                                                                      static_cast<double>(ub), x, nullptr);
    }
  }
  if constexpr ((std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                 || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value)
                && !stan::is_constant_all<L, U>::value) {
    const double lb_v = stan::math::value_of(lb);
    const double ub_v = stan::math::value_of(ub);
    if (lb_v != NEGATIVE_INFTY && ub_v != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_less("lub_constrain", "lb", lb_v, ub_v);
      return ::nico::chunked_functions::lub_constrain_with_var_bounds_by_chunks<false>(lb, ub, x, nullptr);
    }
  }
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                && !stan::is_constant_all<L, U>::value) {
    const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<var_value<double>, -1, -1, -1, 0>&>(x);
    const double lb_v = stan::math::value_of(lb);
    const double ub_v = stan::math::value_of(ub);
    if (lb_v != NEGATIVE_INFTY && ub_v != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
      check_less("lub_constrain", "lb", lb_v, ub_v);
      return ::nico::chunked_functions::lub_constrain_with_var_bounds_by_chunks<false>(lb, ub, x, nullptr);
    }
  }
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  const auto lb_val = value_of(lb);
  const auto ub_val = value_of(ub);
  const bool is_lb_inf = lb_val == NEGATIVE_INFTY;
  const bool is_ub_inf = ub_val == INFTY;
  if (unlikely(is_ub_inf && is_lb_inf)) {
    return ret_type(identity_constrain(x, ub, lb));
  } else if (unlikely(is_ub_inf)) {
    return ret_type(lb_constrain(identity_constrain(x, ub), lb));
  } else if (unlikely(is_lb_inf)) {
    return ret_type(ub_constrain(identity_constrain(x, lb), ub));
  } else {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the
    ////  infinite-bound branches above go to lb_constrain / ub_constrain, which carry their own routes and stops)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "lub_constrain", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
    arena_t<T> arena_x = x;
    check_less("lub_constrain", "lb", lb_val, ub_val);
    const auto diff = ub_val - lb_val;
    auto inv_logit_x = to_arena(inv_logit(arena_x.val().array()));
    arena_t<ret_type> ret = diff * inv_logit_x + lb_val;
    reverse_pass_callback([arena_x, ub, lb, ret, diff, inv_logit_x]() mutable {
      if (!is_constant<T>::value) {
        using T_var = arena_t<promote_scalar_t<var, T>>;
        forward_as<T_var>(arena_x).adj().array()
            += ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x);
      }
      if (!is_constant<L>::value) {
        forward_as<var>(lb).adj()
            += (ret.adj().array() * (1.0 - inv_logit_x)).sum();
      }
      if (!is_constant<U>::value) {
        forward_as<var>(ub).adj() += (ret.adj().array() * inv_logit_x).sum();
      }
    });
    return ret_type(ret);
  }
}

/**
 * Specialization for Eigen matrix and scalar bounds plus lp.
 */
template <typename T, typename L, typename U, require_matrix_t<T>* = nullptr,
          require_all_stan_scalar_t<L, U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub,
                          return_type_t<T, L, U>& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars with finite lower and upper bounds of numbers: Stan's own lub_constrain chunk by chunk,
  ////  functions/lub_constrain.hpp, its Jacobian terms added into lp; stock's check_less first, as below)
  if constexpr ((std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                 || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value)
                && std::is_arithmetic<std::decay_t<L>>::value && std::is_arithmetic<std::decay_t<U>>::value) {
    if (static_cast<double>(lb) != NEGATIVE_INFTY && static_cast<double>(ub) != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_less("lub_constrain", "lb", static_cast<double>(lb), static_cast<double>(ub));
      return ::nico::chunked_functions::lub_constrain_by_chunks<true>(static_cast<double>(lb),
                                                                     static_cast<double>(ub), x, &lp);
    }
  }
  //// (#3 26 Nov: a matrix of vars that holds its own vars, the same route, its Jacobian terms added into lp)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, -1>>::value
                && std::is_arithmetic<std::decay_t<L>>::value && std::is_arithmetic<std::decay_t<U>>::value) {
    //// (as in the overload without lp: a plain matrix of vars' storage, never one held in columns or rows)
    const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<var_value<double>, -1, -1, -1, 0>&>(x);
    if (static_cast<double>(lb) != NEGATIVE_INFTY && static_cast<double>(ub) != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
      check_less("lub_constrain", "lb", static_cast<double>(lb), static_cast<double>(ub));
      return ::nico::chunked_functions::lub_constrain_by_chunks<true>(static_cast<double>(lb),
                                                                     static_cast<double>(ub), x, &lp);
    }
  }
  if constexpr ((std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                 || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value)
                && !stan::is_constant_all<L, U>::value) {
    const double lb_v = stan::math::value_of(lb);
    const double ub_v = stan::math::value_of(ub);
    if (lb_v != NEGATIVE_INFTY && ub_v != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_less("lub_constrain", "lb", lb_v, ub_v);
      return ::nico::chunked_functions::lub_constrain_with_var_bounds_by_chunks<true>(lb, ub, x, &lp);
    }
  }
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, -1>>::value
                && !stan::is_constant_all<L, U>::value) {
    const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<var_value<double>, -1, -1, -1, 0>&>(x);
    const double lb_v = stan::math::value_of(lb);
    const double ub_v = stan::math::value_of(ub);
    if (lb_v != NEGATIVE_INFTY && ub_v != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && !storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
      check_less("lub_constrain", "lb", lb_v, ub_v);
      return ::nico::chunked_functions::lub_constrain_with_var_bounds_by_chunks<true>(lb, ub, x, &lp);
    }
  }
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  const auto lb_val = value_of(lb);
  const auto ub_val = value_of(ub);
  const bool is_lb_inf = lb_val == NEGATIVE_INFTY;
  const bool is_ub_inf = ub_val == INFTY;
  if (unlikely(is_ub_inf && is_lb_inf)) {
    return ret_type(identity_constrain(x, ub, lb));
  } else if (unlikely(is_ub_inf)) {
    return ret_type(lb_constrain(identity_constrain(x, ub), lb, lp));
  } else if (unlikely(is_lb_inf)) {
    return ret_type(ub_constrain(identity_constrain(x, lb), ub, lp));
  } else {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; the
    ////  infinite-bound branches above go to lb_constrain / ub_constrain, which carry their own routes and stops)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "lub_constrain", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
    check_less("lub_constrain", "lb", lb_val, ub_val);
    arena_t<T> arena_x = x;
    auto neg_abs_x = to_arena(-(value_of(arena_x).array()).abs());
    auto diff = ub_val - lb_val;
    lp += (log(diff) + (neg_abs_x - (2.0 * log1p_exp(neg_abs_x)))).sum();
    auto inv_logit_x = to_arena(inv_logit(value_of(arena_x).array()));
    arena_t<ret_type> ret = diff * inv_logit_x + lb_val;
    reverse_pass_callback(
        [arena_x, ub, lb, ret, lp, diff, inv_logit_x]() mutable {
          if (!is_constant<T>::value) {
            forward_as<arena_t<promote_scalar_t<var, T>>>(arena_x).adj().array()
                += ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x)
                   + lp.adj() * (1.0 - 2.0 * inv_logit_x);
          }
          if (!is_constant<L>::value && !is_constant<U>::value) {
            const auto lp_calc = lp.adj() * ret.size();
            const auto one_over_diff = 1.0 / diff;
            forward_as<var>(lb).adj()
                += (ret.adj().array() * (1.0 - inv_logit_x)).sum()
                   + -one_over_diff * lp_calc;
            forward_as<var>(ub).adj() += (ret.adj().array() * inv_logit_x).sum()
                                         + one_over_diff * lp_calc;
          } else if (!is_constant<L>::value) {
            forward_as<var>(lb).adj()
                += (ret.adj().array() * (1.0 - inv_logit_x)).sum()
                   + -(1.0 / diff) * lp.adj() * ret.size();
          } else if (!is_constant<U>::value) {
            forward_as<var>(ub).adj() += (ret.adj().array() * inv_logit_x).sum()
                                         + (1.0 / diff) * lp.adj() * ret.size();
          }
        });
    return ret_type(ret);
  }
}

/**
 * Specialization for Eigen matrix with matrix lower bound and scalar upper
 * bound.
 */
template <typename T, typename L, typename U,
          require_all_matrix_t<T, L>* = nullptr,
          require_stan_scalar_t<U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, 1>>::value
                && std::is_same<value_type_t<L>, double>::value
                && std::is_arithmetic<std::decay_t<U>>::value) {
    if (static_cast<double>(ub) != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_matching_dims("lub_constrain", "x", x, "lb", lb);
      const double ub_d = static_cast<double>(ub);
      for (long i = 0; i < static_cast<long>(x.size()); i++) {
        check_less("lub_constrain", "lb", static_cast<double>(lb.coeff(i)), ub_d);
      }
      return ::nico::chunked_functions::elementwise_constrain_by_chunks<false>(::nico::chunked_functions::lub_constrain_with_lb_vec_ub_scalar_run_by_chunks<L>{lb, ub_d},
                                                                               x,
                                                                               nullptr);
    }
  }
  //// (no chunked route for a matrix of bounds yet: Stan's own whole body never runs above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain", static_cast<long>(x.size()));
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  const auto ub_val = value_of(ub);
  const bool is_ub_inf = ub_val == INFTY;
  if (unlikely(is_ub_inf)) {
    return eval(lb_constrain(identity_constrain(x, ub), lb));
  } else {
    arena_t<T> arena_x = x;
    arena_t<L> arena_lb = lb;
    const auto lb_val = value_of(arena_lb).array().eval();
    check_less("lub_constrain", "lb", lb_val, ub_val);
    auto is_lb_inf = to_arena((lb_val == NEGATIVE_INFTY));
    auto diff = to_arena(ub_val - lb_val);
    auto inv_logit_x = to_arena(inv_logit(value_of(arena_x).array()));
    arena_t<ret_type> ret = (is_lb_inf).select(
        ub_val - value_of(arena_x).array().exp(), diff * inv_logit_x + lb_val);
    reverse_pass_callback([arena_x, ub, arena_lb, ret, diff, inv_logit_x,
                           is_lb_inf]() mutable {
      using T_var = arena_t<promote_scalar_t<var, T>>;
      using L_var = arena_t<promote_scalar_t<var, L>>;
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array() += (is_lb_inf).select(
            ret.adj().array() * -value_of(arena_x).array().exp(),
            ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x));
      }
      if (!is_constant<U>::value) {
        forward_as<var>(ub).adj()
            += (is_lb_inf)
                   .select(ret.adj().array(), ret.adj().array() * inv_logit_x)
                   .sum();
      }
      if (!is_constant<L>::value) {
        forward_as<L_var>(arena_lb).adj().array()
            += (is_lb_inf).select(0, ret.adj().array() * (1.0 - inv_logit_x));
      }
    });
    return ret_type(ret);
  }
}

/**
 * Specialization for Eigen matrix with matrix lower bound and scalar upper
 * bound plus lp.
 */
template <typename T, typename L, typename U,
          require_all_matrix_t<T, L>* = nullptr,
          require_stan_scalar_t<U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub,
                          std::decay_t<return_type_t<T, L, U>>& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, 1>>::value
                && std::is_same<value_type_t<L>, double>::value
                && std::is_arithmetic<std::decay_t<U>>::value) {
    if (static_cast<double>(ub) != INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_matching_dims("lub_constrain", "x", x, "lb", lb);
      const double ub_d = static_cast<double>(ub);
      for (long i = 0; i < static_cast<long>(x.size()); i++) {
        check_less("lub_constrain", "lb", static_cast<double>(lb.coeff(i)), ub_d);
      }
      return ::nico::chunked_functions::elementwise_constrain_by_chunks<true>(::nico::chunked_functions::lub_constrain_with_lb_vec_ub_scalar_run_by_chunks<L>{lb, ub_d},
                                                                              x,
                                                                              &lp);
    }
  }
  //// (no chunked route for a matrix of bounds yet: Stan's own whole body never runs above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain", static_cast<long>(x.size()));
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  const auto ub_val = value_of(ub);
  const bool is_ub_inf = ub_val == INFTY;
  if (unlikely(is_ub_inf)) {
    return ret_type(lb_constrain(identity_constrain(x, ub), lb, lp));
  } else {
    arena_t<T> arena_x = x;
    arena_t<L> arena_lb = lb;
    const auto arena_x_val = to_arena(value_of(arena_x).array());
    const auto lb_val = value_of(arena_lb).array().eval();
    check_less("lub_constrain", "lb", lb_val, ub_val);
    auto is_lb_inf = to_arena((lb_val == NEGATIVE_INFTY));
    auto diff = to_arena(ub_val - lb_val);
    auto neg_abs_x = to_arena(-arena_x_val.abs());
    auto inv_logit_x = to_arena(inv_logit(arena_x_val));
    arena_t<ret_type> ret = (is_lb_inf).select(ub_val - arena_x_val.exp(),
                                               diff * inv_logit_x + lb_val);
    lp += (is_lb_inf)
              .select(arena_x_val,
                      log(diff) + (neg_abs_x - (2.0 * log1p_exp(neg_abs_x))))
              .sum();
    reverse_pass_callback([arena_x, arena_x_val, ub, arena_lb, ret, lp, diff,
                           inv_logit_x, is_lb_inf]() mutable {
      using T_var = arena_t<promote_scalar_t<var, T>>;
      using L_var = arena_t<promote_scalar_t<var, L>>;
      const auto lp_adj = lp.adj();
      if (!is_constant<T>::value) {
        const auto x_sign = arena_x_val.sign().eval();
        forward_as<T_var>(arena_x).adj().array() += (is_lb_inf).select(
            ret.adj().array() * -arena_x_val.exp() + lp_adj,
            ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x)
                + lp.adj() * (1.0 - 2.0 * inv_logit_x));
      }
      if (!is_constant<L>::value) {
        forward_as<L_var>(arena_lb).adj().array()
            += (is_lb_inf).select(0, ret.adj().array() * (1.0 - inv_logit_x)
                                         + -(1.0 / diff) * lp_adj);
      }
      if (!is_constant<U>::value) {
        forward_as<var>(ub).adj()
            += (is_lb_inf)
                   .select(ret.adj().array(), ret.adj().array() * inv_logit_x
                                                  + (1.0 / diff) * lp_adj)
                   .sum();
      }
    });
    return ret_type(ret);
  }
}

/**
 * Specialization for Eigen matrix with scalar lower bound and matrix upper
 * bound.
 */
template <typename T, typename L, typename U,
          require_all_matrix_t<T, U>* = nullptr,
          require_stan_scalar_t<L>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, 1>>::value
                && std::is_arithmetic<std::decay_t<L>>::value
                && std::is_same<value_type_t<U>, double>::value) {
    if (static_cast<double>(lb) != NEGATIVE_INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_matching_dims("lub_constrain", "x", x, "ub", ub);
      const double lb_d = static_cast<double>(lb);
      for (long i = 0; i < static_cast<long>(x.size()); i++) {
        check_less("lub_constrain", "lb", lb_d, static_cast<double>(ub.coeff(i)));
      }
      return ::nico::chunked_functions::elementwise_constrain_by_chunks<false>(::nico::chunked_functions::lub_constrain_with_lb_scalar_ub_vec_run_by_chunks<U>{lb_d, ub},
                                                                               x,
                                                                               nullptr);
    }
  }
  //// (no chunked route for a matrix of bounds yet: Stan's own whole body never runs above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain", static_cast<long>(x.size()));
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  const auto lb_val = value_of(lb);
  const bool is_lb_inf = lb_val == NEGATIVE_INFTY;
  if (unlikely(is_lb_inf)) {
    return eval(ub_constrain(identity_constrain(x, lb), ub));
  } else {
    arena_t<T> arena_x = x;
    auto arena_x_val = to_arena(value_of(arena_x));
    arena_t<U> arena_ub = ub;
    const auto ub_val = value_of(arena_ub).array().eval();
    check_less("lub_constrain", "lb", lb_val, ub_val);
    auto is_ub_inf = to_arena((ub_val == INFTY));
    auto diff = to_arena(ub_val - lb_val);
    auto inv_logit_x = to_arena(inv_logit(arena_x_val.array()));
    arena_t<ret_type> ret = (is_ub_inf).select(
        arena_x_val.array().exp() + lb_val, diff * inv_logit_x + lb_val);
    reverse_pass_callback([arena_x, arena_x_val, arena_ub, lb, ret, is_ub_inf,
                           inv_logit_x, diff]() mutable {
      using T_var = arena_t<promote_scalar_t<var, T>>;
      using U_var = arena_t<promote_scalar_t<var, U>>;
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array() += (is_ub_inf).select(
            ret.adj().array() * arena_x_val.array().exp(),
            ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x));
      }
      if (!is_constant<L>::value) {
        forward_as<var>(lb).adj()
            += (is_ub_inf)
                   .select(ret.adj().array(),
                           ret.adj().array() * (1.0 - inv_logit_x))
                   .sum();
      }
      if (!is_constant<U>::value) {
        forward_as<U_var>(arena_ub).adj().array()
            += (is_ub_inf).select(0, ret.adj().array() * inv_logit_x);
      }
    });
    return ret_type(ret);
  }
}

/**
 * Specialization for Eigen matrix with scalar lower bound and matrix upper
 * bound plus lp.
 */
template <typename T, typename L, typename U,
          require_all_matrix_t<T, U>* = nullptr,
          require_stan_scalar_t<L>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub,
                          std::decay_t<return_type_t<T, L, U>>& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, 1>>::value
                && std::is_arithmetic<std::decay_t<L>>::value
                && std::is_same<value_type_t<U>, double>::value) {
    if (static_cast<double>(lb) != NEGATIVE_INFTY
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      check_matching_dims("lub_constrain", "x", x, "ub", ub);
      const double lb_d = static_cast<double>(lb);
      for (long i = 0; i < static_cast<long>(x.size()); i++) {
        check_less("lub_constrain", "lb", lb_d, static_cast<double>(ub.coeff(i)));
      }
      return ::nico::chunked_functions::elementwise_constrain_by_chunks<true>(::nico::chunked_functions::lub_constrain_with_lb_scalar_ub_vec_run_by_chunks<U>{lb_d, ub},
                                                                              x,
                                                                              &lp);
    }
  }
  //// (no chunked route for a matrix of bounds yet: Stan's own whole body never runs above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain", static_cast<long>(x.size()));
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  const auto lb_val = value_of(lb);
  const bool is_lb_inf = lb_val == NEGATIVE_INFTY;
  if (unlikely(is_lb_inf)) {
    return eval(ub_constrain(identity_constrain(x, lb), ub, lp));
  } else {
    arena_t<T> arena_x = x;
    auto arena_x_val = to_arena(value_of(arena_x));
    arena_t<U> arena_ub = ub;
    const auto& ub_val = to_ref(value_of(arena_ub));
    check_less("lub_constrain", "lb", lb_val, ub_val);
    auto is_ub_inf = to_arena((ub_val.array() == INFTY));
    auto diff = to_arena(ub_val.array() - lb_val);
    auto neg_abs_x = to_arena(-(arena_x_val.array()).abs());
    lp += (is_ub_inf)
              .select(arena_x_val.array(),
                      log(diff) + (neg_abs_x - (2.0 * log1p_exp(neg_abs_x))))
              .sum();
    auto inv_logit_x = to_arena(inv_logit(arena_x_val.array()));
    arena_t<ret_type> ret = (is_ub_inf).select(
        arena_x_val.array().exp() + lb_val, diff * inv_logit_x + lb_val);
    reverse_pass_callback([arena_x, arena_x_val, diff, inv_logit_x, arena_ub,
                           lb, ret, lp, is_ub_inf]() mutable {
      using T_var = arena_t<promote_scalar_t<var, T>>;
      using U_var = arena_t<promote_scalar_t<var, U>>;
      const auto lp_adj = lp.adj();
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array() += (is_ub_inf).select(
            ret.adj().array() * arena_x_val.array().exp() + lp_adj,
            ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x)
                + lp.adj() * (1.0 - 2.0 * inv_logit_x));
      }
      if (!is_constant<L>::value) {
        forward_as<var>(lb).adj()
            += (is_ub_inf)
                   .select(ret.adj().array(),
                           ret.adj().array() * (1.0 - inv_logit_x)
                               + -(1.0 / diff) * lp_adj)
                   .sum();
      }
      if (!is_constant<U>::value) {
        forward_as<U_var>(arena_ub).adj().array() += (is_ub_inf).select(
            0, ret.adj().array() * inv_logit_x + (1.0 / diff) * lp_adj);
      }
    });
    return ret_type(ret);
  }
}

/**
 * Specialization for Eigen matrix and matrix bounds.
 */
template <typename T, typename L, typename U,
          require_all_matrix_t<T, L, U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (#3 26 Nov 07:4x: a column of vars, a column of number bounds each, the same length, none infinite: Stan's own
  ////  maths of this overload's is_none_inf branch (602-603) chunk by chunk, row i's bounds read where they are,
  ////  functions/lub_constrain.hpp; stock's check_less first, on each element's two bounds; no lp)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, 1>>::value
                && std::is_same<value_type_t<L>, double>::value && std::is_same<value_type_t<U>, double>::value
                && std::decay_t<L>::ColsAtCompileTime == 1 && std::decay_t<U>::ColsAtCompileTime == 1) {
    const long R = static_cast<long>(x.size());
    if (static_cast<long>(lb.size()) == R && static_cast<long>(ub.size()) == R
        && ::nico::chunked_functions::runs_by_chunks(R)
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      bool none_infinite = true;
      for (long i = 0; i < R && none_infinite; i++) {
        none_infinite = lb.coeff(i) != NEGATIVE_INFTY && ub.coeff(i) != INFTY;
      }
      if (none_infinite) {
        for (long i = 0; i < R; i++) {
          check_less("lub_constrain", "lb", static_cast<double>(lb.coeff(i)), static_cast<double>(ub.coeff(i)));
        }
        return ::nico::chunked_functions::elementwise_constrain_by_chunks<false>(
            ::nico::chunked_functions::lub_constrain_with_bounds_by_rows_run_by_chunks<std::decay_t<L>,
                                                                                     std::decay_t<U>>{lb, ub},
            x, nullptr);
      }
    }
  }
  //// (no chunked route for any other matrix of bounds yet: Stan's own whole body never runs above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain", static_cast<long>(x.size()));
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  arena_t<T> arena_x = x;
  auto arena_x_val = value_of(arena_x);
  arena_t<L> arena_lb = lb;
  arena_t<U> arena_ub = ub;
  auto lb_val = value_of(arena_lb).array();
  auto ub_val = value_of(arena_ub).array();
  check_less("lub_constrain", "lb", lb_val, ub_val);
  auto inv_logit_x = to_arena(inv_logit(arena_x_val.array()));
  auto is_lb_inf = to_arena((lb_val == NEGATIVE_INFTY));
  auto is_ub_inf = to_arena((ub_val == INFTY));
  auto is_lb_ub_inf = to_arena(is_lb_inf && is_ub_inf);
  auto diff = to_arena(ub_val - lb_val);
  // if both, identity, then lb_inf -> ub_constrain, then ub_inf -> lb_constrain
  arena_t<ret_type> ret
      = (is_lb_ub_inf)
            .select(arena_x_val.array(),
                    (is_lb_inf).select(
                        ub_val - arena_x.val().array().exp(),
                        (is_ub_inf).select(arena_x_val.array().exp() + lb_val,
                                           diff * inv_logit_x + lb_val)));
  reverse_pass_callback([arena_x, arena_x_val, inv_logit_x, arena_ub, arena_lb,
                         diff, ret, is_ub_inf, is_lb_inf,
                         is_lb_ub_inf]() mutable {
    using T_var = arena_t<promote_scalar_t<var, T>>;
    using L_var = arena_t<promote_scalar_t<var, L>>;
    using U_var = arena_t<promote_scalar_t<var, U>>;
    // The most likely case is neither of them are infinity
    const bool is_none_inf = !(is_lb_inf.any() || is_ub_inf.any());
    if (is_none_inf) {
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array()
            += ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x);
      }
      if (!is_constant<L>::value) {
        forward_as<L_var>(arena_lb).adj().array()
            += ret.adj().array() * (1.0 - inv_logit_x);
      }
      if (!is_constant<U>::value) {
        forward_as<U_var>(arena_ub).adj().array()
            += ret.adj().array() * inv_logit_x;
      }
    } else {
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array()
            += (is_lb_ub_inf)
                   .select(
                       ret.adj().array(),
                       (is_lb_inf).select(
                           ret.adj().array() * -arena_x_val.array().exp(),
                           (is_ub_inf).select(
                               ret.adj().array() * arena_x_val.array().exp(),
                               ret.adj().array() * diff * inv_logit_x
                                   * (1.0 - inv_logit_x))));
      }
      if (!is_constant<U>::value) {
        forward_as<U_var>(arena_ub).adj().array() += (is_ub_inf).select(
            0, (is_lb_inf).select(ret.adj().array(),
                                  ret.adj().array() * inv_logit_x));
      }
      if (!is_constant<L>::value) {
        forward_as<L_var>(arena_lb).adj().array() += (is_lb_inf).select(
            0, (is_ub_inf).select(ret.adj().array(),
                                  ret.adj().array() * (1.0 - inv_logit_x)));
      }
    }
  });
  return ret_type(ret);
}

/**
 * Specialization for Eigen matrix and matrix bounds plus lp.
 */
template <typename T, typename L, typename U,
          require_all_matrix_t<T, L, U>* = nullptr,
          require_var_t<return_type_t<T, L, U>>* = nullptr>
inline auto lub_constrain(const T& x, const L& lb, const U& ub,
                          return_type_t<T, L, U>& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (#3 26 Nov 07:4x: as in the overload without lp, Stan's own maths of the is_none_inf branch (695-697) chunk by
  ////  chunk, row i's Jacobian term log(diff_i) + (neg_abs_x - 2 log1p_exp(neg_abs_x)) added into lp (676-683))
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<var, -1, 1>>::value
                && std::is_same<value_type_t<L>, double>::value && std::is_same<value_type_t<U>, double>::value
                && std::decay_t<L>::ColsAtCompileTime == 1 && std::decay_t<U>::ColsAtCompileTime == 1) {
    const long R = static_cast<long>(x.size());
    if (static_cast<long>(lb.size()) == R && static_cast<long>(ub.size()) == R
        && ::nico::chunked_functions::runs_by_chunks(R)
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      bool none_infinite = true;
      for (long i = 0; i < R && none_infinite; i++) {
        none_infinite = lb.coeff(i) != NEGATIVE_INFTY && ub.coeff(i) != INFTY;
      }
      if (none_infinite) {
        for (long i = 0; i < R; i++) {
          check_less("lub_constrain", "lb", static_cast<double>(lb.coeff(i)), static_cast<double>(ub.coeff(i)));
        }
        return ::nico::chunked_functions::elementwise_constrain_by_chunks<true>(
            ::nico::chunked_functions::lub_constrain_with_bounds_by_rows_run_by_chunks<std::decay_t<L>,
                                                                                     std::decay_t<U>>{lb, ub},
            x, &lp);
      }
    }
  }
  //// (no chunked route for any other matrix of bounds yet: Stan's own whole body never runs above min(50, chunk_size))
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lub_constrain", static_cast<long>(x.size()));
#endif
  using std::exp;
  using ret_type = return_var_matrix_t<T, T, L, U>;
  arena_t<T> arena_x = x;
  auto arena_x_val = value_of(arena_x);
  arena_t<L> arena_lb = lb;
  arena_t<U> arena_ub = ub;
  auto lb_val = value_of(arena_lb).array();
  auto ub_val = value_of(arena_ub).array();
  check_less("lub_constrain", "lb", lb_val, ub_val);
  auto inv_logit_x = to_arena(inv_logit(arena_x_val.array()));
  auto is_lb_inf = to_arena((lb_val == NEGATIVE_INFTY));
  auto is_ub_inf = to_arena((ub_val == INFTY));
  auto is_lb_ub_inf = to_arena(is_lb_inf && is_ub_inf);
  auto diff = to_arena(ub_val - lb_val);
  // if both, identity, then lb_inf -> ub_constrain, then ub_inf -> lb_constrain
  arena_t<ret_type> ret
      = (is_lb_ub_inf)
            .select(arena_x_val.array(),
                    (is_lb_inf).select(
                        ub_val - arena_x.val().array().exp(),
                        (is_ub_inf).select(arena_x_val.array().exp() + lb_val,
                                           diff * inv_logit_x + lb_val)));
  auto neg_abs_x = to_arena(-(arena_x_val.array()).abs());
  lp += (is_lb_ub_inf)
            .select(
                0,
                (is_lb_inf || is_ub_inf)
                    .select(
                        arena_x_val.array(),
                        log(diff) + (neg_abs_x - (2.0 * log1p_exp(neg_abs_x)))))
            .sum();
  reverse_pass_callback([arena_x, arena_x_val, inv_logit_x, arena_ub, arena_lb,
                         diff, ret, is_ub_inf, is_lb_inf, is_lb_ub_inf,
                         lp]() mutable {
    using T_var = arena_t<promote_scalar_t<var, T>>;
    using L_var = arena_t<promote_scalar_t<var, L>>;
    using U_var = arena_t<promote_scalar_t<var, U>>;
    const auto lp_adj = lp.adj();
    // The most likely case is neither of them are infinity
    const bool is_none_inf = !(is_lb_inf.any() || is_ub_inf.any());
    if (is_none_inf) {
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array()
            += ret.adj().array() * diff * inv_logit_x * (1.0 - inv_logit_x)
               + lp.adj() * (1.0 - 2.0 * inv_logit_x);
      }
      if (!is_constant<L>::value) {
        forward_as<L_var>(arena_lb).adj().array()
            += ret.adj().array() * (1.0 - inv_logit_x) + -(1.0 / diff) * lp_adj;
      }
      if (!is_constant<U>::value) {
        forward_as<U_var>(arena_ub).adj().array()
            += ret.adj().array() * inv_logit_x + (1.0 / diff) * lp_adj;
      }
    } else {
      if (!is_constant<T>::value) {
        forward_as<T_var>(arena_x).adj().array()
            += (is_lb_ub_inf)
                   .select(
                       ret.adj().array(),
                       (is_lb_inf).select(
                           ret.adj().array() * -arena_x_val.array().exp()
                               + lp_adj,
                           (is_ub_inf).select(
                               ret.adj().array() * arena_x_val.array().exp()
                                   + lp_adj,
                               ret.adj().array() * diff * inv_logit_x
                                       * (1.0 - inv_logit_x)
                                   + lp.adj() * (1.0 - 2.0 * inv_logit_x))));
      }
      if (!is_constant<L>::value) {
        forward_as<L_var>(arena_lb).adj().array() += (is_lb_inf).select(
            0, (is_ub_inf).select(ret.adj().array(),
                                  ret.adj().array() * (1.0 - inv_logit_x)
                                      + -(1.0 / diff) * lp_adj));
      }
      if (!is_constant<U>::value) {
        forward_as<U_var>(arena_ub).adj().array() += (is_ub_inf).select(
            0, (is_lb_inf).select(
                   ret.adj().array(),
                   ret.adj().array() * inv_logit_x + (1.0 / diff) * lp_adj));
      }
    }
  });
  return ret_type(ret);
}

}  // namespace math
}  // namespace stan

#endif
