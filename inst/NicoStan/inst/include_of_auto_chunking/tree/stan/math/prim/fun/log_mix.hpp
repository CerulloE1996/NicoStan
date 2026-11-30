#ifndef STAN_MATH_PRIM_FUN_LOG_MIX_HPP
#define STAN_MATH_PRIM_FUN_LOG_MIX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <limits>
#include <type_traits>
#endif
#include <vector>
#include <cmath>

namespace stan {
namespace math {

/**
 * Return the log mixture density with specified mixing proportion
 * and log densities.
 *
 * \f[
 * \mbox{log\_mix}(\theta, \lambda_1, \lambda_2)
 * = \log \left( \theta \lambda_1 + (1 - \theta) \lambda_2 \right).
 * \f]
 *
 * @tparam T_theta type of mixing proportion - must be an arithmetic type
 * @tparam T_lambda1 type of first log density - must be an arithmetic type
 * @tparam T_lambda2 type of second log density - must be an arithmetic type
 * @param[in] theta mixing proportion in [0, 1].
 * @param[in] lambda1 first log density.
 * @param[in] lambda2 second log density.
 * @return log mixture of densities in specified proportion
 */
template <typename T_theta, typename T_lambda1, typename T_lambda2,
          require_all_arithmetic_t<T_theta, T_lambda1, T_lambda2>* = nullptr>
inline double log_mix(T_theta theta, T_lambda1 lambda1, T_lambda2 lambda2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> double {
#endif
  using std::log;
  check_not_nan("log_mix", "lambda1", lambda1);
  check_not_nan("log_mix", "lambda2", lambda2);
  check_bounded("log_mix", "theta", theta, 0, 1);
  return log_sum_exp(log(theta) + lambda1, log1m(theta) + lambda2);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(theta), decltype(lambda1), decltype(lambda2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_mix>(theta, lambda1, lambda2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_mix, false>(
          [](const auto&... nico_a) { return log_mix(nico_a...); }, theta, lambda1, lambda2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(theta), decltype(lambda1), decltype(lambda2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_mix(nico_a...); }(theta, lambda1, lambda2));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the log mixture density with specified mixing proportions
 * and log densities.
 *
 * \f[
 * \frac{\partial }{\partial p_x}
 * \log\left(\exp^{\log\left(p_1\right)+d_1}+\cdot\cdot\cdot+
 * \exp^{\log\left(p_n\right)+d_n}\right)
 * =\frac{e^{d_x}}{e^{d_1}p_1+\cdot\cdot\cdot+e^{d_m}p_m}
 * \f]
 *
 * \f[
 * \frac{\partial }{\partial d_x}
 * \log\left(\exp^{\log\left(p_1\right)+d_1}+\cdot\cdot\cdot+
 * \exp^{\log\left(p_n\right)+d_n}\right)
 * =\frac{e^{d_x}p_x}{e^{d_1}p_1+\cdot\cdot\cdot+e^{d_m}p_m}
 * \f]
 *
 * @tparam T_theta Type of theta. This can be a scalar, std vector or row/column
 * vector.
 * @tparam T_lam Type of lambda. This can be a scalar, std vector or row/column
 * vector.
 * @param theta std/row/col vector of mixing proportions in [0, 1].
 * @param lambda std/row/col vector of log densities.
 * @return log mixture of densities in specified proportion
 */
template <typename T_theta, typename T_lam,
          require_any_vector_t<T_theta, T_lam>* = nullptr>
return_type_t<T_theta, T_lam> log_mix(const T_theta& theta,
                                      const T_lam& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/log_mix.hpp: plain operands of min(49, chunk_size) rows or more
  ////  during an evaluation, each read by chunks; Stan's own checks first, its partials in the store of the evaluation)
  if constexpr (::nico::chunked_functions::log_mix_has_a_chunked_route<T_theta, T_lam>::value) {
    if (::nico::chunked_functions::log_mix_runs_by_chunks(theta, lambda)) {
      return ::nico::chunked_functions::log_mix_by_chunks(theta, lambda);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_theta, T_lam> {
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_mix", static_cast<long>(stan::math::max_size(theta, lambda)));
#endif
  static constexpr const char* function = "log_mix";
  using T_partials_return = partials_return_t<T_theta, T_lam>;
  using T_partials_vec =
      typename Eigen::Matrix<T_partials_return, -1, 1>;
  using T_theta_ref = ref_type_t<T_theta>;
  using T_lam_ref = ref_type_t<T_lam>;

  check_consistent_sizes(function, "theta", theta, "lambda", lambda);
  T_theta_ref theta_ref = theta;
  T_lam_ref lambda_ref = lambda;
  check_bounded(function, "theta", theta_ref, 0, 1);
  check_finite(function, "lambda", lambda_ref);
#ifdef NICOSTAN_AUTO_CHUNKING
  {
    const size_t N = stan::math::size(lambda_ref);
    //// (cut RC1: the small route's test holds N <= 48 itself, since the size test is false for any N whilst chunking
    ////  is off; its one array of 48, his limit, under the engine's own test; e_i = exp(lt_i - max) in place in lt)
    if (N > 0 && ((N <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)))
                  || (::nico::auto_chunking::buffers_go_on_the_arena()
                      && ::nico::auto_chunking::more_than_one_chunk()))) {
      using std::exp;
      using std::isfinite;
      using std::log;
      scalar_seq_view<T_theta_ref> theta_seq(theta_ref);
      scalar_seq_view<T_lam_ref> lam_seq(lambda_ref);
      T_partials_return logp;
      auto ops_partials = make_partials_propagator(theta_ref, lambda_ref);
      if (N <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N))) {
        if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48)) {
        std::array<T_partials_return, 48> lt_buf;
        T_partials_return* const e_buf = lt_buf.data();
        T_partials_return max_val = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < N; i++) {
          const T_partials_return term
              = log(value_of(theta_seq[i])) + value_of(lam_seq[i]);
          lt_buf[i] = term;
          if (term > max_val || std::isnan(term)) {
            max_val = term;
          }
        }
        T_partials_return sum_exp = 0.0;
        if (!isfinite(max_val)) {
          logp = max_val;
        } else {
          for (size_t i = 0; i < N; i++) {
            const T_partials_return ei = exp(lt_buf[i] - max_val);
            e_buf[i] = ei;
            sum_exp += ei;
          }
          logp = max_val + log(sum_exp);
        }
        if constexpr (!is_constant_all<T_lam, T_theta>::value) {
          const bool can_reuse = isfinite(max_val) && sum_exp > 0.0;
          const T_partials_return inv_sum = can_reuse ? (1.0 / sum_exp) : 0.0;
          T_partials_return sum_d_lam = 0.0;
          T_partials_return sum_d_theta = 0.0;
          for (size_t i = 0; i < N; i++) {
            const T_partials_return ti = value_of(theta_seq[i]);
            if (can_reuse && ti > 0.0) {
              const T_partials_return p_lam = e_buf[i] * inv_sum;
              if constexpr (!is_constant_all<T_lam>::value) {
                if constexpr (is_vector<T_lam>::value) {
                  partials<1>(ops_partials)[i] = p_lam;
                } else {
                  sum_d_lam += p_lam;
                }
              }
              if constexpr (!is_constant_all<T_theta>::value) {
                if constexpr (is_vector<T_theta>::value) {
                  partials<0>(ops_partials)[i] = p_lam / ti;
                } else {
                  sum_d_theta += p_lam / ti;
                }
              }
            } else {
              const T_partials_return td = exp(value_of(lam_seq[i]) - logp);
              if constexpr (!is_constant_all<T_lam>::value) {
                if constexpr (is_vector<T_lam>::value) {
                  partials<1>(ops_partials)[i] = td * ti;
                } else {
                  sum_d_lam += td * ti;
                }
              }
              if constexpr (!is_constant_all<T_theta>::value) {
                if constexpr (is_vector<T_theta>::value) {
                  partials<0>(ops_partials)[i] = td;
                } else {
                  sum_d_theta += td;
                }
              }
            }
          }
          if constexpr (!is_constant_all<T_lam>::value && !is_vector<T_lam>::value) {
            partials<1>(ops_partials)[0] = sum_d_lam;
          }
          if constexpr (!is_constant_all<T_theta>::value && !is_vector<T_theta>::value) {
            partials<0>(ops_partials)[0] = sum_d_theta;
          }
        }
        return ops_partials.build(logp);
        }
      }
      T_partials_return max_val = -std::numeric_limits<double>::infinity();
      for (size_t i = 0; i < N; i++) {
        const T_partials_return term
            = log(value_of(theta_seq[i])) + value_of(lam_seq[i]);
        if (term > max_val || std::isnan(term)) {
          max_val = term;
        }
      }
      if (!isfinite(max_val)) {
        logp = max_val;
      } else {
        T_partials_return sum_exp = 0.0;
        for (size_t i = 0; i < N; i++) {
          const T_partials_return term
              = log(value_of(theta_seq[i])) + value_of(lam_seq[i]);
          sum_exp += exp(term - max_val);
        }
        logp = max_val + log(sum_exp);
      }
      if constexpr (!is_constant_all<T_lam, T_theta>::value) {
        T_partials_return sum_d_lam = 0.0;
        T_partials_return sum_d_theta = 0.0;
        for (size_t i = 0; i < N; i++) {
          const T_partials_return td = exp(value_of(lam_seq[i]) - logp);
          if constexpr (!is_constant_all<T_lam>::value) {
            const T_partials_return pl = td * value_of(theta_seq[i]);
            if constexpr (is_vector<T_lam>::value) {
              partials<1>(ops_partials)[i] = pl;
            } else {
              sum_d_lam += pl;
            }
          }
          if constexpr (!is_constant_all<T_theta>::value) {
            if constexpr (is_vector<T_theta>::value) {
              partials<0>(ops_partials)[i] = td;
            } else {
              sum_d_theta += td;
            }
          }
        }
        if constexpr (!is_constant_all<T_lam>::value && !is_vector<T_lam>::value) {
          partials<1>(ops_partials)[0] = sum_d_lam;
        }
        if constexpr (!is_constant_all<T_theta>::value && !is_vector<T_theta>::value) {
          partials<0>(ops_partials)[0] = sum_d_theta;
        }
      }
      return ops_partials.build(logp);
    }
  }
#endif

  const auto& theta_dbl
      = to_ref(value_of(as_column_vector_or_scalar(theta_ref)));
  const auto& lam_dbl
      = to_ref(value_of(as_column_vector_or_scalar(lambda_ref)));

  T_partials_return logp = log_sum_exp(log(theta_dbl) + lam_dbl);

  auto ops_partials = make_partials_propagator(theta_ref, lambda_ref);
  if (!is_constant_all<T_lam, T_theta>::value) {
    T_partials_vec theta_deriv = (lam_dbl.array() - logp).exp();
    if (!is_constant_all<T_lam>::value) {
      partials<1>(ops_partials) = theta_deriv.cwiseProduct(theta_dbl);
    }
    if (!is_constant_all<T_theta>::value) {
      partials<0>(ops_partials) = std::move(theta_deriv);
    }
  }
  return ops_partials.build(logp);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(theta), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_mix>(theta, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_mix, false>(
          [](const auto&... nico_a) { return log_mix(nico_a...); }, theta, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(theta), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_mix(nico_a...); }(theta, lambda));
    } else {
      using v_t = return_type_t<T_theta, T_lam>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using arr_t = std::vector<v_t>;
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using darr_t = std::vector<double>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using dt_t = std::decay_t<T_theta>;
      using dl_t = std::decay_t<T_lam>;
      constexpr bool ts = std::is_arithmetic<dt_t>::value || std::is_same<dt_t, v_t>::value;
      constexpr bool ls = std::is_arithmetic<dl_t>::value || std::is_same<dl_t, v_t>::value;
      constexpr bool tv = std::is_same<dt_t, vec_t>::value || std::is_same<dt_t, rv_t>::value || std::is_same<dt_t, arr_t>::value;
      constexpr bool lv = std::is_same<dl_t, vec_t>::value || std::is_same<dl_t, rv_t>::value || std::is_same<dl_t, arr_t>::value;
      constexpr bool td = std::is_same<dt_t, dvec_t>::value || std::is_same<dt_t, drv_t>::value || std::is_same<dt_t, darr_t>::value;
      constexpr bool ld = std::is_same<dl_t, dvec_t>::value || std::is_same<dl_t, drv_t>::value || std::is_same<dl_t, darr_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        auto arr_ok = [](const auto& x) -> bool {
          using xt = std::decay_t<decltype(x)>;
          if constexpr (std::is_same<xt, arr_t>::value) {
            return ::nico::auto_chunking::is_a_held_op_array(x)
                   || ::nico::auto_chunking::is_a_nuisance_array(x);
          } else {
            return true;
          }
        };
        //// (cut BV1: a plain column by reference, never copied)
        auto as_col = [](const auto& x) -> decltype(auto) {
          using xt = std::decay_t<decltype(x)>;
          if constexpr (std::is_same<xt, vec_t>::value) {
            return (x);
          } else if constexpr (std::is_same<xt, rv_t>::value || std::is_same<xt, arr_t>::value) {
            return to_vector(x);
          } else {
            return dvec_map_t(x.data(), static_cast<Eigen::Index>(x.size()));
          }
        };
        if constexpr (ts && lv) {
          const Eigen::Index N = static_cast<Eigen::Index>(lambda.size());
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))
              && arr_ok(lambda) && value_of(theta) > 0.0 && value_of(theta) <= 1.0) {
            const auto& lam_v = as_col(lambda);
            const v_t lmin = min(lam_v);
            const v_t lmax = max(lam_v);
            if (std::isfinite(value_of(lmin)) && std::isfinite(value_of(lmax))) {
              const v_t lse = log_sum_exp(lam_v);
              if (std::isfinite(value_of(lse))) {
                return log(theta) + lse;
              }
            }
          }
        } else if constexpr (tv && ls) {
          const Eigen::Index N = static_cast<Eigen::Index>(theta.size());
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))
              && arr_ok(theta) && std::isfinite(value_of(lambda))) {
            const auto& th_v = as_col(theta);
            const v_t tmin = min(th_v);
            const v_t tmax = max(th_v);
            if (value_of(tmin) > 0.0 && value_of(tmax) <= 1.0) {
              const v_t res = log(sum(th_v)) + lambda;
              if (std::isfinite(value_of(res))) {
                return res;
              }
            }
          }
        } else if constexpr ((tv || td) && (lv || ld)) {
          const Eigen::Index N = static_cast<Eigen::Index>(lambda.size());
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) && static_cast<Eigen::Index>(theta.size()) == N
              && ::nico::auto_chunking::buffer_can_wait(N)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))
              && arr_ok(theta) && arr_ok(lambda)) {
            const auto& th_c = as_col(theta);
            const auto& lam_c = as_col(lambda);
            const double tmin_v = value_of(min(th_c));
            const double tmax_v = value_of(max(th_c));
            const double lmin_v = value_of(min(lam_c));
            const double lmax_v = value_of(max(lam_c));
            if (tmin_v > 0.0 && tmax_v <= 1.0
                && std::isfinite(lmin_v) && std::isfinite(lmax_v)) {
              const v_t res = log_sum_exp(add(log(th_c), lam_c));
              if (!std::isnan(value_of(res))) {
                return res;
              }
            } else if (tmin_v >= 0.0 && tmax_v <= 1.0
                       && std::isfinite(lmin_v) && std::isfinite(lmax_v)) {
              const stan::math::var_value<double> scaled_sum
                  = stan::math::dot_product(
                        th_c,
                        stan::math::exp(
                            stan::math::add(
                                lam_c,
                                -lmax_v)));
              if (stan::math::value_of(scaled_sum) > 0.0
                  && std::isfinite(stan::math::value_of(scaled_sum))) {
                auto adl_log = [](const auto& scalar_val) {
                    return log(scalar_val);
              };
              const stan::math::var_value<double> shifted_res
                    = stan::math::add(
                          adl_log(scaled_sum),
                          lmax_v);
                if (!std::isnan(stan::math::value_of(shifted_res))) {
                  return shifted_res;
                }
              }
            }
          }
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the log mixture density given specified mixing proportions
 * and array of log density vectors.
 *
 * \f[
 * \frac{\partial }{\partial p_x}\left[
 * \log\left(\exp^{\log\left(p_1\right)+d_1}+\cdot\cdot\cdot+
 * \exp^{\log\left(p_n\right)+d_n}\right)+
 * \log\left(\exp^{\log\left(p_1\right)+f_1}+\cdot\cdot\cdot+
 * \exp^{\log\left(p_n\right)+f_n}\right)\right]
 * =\frac{e^{d_x}}{e^{d_1}p_1+\cdot\cdot\cdot+e^{d_m}p_m}+
 * \frac{e^{f_x}}{e^{f_1}p_1+\cdot\cdot\cdot+e^{f_m}p_m}
 * \f]
 *
 * \f[
 * \frac{\partial }{\partial d_x}\left[
 * \log\left(\exp^{\log\left(p_1\right)+d_1}+\cdot\cdot\cdot+
 * \exp^{\log\left(p_n\right)+d_n}\right)
 * +\log\left(\exp^{\log\left(p_1\right)+f_1}+\cdot\cdot\cdot+
 * \exp^{\log\left(p_n\right)+f_n}\right)\right]
 * =\frac{e^{d_x}p_x}{e^{d_1}p_1+\cdot\cdot\cdot+e^{d_m}p_m}
 * \f]
 *
 * @tparam T_theta Type of theta. This can be a scalar, std vector or row/column
 * vector
 * @tparam T_lam Type of vector in std vector lambda. This can be std vector or
 * row/column vector.
 * @param theta std/row/col vector of mixing proportions in [0, 1].
 * @param lambda std vector containing std/row/col vectors of log densities.
 * @return log mixture of densities in specified proportion
 */
template <typename T_theta, typename T_lam, require_vector_t<T_lam>* = nullptr>
return_type_t<T_theta, std::vector<T_lam>> log_mix(
    const T_theta& theta, const std::vector<T_lam>& lambda) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_theta, std::vector<T_lam>> {
    //// (cut SB6 (4), the named stop as the lambda's first statement, the larger of theta and every element of lambda)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_mix",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(theta),
                                                                           ::nico::chunked_functions::elements_of_an_operand(lambda)));
#endif
  static constexpr const char* function = "log_mix";
  using T_partials_return = partials_return_t<T_theta, std::vector<T_lam>>;
  using T_partials_vec =
      typename Eigen::Matrix<T_partials_return, -1, 1>;
  using T_partials_mat =
      typename Eigen::Matrix<T_partials_return, -1, -1>;
  using T_theta_ref = ref_type_t<T_theta>;

  const int N = stan::math::size(lambda);
  const int M = theta.size();
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<return_type_t<T_theta, std::vector<T_lam>>,
                             stan::math::var_value<double>>::value) {
        auto is_chunked_1d = [&](const auto& vec_arg) -> bool {
              using vec_arg_t = std::decay_t<decltype(vec_arg)>;
              if constexpr (std::is_same<vec_arg_t,
                                         Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                    const bool is_held = reinterpret_cast<const Eigen::DenseStorage<
                        stan::math::var_value<double>, -1, -1, 1, 0>&>(vec_arg).nico_holds_an_operation();
                    return is_held
                           || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(vec_arg.size()))
                               && ::nico::auto_chunking::buffer_can_wait(vec_arg.size())
                               && ::nico::auto_chunking::rows_are_cut(
                                      static_cast<long>(vec_arg.size())));
              } else if constexpr (std::is_same<vec_arg_t,
                                                Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
                    const bool is_held = reinterpret_cast<const Eigen::DenseStorage<
                        stan::math::var_value<double>, -1, 1, -1, 0>&>(vec_arg).nico_holds_an_operation();
                    return is_held
                           || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(vec_arg.size()))
                               && ::nico::auto_chunking::buffer_can_wait(vec_arg.size())
                               && ::nico::auto_chunking::rows_are_cut(
                                      static_cast<long>(vec_arg.size())));
              } else if constexpr (std::is_same<vec_arg_t,
                                                std::vector<stan::math::var_value<double>>>::value) {
                    return ::nico::auto_chunking::is_a_held_op_array(vec_arg)
                           || ::nico::auto_chunking::is_a_nuisance_array(vec_arg);
              } else {
                    return false;
              }
        };
        bool any_chunked = is_chunked_1d(theta);
        if (!any_chunked) {
              for (int n = 0; n < N; n++) {
                    if (is_chunked_1d(lambda[n])) {
                          any_chunked = true;
                          break;
                    }
              }
        }
        if (any_chunked && M > 0) {
              if (N == 0) {
                    if (is_chunked_1d(theta)) {
                          if constexpr (std::is_same<std::decay_t<T_theta>,
                                                     Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
                                stan::math::check_bounded(
                                    function,
                                    "theta",
                                    stan::math::value_of(stan::math::min(theta)),
                                    0,
                                    1);
                                stan::math::check_bounded(
                                    function,
                                    "theta",
                                    stan::math::value_of(stan::math::max(theta)),
                                    0,
                                    1);
                                return stan::math::var_value<double>(0.0);
                          } else if constexpr (std::is_same<std::decay_t<T_theta>,
                                                            Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                                               || std::is_same<std::decay_t<T_theta>,
                                                               std::vector<stan::math::var_value<double>>>::value) {
                                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> th_col
                                    = stan::math::to_vector(theta);
                                stan::math::check_bounded(
                                    function,
                                    "theta",
                                    stan::math::value_of(stan::math::min(th_col)),
                                    0,
                                    1);
                                stan::math::check_bounded(
                                    function,
                                    "theta",
                                    stan::math::value_of(stan::math::max(th_col)),
                                    0,
                                    1);
                                return stan::math::var_value<double>(0.0);
                          }
                    }
              } else {
                    for (int n = 0; n < N; n++) {
                          stan::math::check_consistent_sizes(
                              function,
                              "theta",
                              theta,
                              "lambda",
                              lambda[n]);
                    }
                    stan::math::var_value<double> logp_sum
                        = stan::math::log_mix(
                              theta,
                              lambda[0]);
                    for (int n = 1; n < N; n++) {
                          logp_sum += stan::math::log_mix(
                                          theta,
                                          lambda[n]);
                    }
                    return logp_sum;
              }
        }
  }
#endif

  T_theta_ref theta_ref = theta;
  check_bounded(function, "theta", theta_ref, 0, 1);
  for (int n = 0; n < N; ++n) {
    check_not_nan(function, "lambda", lambda[n]);
    check_finite(function, "lambda", lambda[n]);
    check_consistent_sizes(function, "theta", theta, "lambda", lambda[n]);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if (N > 0 && M > 0
      && ((M <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(M)))
          || (::nico::auto_chunking::buffers_go_on_the_arena()
              && ::nico::auto_chunking::more_than_one_chunk()))) {
    using std::exp;
    using std::isfinite;
    using std::log;
    scalar_seq_view<T_theta_ref> theta_seq(theta_ref);
    auto ops_partials = make_partials_propagator(theta_ref, lambda);
    if (M <= 9 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(M))) {
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48)) {
      std::array<T_partials_return, 48> the_numbers_of_the_route;
      T_partials_return* const th_buf = the_numbers_of_the_route.data();
      T_partials_return* const inv_th_buf = th_buf + 9;
      T_partials_return* const log_th_buf = th_buf + 18;
      T_partials_return* const d_theta_acc = th_buf + 27;
      T_partials_return* const lt_buf = th_buf + 36;
      T_partials_return* const e_buf = lt_buf;
      for (int m = 0; m < M; m++) {
        const T_partials_return tm = value_of(theta_seq[m]);
        th_buf[static_cast<std::size_t>(m)] = tm;
        inv_th_buf[static_cast<std::size_t>(m)] = (tm > 0.0) ? (1.0 / tm) : 0.0;
        log_th_buf[static_cast<std::size_t>(m)] = log(tm);
        d_theta_acc[static_cast<std::size_t>(m)] = 0.0;
      }
      T_partials_return logp_sum = 0.0;
      for (int n = 0; n < N; n++) {
        scalar_seq_view<T_lam> lam_n_seq(lambda[n]);
        T_partials_return max_val = -std::numeric_limits<double>::infinity();
        for (int m = 0; m < M; m++) {
          const T_partials_return term
              = log_th_buf[static_cast<std::size_t>(m)] + value_of(lam_n_seq[m]);
          lt_buf[static_cast<std::size_t>(m)] = term;
          if (term > max_val || std::isnan(term)) {
            max_val = term;
          }
        }
        T_partials_return logp_n;
        T_partials_return sum_exp = 0.0;
        if (!isfinite(max_val)) {
          logp_n = max_val;
        } else {
          for (int m = 0; m < M; m++) {
            const T_partials_return em = exp(lt_buf[static_cast<std::size_t>(m)] - max_val);
            e_buf[static_cast<std::size_t>(m)] = em;
            sum_exp += em;
          }
          logp_n = max_val + log(sum_exp);
        }
        logp_sum += logp_n;
        if constexpr (!is_constant_all<T_theta, T_lam>::value) {
          const bool can_reuse = isfinite(max_val) && sum_exp > 0.0;
          const T_partials_return inv_sum = can_reuse ? (1.0 / sum_exp) : 0.0;
          for (int m = 0; m < M; m++) {
            const T_partials_return tm = th_buf[static_cast<std::size_t>(m)];
            if (can_reuse && tm > 0.0) {
              const T_partials_return p_lam = e_buf[static_cast<std::size_t>(m)] * inv_sum;
              if constexpr (!is_constant_all<T_theta>::value) {
                d_theta_acc[static_cast<std::size_t>(m)]
                    += p_lam * inv_th_buf[static_cast<std::size_t>(m)];
              }
              if constexpr (!is_constant_all<T_lam>::value) {
                as_column_vector_or_scalar(partials_vec<1>(ops_partials)[n])[m] = p_lam;
              }
            } else {
              const T_partials_return td = exp(value_of(lam_n_seq[m]) - logp_n);
              if constexpr (!is_constant_all<T_theta>::value) {
                d_theta_acc[static_cast<std::size_t>(m)] += td;
              }
              if constexpr (!is_constant_all<T_lam>::value) {
                as_column_vector_or_scalar(partials_vec<1>(ops_partials)[n])[m] = td * tm;
              }
            }
          }
        }
      }
      if constexpr (!is_constant_all<T_theta>::value) {
        for (int m = 0; m < M; m++) {
          partials<0>(ops_partials)[m] = d_theta_acc[static_cast<std::size_t>(m)];
        }
      }
      return ops_partials.build(logp_sum);
      }
    }
    if constexpr (!is_constant_all<T_theta>::value) {
      for (int m = 0; m < M; m++) {
        partials<0>(ops_partials)[m] = 0.0;
      }
    }
    T_partials_return logp_sum = 0.0;
    for (int n = 0; n < N; n++) {
      scalar_seq_view<T_lam> lam_n_seq(lambda[n]);
      T_partials_return max_val = -std::numeric_limits<double>::infinity();
      for (int m = 0; m < M; m++) {
        const T_partials_return term
            = log(value_of(theta_seq[m])) + value_of(lam_n_seq[m]);
        if (term > max_val || std::isnan(term)) {
          max_val = term;
        }
      }
      T_partials_return logp_n;
      if (!isfinite(max_val)) {
        logp_n = max_val;
      } else {
        T_partials_return sum_exp = 0.0;
        for (int m = 0; m < M; m++) {
          const T_partials_return term
              = log(value_of(theta_seq[m])) + value_of(lam_n_seq[m]);
          sum_exp += exp(term - max_val);
        }
        logp_n = max_val + log(sum_exp);
      }
      logp_sum += logp_n;
      if constexpr (!is_constant_all<T_theta, T_lam>::value) {
        for (int m = 0; m < M; m++) {
          const T_partials_return td = exp(value_of(lam_n_seq[m]) - logp_n);
          if constexpr (!is_constant_all<T_theta>::value) {
            partials<0>(ops_partials)[m] += td;
          }
          if constexpr (!is_constant_all<T_lam>::value) {
            as_column_vector_or_scalar(partials_vec<1>(ops_partials)[n])[m]
                = td * value_of(theta_seq[m]);
          }
        }
      }
    }
    return ops_partials.build(logp_sum);
  }
#endif

  const auto& theta_dbl
      = to_ref(value_of(as_column_vector_or_scalar(theta_ref)));

  T_partials_mat lam_dbl(M, N);
  for (int n = 0; n < N; ++n) {
    lam_dbl.col(n) = value_of(as_column_vector_or_scalar(lambda[n]));
  }

  T_partials_mat logp_tmp = lam_dbl.colwise() + log(theta_dbl);
  T_partials_vec logp(N);
  for (int n = 0; n < N; ++n) {
    logp[n] = log_sum_exp(logp_tmp.col(n));
  }

  auto ops_partials = make_partials_propagator(theta_ref, lambda);
  if (!is_constant_all<T_theta, T_lam>::value) {
    T_partials_mat derivs = exp(lam_dbl.rowwise() - logp.transpose());
    if (!is_constant_all<T_theta>::value) {
      partials<0>(ops_partials) = derivs.rowwise().sum();
    }
    if (!is_constant_all<T_lam>::value) {
      for (int n = 0; n < N; ++n) {
        as_column_vector_or_scalar(partials_vec<1>(ops_partials)[n])
            = derivs.col(n).cwiseProduct(theta_dbl);
      }
    }
  }
  return ops_partials.build(logp.sum());
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(theta), decltype(lambda)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_mix>(theta, lambda)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_mix, false>(
          [](const auto&... nico_a) { return log_mix(nico_a...); }, theta, lambda);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(theta), decltype(lambda)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_mix(nico_a...); }(theta, lambda));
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
