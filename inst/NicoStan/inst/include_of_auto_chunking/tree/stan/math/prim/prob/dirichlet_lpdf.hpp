#ifndef STAN_MATH_PRIM_PROB_DIRICHLET_LPDF_HPP
#define STAN_MATH_PRIM_PROB_DIRICHLET_LPDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/max_size_mvt.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cmath>
#include <stan/math/prim/fun/size_zero.hpp>
#include <NicoStan/auto_chunking_in_var/functions/dirichlet_lpdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * The log of the Dirichlet density for the given theta and
 * a vector of prior sample sizes, alpha.
 * Each element of alpha must be greater than 0.
 * Each element of theta must be greater than or 0.
 * Theta sums to 1.
 *
 * \f[
 * \theta\sim\mbox{Dirichlet}(\alpha_1,\ldots,\alpha_k)\\
 * \log(p(\theta\,|\,\alpha_1,\ldots,\alpha_k))=\log\left(
 * \frac{\Gamma(\alpha_1+\cdots+\alpha_k)}{\Gamma(\alpha_1)+
 * \cdots+\Gamma(\alpha_k)}* \left(\theta_1^{\alpha_1-1}+
 * \cdots+\theta_k^{\alpha_k-1}\right)\right)\\
 * =\log(\Gamma(\alpha_1+\cdots+\alpha_k))-\left(
 * \log(\Gamma(\alpha_1))+\cdots+\log(\Gamma(\alpha_k))\right)+
 * (\alpha_1-1)\log(\theta_1)+\cdots+(\alpha_k-1)\log(\theta_k)
 * \f]
 *
 * \f[
 * \frac{\partial }{\partial
 * \theta_x}\log(p(\theta\,|\,\alpha_1,\ldots,\alpha_k))=
 * \frac{\alpha_x-1}{\theta_x}
 * \f]
 *
 * \f[
 * \frac{\partial}{\partial\alpha_x}\log(p(\theta\,|\,\alpha_1,\ldots,\alpha_k))
 * =\psi_{(0)}(\sum\alpha)-\psi_{(0)}(\alpha_x)+\log\theta_x
 * \f]
 *
 * @tparam T_prob type of scalar
 * @tparam T_prior_size type of prior sample sizes
 * @param theta A scalar vector.
 * @param alpha Prior sample sizes.
 * @return The log of the Dirichlet density.
 * @throw std::domain_error if any element of alpha is less than
 * or equal to 0.
 * @throw std::domain_error if any element of theta is less than 0.
 * @throw std::domain_error if the sum of theta is not 1.
 */
template <bool propto, typename T_prob, typename T_prior_size,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_prob, T_prior_size>* = nullptr>
return_type_t<T_prob, T_prior_size> dirichlet_lpdf(const T_prob& theta,
                                                   const T_prior_size& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (one simplex and one alpha, each a column of K rows, min(49, chunk_size) or more: chunk by chunk in its own
  ////  file, functions/dirichlet_lpdf.hpp)
  if constexpr (is_eigen_col_vector<T_prob>::value && is_eigen_col_vector<T_prior_size>::value
                && ::nico::chunked_functions::takes_plain_operands<T_prob, T_prior_size>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(theta.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)
        && ::nico::chunked_functions::rows_are_read_by_chunks(alpha)) {
      return ::nico::chunked_functions::dirichlet_lpdf_by_chunks<propto>(theta, alpha);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  //// (the elements: Stan's t_length = max_size_mvt(theta, alpha) simplexes times t_size = theta_vec[0].size() rows)
  //// (no SB5 guard: stock makes theta_dbl and alpha_dbl whole before any include_summand test, so even an all-data
  ////  propto call makes them, and the stop stands for every call)
  const long nico_elements = static_cast<long>(max_size_mvt(theta, alpha)) * (size_zero(theta) ? 0L : static_cast<long>(vector_seq_view<T_prob>(theta)[0].size()));
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("dirichlet_lpdf", nico_elements);
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob, T_prior_size> {
#endif

  using T_partials_return = partials_return_t<T_prob, T_prior_size>;
  using T_partials_array = typename Eigen::Array<T_partials_return, -1, -1>;
  using T_theta_ref = ref_type_t<T_prob>;
  using T_alpha_ref = ref_type_t<T_prior_size>;
  static constexpr const char* function = "dirichlet_lpdf";

  T_theta_ref theta_ref = theta;
  T_alpha_ref alpha_ref = alpha;
  vector_seq_view<T_theta_ref> theta_vec(theta_ref);
  vector_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
  const size_t t_length = max_size_mvt(theta, alpha);

  check_consistent_sizes(function, "probabilities", theta_vec[0],
                         "prior sample sizes", alpha_vec[0]);

  for (size_t t = 0; t < t_length; t++) {
    check_positive(function, "prior sample sizes", alpha_vec[t]);
    check_simplex(function, "probabilities", theta_vec[t]);
  }

  const size_t t_size = theta_vec[0].size();

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    auto ops_partials = make_partials_propagator(theta_ref, alpha_ref);
    constexpr bool inc_alpha = include_summand<propto, T_prior_size>::value;
    constexpr bool inc_both = include_summand<propto, T_prob, T_prior_size>::value;
    const bool single_alpha = (size_mvt(alpha) == 1);

    double lp = 0.0;
    double cached_dig_alpha_sum = 0.0;
    double sum_log_th[50];
    const bool use_alpha_buf
        = !is_constant_all<T_prior_size>::value && single_alpha && t_size <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(t_size));
    if (use_alpha_buf) {
      for (size_t k = 0; k < t_size; k++) sum_log_th[k] = 0.0;
    }
    const auto& alpha0_val = value_of(alpha_vec[0]);
    if (single_alpha && t_length > 0) {
      double a_sum = 0.0;
      double sum_lg_a = 0.0;
      for (size_t k = 0; k < t_size; k++) {
        const double ak = alpha0_val.coeff(static_cast<Eigen::Index>(k));
        a_sum += ak;
        if constexpr (inc_alpha) {
          sum_lg_a += lgamma(ak);
        }
      }
      if constexpr (inc_alpha) {
        lp += (lgamma(a_sum) - sum_lg_a) * static_cast<double>(t_length);
      }
      if constexpr (!is_constant_all<T_prior_size>::value) {
        cached_dig_alpha_sum = digamma(a_sum);
      }
    }

    for (size_t t = 0; t < t_length; t++) {
      const auto& alpha_t_val = single_alpha ? alpha0_val : value_of(alpha_vec[t]);
      const auto& theta_t_val = value_of(theta_vec[t]);
      double dig_a_sum_t = cached_dig_alpha_sum;
      if constexpr (inc_alpha || !is_constant_all<T_prior_size>::value) {
      if (!single_alpha) {
        double a_sum = 0.0;
        double sum_lg_a = 0.0;
        for (size_t k = 0; k < t_size; k++) {
          const double ak = alpha_t_val.coeff(static_cast<Eigen::Index>(k));
          a_sum += ak;
          if constexpr (inc_alpha) {
            sum_lg_a += lgamma(ak);
          }
        }
        if constexpr (inc_alpha) {
          lp += lgamma(a_sum) - sum_lg_a;
        }
        if constexpr (!is_constant_all<T_prior_size>::value) {
          dig_a_sum_t = digamma(a_sum);
        }
      }
      }

      if constexpr (inc_both || !is_constant_all<T_prob, T_prior_size>::value) {
        for (size_t k = 0; k < t_size; k++) {
          const Eigen::Index ki = static_cast<Eigen::Index>(k);
          const double th = theta_t_val.coeff(ki);
          const double al = alpha_t_val.coeff(ki);
          const double log_th
              = (inc_both || !is_constant_all<T_prior_size>::value)
                    ? std::log(th)
                    : 0.0;
          const double al_m1 = al - 1.0;
          if constexpr (inc_both) {
            lp += log_th * al_m1;
          }
          if constexpr (!is_constant_all<T_prob>::value) {
            partials_vec<0>(ops_partials)[t][ki] += al_m1 / th;
          }
          if constexpr (!is_constant_all<T_prior_size>::value) {
            if (single_alpha) {
              if (use_alpha_buf) sum_log_th[k] += log_th;
              else partials_vec<1>(ops_partials)[0][ki] += log_th;
            } else {
              partials_vec<1>(ops_partials)[t][ki]
                  += dig_a_sum_t - digamma(al) + log_th;
            }
          }
        }
      }
    }
    if constexpr (!is_constant_all<T_prior_size>::value) {
      if (single_alpha && t_length > 0) {
        const double n_t = static_cast<double>(t_length);
        for (size_t k = 0; k < t_size; k++) {
          const Eigen::Index ki = static_cast<Eigen::Index>(k);
          const double d_al
              = n_t * (cached_dig_alpha_sum - digamma(alpha0_val.coeff(ki)));
          partials_vec<1>(ops_partials)[0][ki]
              += use_alpha_buf ? (sum_log_th[k] + d_al) : d_al;
        }
      }
    }
    return ops_partials.build(lp);
  }
#endif

  T_partials_array theta_dbl(t_size, t_length);
  for (size_t t = 0; t < t_length; t++) {
    theta_dbl.col(t) = theta_vec.val(t);
  }
  T_partials_array alpha_dbl(t_size, t_length);
  for (size_t t = 0; t < t_length; t++) {
    alpha_dbl.col(t) = alpha_vec.val(t);
  }

  T_partials_return lp(0.0);

  if (include_summand<propto, T_prior_size>::value) {
    lp += (lgamma(alpha_dbl.colwise().sum())
           - lgamma(alpha_dbl).colwise().sum())
              .sum();
  }

  const auto& alpha_m_1
      = to_ref_if<!is_constant_all<T_prob>::value>(alpha_dbl - 1.0);
  const auto& theta_log
      = to_ref_if<!is_constant_all<T_prior_size>::value>(theta_dbl.log());

  if (include_summand<propto, T_prob, T_prior_size>::value) {
    lp += (theta_log * alpha_m_1).sum();
  }

  auto ops_partials = make_partials_propagator(theta_ref, alpha_ref);
  if (!is_constant_all<T_prob>::value) {
    for (size_t t = 0; t < t_length; t++) {
      partials_vec<0>(ops_partials)[t]
          += (alpha_m_1.col(t) / theta_dbl.col(t)).matrix();
    }
  }

  if (!is_constant_all<T_prior_size>::value) {
    for (size_t t = 0; t < t_length; t++) {
      partials_vec<1>(ops_partials)[t]
          += (digamma(alpha_dbl.col(t).sum()) - digamma(alpha_dbl.col(t))
              + theta_log.col(t))
                 .matrix();
    }
  }
  return ops_partials.build(lp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(theta), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_lpdf>(theta, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_lpdf, propto>(
          [](const auto&... nico_a) { return dirichlet_lpdf<propto>(nico_a...); }, theta, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(theta), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dirichlet_lpdf<propto>(nico_a...); }(theta, alpha));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_prob, typename T_prior_size>
return_type_t<T_prob, T_prior_size> dirichlet_lpdf(const T_prob& theta,
                                                   const T_prior_size& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to dirichlet_lpdf<false>, whose entry runs them chunk by chunk)
  if constexpr (is_eigen_col_vector<T_prob>::value && is_eigen_col_vector<T_prior_size>::value
                && ::nico::chunked_functions::takes_plain_operands<T_prob, T_prior_size>::value) {
    return dirichlet_lpdf<false>(theta, alpha);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob, T_prior_size> {
#endif

  return dirichlet_lpdf<false>(theta, alpha);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(theta), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_lpdf>(theta, alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_lpdf, false>(
          [](const auto&... nico_a) { return dirichlet_lpdf(nico_a...); }, theta, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(theta), decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dirichlet_lpdf(nico_a...); }(theta, alpha));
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
