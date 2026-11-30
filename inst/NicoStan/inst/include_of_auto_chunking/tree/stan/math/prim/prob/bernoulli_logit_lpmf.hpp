#ifndef STAN_MATH_PRIM_PROB_BERNOULLI_LOGIT_LPMF_HPP
#define STAN_MATH_PRIM_PROB_BERNOULLI_LOGIT_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_value_array_or_scalar.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/functor/partials_propagator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/bernoulli_logit_lpmf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log PMF of the logit-parametrized Bernoulli distribution. If
 * containers are supplied, returns the log sum of the probabilities.
 *
 * @tparam T_n type of integer parameter
 * @tparam T_prob type of chance of success parameter
 * @param n integer parameter
 * @param theta logit-transformed chance of success parameter
 * @return log probability or log sum of probabilities
 * @throw std::domain_error if theta is infinite.
 * @throw std::invalid_argument if container sizes mismatch.
 */
template <bool propto, typename T_n, typename T_prob,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              T_n, T_prob>* = nullptr>
return_type_t<T_prob> bernoulli_logit_lpmf(const T_n& n, const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/bernoulli_logit_lpmf.hpp: rows more than min(50, chunk_size); the
  ////  integer data n an int or an array of ints, read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(n, theta)))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::bernoulli_logit_lpmf_by_chunks<propto>(n, theta);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("bernoulli_logit_lpmf", static_cast<long>(max_size(n, theta)));
#endif

  using T_partials_return = partials_return_t<T_n, T_prob>;
  using T_partials_array = Eigen::Array<T_partials_return, -1, 1>;
  using std::exp;
  using T_n_ref = ref_type_if_not_constant_t<T_n>;
  using T_theta_ref = ref_type_if_not_constant_t<T_prob>;
  static constexpr const char* function = "bernoulli_logit_lpmf";
  check_consistent_sizes(function, "Random variable", n,
                         "Probability parameter", theta);
  if (size_zero(n, theta)) {
    return 0.0;
  }
  T_n_ref n_ref = n;
  T_theta_ref theta_ref = theta;
  check_bounded(function, "n", n_ref, 0, 1);

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    using std::log1p;
    check_not_nan(function, "Logit transformed probability parameter",
                  theta_ref);
    if constexpr (!include_summand<propto, T_prob>::value) {
      return 0.0;
    }
    const size_t N = max_size(n, theta);
    scalar_seq_view<std::decay_t<T_n_ref>> n_vec(n_ref);
    scalar_seq_view<std::decay_t<T_theta_ref>> theta_vec(theta_ref);
    auto theta_at = [&](size_t idx) -> T_partials_return {
      if constexpr (is_var_matrix<T_theta_ref>::value) {
        return theta_vec.val(idx);
      } else {
        return value_of(theta_vec[idx]);
      }
    };
    static constexpr double cutoff = 20.0;
    T_partials_return logp(0.0);
    auto ops_partials = make_partials_propagator(theta_ref);
    if constexpr (!is_vector<T_prob>::value) {
      const T_partials_return th_s = theta_at(0);
      size_t n_ones = 0;
      for (size_t i = 0; i < N; i++) {
        n_ones += (value_of_rec(n_vec[i]) != 0) ? 1 : 0;
      }
      const size_t n_zeros = N - n_ones;
      auto eval_side = [&](T_partials_return sgn, size_t cnt) {
        if (cnt == 0) return;
        const T_partials_return cnt_d = static_cast<T_partials_return>(cnt);
        const T_partials_return nth = sgn * th_s;
        if (nth > cutoff) {
          const T_partials_return exp_m = exp(-nth);
          logp -= cnt_d * exp_m;
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[0] += -cnt_d * exp_m;
          }
        } else if (nth < -cutoff) {
          logp += cnt_d * nth;
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[0] += cnt_d * sgn;
          }
        } else {
          const T_partials_return exp_m = exp(-nth);
          logp -= cnt_d * log1p(exp_m);
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[0] += cnt_d * sgn * exp_m / (exp_m + 1.0);
          }
        }
      };
      eval_side(T_partials_return(1.0), n_ones);
      eval_side(T_partials_return(-1.0), n_zeros);
    } else {
      for (size_t i = 0; i < N; i++) {
        const T_partials_return sign
            = 2.0 * static_cast<double>(value_of_rec(n_vec[i])) - 1.0;
        const T_partials_return ntheta_i = sign * theta_at(i);
        if (ntheta_i > cutoff) {
          const T_partials_return exp_m = exp(-ntheta_i);
          logp -= exp_m;
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[i] += -exp_m;
          }
        } else if (ntheta_i < -cutoff) {
          logp += ntheta_i;
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[i] += sign;
          }
        } else {
          const T_partials_return exp_m = exp(-ntheta_i);
          logp -= log1p(exp_m);
          if constexpr (!is_constant_all<T_prob>::value) {
            partials<0>(ops_partials)[i] += sign * exp_m / (exp_m + 1.0);
          }
        }
      }
    }
    return ops_partials.build(logp);
  }
#endif

  decltype(auto) theta_val = to_ref(as_value_column_array_or_scalar(theta_ref));

  check_not_nan(function, "Logit transformed probability parameter", theta_val);
  if (!include_summand<propto, T_prob>::value) {
    return 0.0;
  }

  const auto& n_col = as_column_vector_or_scalar(n_ref);
  const auto& n_double = value_of_rec(n_col);

  auto signs = to_ref_if<!is_constant<T_prob>::value>(
      (2 * as_array_or_scalar(n_double) - 1));
  T_partials_array ntheta;
  if (is_vector<T_n>::value || is_vector<T_prob>::value) {
    ntheta = forward_as<T_partials_array>(signs * theta_val);
  } else {
    T_partials_return ntheta_s
        = forward_as<T_partials_return>(signs * theta_val);
    ntheta = T_partials_array::Constant(1, 1, ntheta_s);
  }
  T_partials_array exp_m_ntheta = exp(-ntheta);
  static constexpr double cutoff = 20.0;
  T_partials_return logp = sum(
      (ntheta > cutoff)
          .select(-exp_m_ntheta,
                  (ntheta < -cutoff).select(ntheta, -log1p(exp_m_ntheta))));

  auto ops_partials = make_partials_propagator(theta_ref);
  if (!is_constant_all<T_prob>::value) {
    edge<0>(ops_partials).partials_
        = (ntheta > cutoff)
              .select(-exp_m_ntheta,
                      (ntheta >= -cutoff)
                          .select(signs * exp_m_ntheta / (exp_m_ntheta + 1),
                                  signs));
  }
  return ops_partials.build(logp);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_logit_lpmf>(n, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_logit_lpmf, propto>(
          [](const auto&... nico_a) { return bernoulli_logit_lpmf<propto>(nico_a...); }, n, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bernoulli_logit_lpmf<propto>(nico_a...); }(n, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_n, typename T_prob>
inline return_type_t<T_prob> bernoulli_logit_lpmf(const T_n& n,
                                                  const T_prob& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to bernoulli_logit_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_prob>::value
                && (std::is_same<std::decay_t<T_n>, int>::value
                    || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
    return bernoulli_logit_lpmf<false>(n, theta);
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T_prob> {
#endif

  return bernoulli_logit_lpmf<false>(n, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(n), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_logit_lpmf>(n, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_bernoulli_logit_lpmf, false>(
          [](const auto&... nico_a) { return bernoulli_logit_lpmf(nico_a...); }, n, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(n), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return bernoulli_logit_lpmf(nico_a...); }(n, theta));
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
