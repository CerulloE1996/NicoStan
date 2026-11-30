#ifndef STAN_MATH_PRIM_PROB_ORDERED_LOGISTIC_RNG_HPP
#define STAN_MATH_PRIM_PROB_ORDERED_LOGISTIC_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/prob/categorical_rng.hpp>
#include <boost/random/variate_generator.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/ordered_logistic_rng.hpp>
#endif

namespace stan {
namespace math {

template <class RNG>
inline int ordered_logistic_rng(
    double eta, const Eigen::Matrix<double, -1, 1>& c, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (its K + 1 probabilities and their cumulative sum in the storage made once when they are more than
  ////  min(50, chunk_size) elements: functions/ordered_logistic_rng.hpp; a small cut vector, Rule 0's one exception, is
  ////  Stan's own body below, so a loop of many small draws takes nothing from the storage of the evaluation. The test
  ////  of before, every call into the storage, kept as a comment: at n 640000 draws in one evaluation it ran out of
  ////  memory, open_rows_check_of_batch_2/full_gradient_scores_of_batch_2_against_real_stock.tsv)
  // if constexpr (::nico::chunked_functions::is_an_array_of_draws<std::vector<int>>::value) {
  //// (small only when strictly less than min(50, chunk_size), AGENTS.md section 0: the test of before, which took
  ////  exactly min(50, chunk_size) as small, kept as a comment)
  // if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(2 * (static_cast<long>(c.rows()) + 1))) {
  if (::nico::chunked_functions::is_not_small_by_rule_0(2 * (static_cast<long>(c.rows()) + 1))) {
    return ::nico::chunked_functions::ordered_logistic_rng_in_storage_made_once(eta, c, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> int {
#endif

  using boost::variate_generator;
  static constexpr const char* function = "ordered_logistic";
  check_finite(function, "Location parameter", eta);
  check_greater(function, "Size of cut points parameter", c.size(), 0);
  check_ordered(function, "Cut points parameter", c);
  check_finite(function, "Cut points parameter", c(c.size() - 1));
  check_finite(function, "Cut points parameter", c(0));

  Eigen::Matrix<double, -1, 1> cut(c.rows() + 1);
  cut(0) = 1 - inv_logit(eta - c(0));
  for (int j = 1; j < c.rows(); j++) {
    cut(j) = inv_logit(eta - c(j - 1)) - inv_logit(eta - c(j));
  }
  cut(c.rows()) = inv_logit(eta - c(c.rows() - 1));

  return categorical_rng(cut, rng);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(eta), decltype(c), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_rng>(eta, c, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_logistic_rng, false>(
          [](const auto&... nico_a) { return ordered_logistic_rng(nico_a...); }, eta, c, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(eta), decltype(c), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_logistic_rng(nico_a...); }(eta, c, rng));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
