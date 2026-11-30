#ifndef STAN_MATH_PRIM_PROB_ORDERED_PROBIT_RNG_HPP
#define STAN_MATH_PRIM_PROB_ORDERED_PROBIT_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Phi.hpp>
#include <stan/math/prim/prob/categorical_rng.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/ordered_probit_rng.hpp>
#endif

namespace stan {
namespace math {

template <class RNG>
inline int ordered_probit_rng(double eta, const Eigen::Matrix<double, -1, 1>& c, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (its K + 1 probabilities and their cumulative sum in the storage made once when they are not small by Rule 0:
  ////  functions/ordered_probit_rng.hpp, as ordered_logistic_rng.hpp; a small cut vector, Rule 0's one exception, is
  ////  Stan's own body below)
  if (::nico::chunked_functions::is_not_small_by_rule_0(2 * (static_cast<long>(c.rows()) + 1))) {
    return ::nico::chunked_functions::ordered_probit_rng_in_storage_made_once(eta, c, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> int {
#endif

  static constexpr const char* function = "ordered_probit";
  check_finite(function, "Location parameter", eta);
  check_greater(function, "Size of cut points parameter", c.size(), 0);
  check_ordered(function, "Cut points vector", c);
  check_finite(function, "Cut-points", c);

  Eigen::Matrix<double, -1, 1> cut(c.rows() + 1);
  cut(0) = 1 - Phi(eta - c(0));
  for (int j = 1; j < c.rows(); j++) {
    cut(j) = Phi(eta - c(j - 1)) - Phi(eta - c(j));
  }
  cut(c.rows()) = Phi(eta - c(c.rows() - 1));

  return categorical_rng(cut, rng);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(eta), decltype(c), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_probit_rng>(eta, c, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_ordered_probit_rng, false>(
          [](const auto&... nico_a) { return ordered_probit_rng(nico_a...); }, eta, c, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(eta), decltype(c), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return ordered_probit_rng(nico_a...); }(eta, c, rng));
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
