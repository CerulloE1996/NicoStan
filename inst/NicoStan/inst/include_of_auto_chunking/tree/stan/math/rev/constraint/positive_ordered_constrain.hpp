#ifndef STAN_MATH_REV_CONSTRAINT_POSITIVE_ORDERED_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_POSITIVE_ORDERED_CONSTRAIN_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <cmath>
#include <tuple>
#include <vector>
#include <NicoStan/auto_chunking_in_var/functions/positive_ordered_constrain_declared.hpp>

//// (auto-chunking: a plain column of vars of N rows bigger than min(50, chunk_size), read by chunks, runs Stan's own
////  body below chunk by chunk, NicoStan/auto_chunking_in_var/functions/positive_ordered_constrain.hpp; the lp form,
////  prim/constraint's lp += sum(x), is run by chunks in stan/io/deserializer.hpp's read_constrain_positive_ordered)
#define NICO_A_POSITIVE_ORDERED_RUN_BY_CHUNKS(T) \
  (stan::is_eigen_col_vector<T>::value && std::is_same<std::decay_t<T>, plain_type_t<T>>::value)

namespace stan {
namespace math {

/**
 * Return an increasing positive ordered vector derived from the specified
 * free vector.  The returned constrained vector will have the
 * same dimensionality as the specified free vector.
 *
 * @param x Free vector of scalars
 * @return Positive, increasing ordered vector
 */
template <typename T, require_rev_col_vector_t<T>* = nullptr>
inline auto positive_ordered_constrain(const T& x) {
  using ret_type = plain_type_t<T>;

  size_t N = x.size();

  if (unlikely(N == 0)) {
    return ret_type(x);
  }
  if constexpr (NICO_A_POSITIVE_ORDERED_RUN_BY_CHUNKS(T)) {
    if (::nico::chunked_functions::positive_ordered_runs_by_chunks(x)) {
      return ret_type(::nico::chunked_functions::positive_ordered_constrain_by_chunks<false>(x, nullptr));
    }
  }
  //// (an x of more than min(50, chunk_size) rows, cut, that cannot be read by chunks: never Stan's whole-size body, a
  ////  named error instead, his rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(N))
      && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
    throw std::domain_error(
        "auto-chunking: positive_ordered_constrain of an x the engine holds for another operation cannot run "
        "by chunks yet (rows bigger than min(50, chunk_size))");
  }

  arena_t<T> arena_x = x;
  Eigen::VectorXd y_val(N);
  arena_t<Eigen::VectorXd> exp_x(N);

  exp_x(0) = std::exp(value_of(arena_x)(0));
  y_val(0) = exp_x.coeff(0);
  for (int n = 1; n < N; ++n) {
    exp_x(n) = std::exp(value_of(arena_x)(n));
    y_val(n) = y_val.coeff(n - 1) + exp_x.coeff(n);
  }

  arena_t<ret_type> y = y_val;

  reverse_pass_callback([arena_x, exp_x, y]() mutable {
    const size_t N = arena_x.size();
    double rolling_adjoint_sum = 0.0;

    for (int n = N; --n >= 0;) {
      rolling_adjoint_sum += y.adj().coeff(n);
      arena_x.adj().coeffRef(n) += exp_x.coeff(n) * rolling_adjoint_sum;
    }
  });

  return ret_type(y);
}

}  // namespace math
}  // namespace stan
#endif
