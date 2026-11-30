#ifndef STAN_MATH_REV_CONSTRAINT_SIMPLEX_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_SIMPLEX_CONSTRAIN_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <cmath>
#include <tuple>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/simplex_constrain_declared.hpp>

//// (auto-chunking: a plain column of vars of K rows bigger than min(50, chunk_size), read by chunks, runs Stan's own
////  body below chunk by chunk, NicoStan/auto_chunking_in_var/functions/simplex_constrain.hpp)
#define NICO_A_SIMPLEX_RUN_BY_CHUNKS(T)                                                              \
  (stan::is_eigen_col_vector<T>::value && std::is_same<std::decay_t<T>, plain_type_t<T>>::value)
//// (agent 013, 25 Nov: the throw below stopped only a y whose rows are cut, so a y not cut ran Stan's whole body, a
////  fallback; each overload now calls stop_if_stans_whole_body_would_run instead; kept here commented out)
// //// (a y of more than min(50, chunk_size) rows, cut, that cannot be read by chunks: never Stan's whole-size body, a
// ////  named error instead, his rules B03 / G04)
// #define NICO_A_SIMPLEX_THAT_CANNOT_RUN_BY_CHUNKS(y)
//   if (::nico::chunked_functions::runs_by_chunks(static_cast<long>((y).size()) + 1)
//       && ::nico::auto_chunking::rows_are_cut(static_cast<long>((y).size()) + 1)) {
//     throw std::domain_error(
//         "auto-chunking: simplex_constrain of a y the engine holds for another operation cannot run "
//         "by chunks yet (rows bigger than min(50, chunk_size))");
//   }
#endif

namespace stan {
namespace math {

/**
 * Return the simplex corresponding to the specified free vector.
 * A simplex is a vector containing values greater than or equal
 * to 0 that sum to 1.  A vector with (K-1) unconstrained values
 * will produce a simplex of size K.
 *
 * The transform is based on a centered stick-breaking process.
 *
 * @tparam T Type of vector to constrain
 * @param y Free vector input of dimensionality K - 1
 * @return Simplex of dimensionality K
 */
template <typename T, require_rev_col_vector_t<T>* = nullptr>
inline auto simplex_constrain(const T& y) {
  using ret_type = plain_type_t<T>;
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (NICO_A_SIMPLEX_RUN_BY_CHUNKS(T)) {
    if (::nico::chunked_functions::simplex_runs_by_chunks(y)) {
      return ret_type(::nico::chunked_functions::simplex_constrain_by_chunks<false>(y, nullptr));
    }
  }
  // NICO_A_SIMPLEX_THAT_CANNOT_RUN_BY_CHUNKS(y)
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("simplex_constrain", static_cast<long>(y.size()) + 1);
#endif

  size_t N = y.size();
  arena_t<T> arena_y = y;
  arena_t<Eigen::VectorXd> arena_z(N);
  Eigen::VectorXd x_val(N + 1);

  double stick_len(1.0);
  for (Eigen::Index k = 0; k < N; ++k) {
    double log_N_minus_k = std::log(N - k);
    arena_z.coeffRef(k) = inv_logit(arena_y.val().coeff(k) - log_N_minus_k);
    x_val.coeffRef(k) = stick_len * arena_z.coeff(k);
    stick_len -= x_val(k);
  }
  x_val.coeffRef(N) = stick_len;

  arena_t<ret_type> arena_x = x_val;

  if (unlikely(N == 0)) {
    return ret_type(arena_x);
  }

  reverse_pass_callback([arena_y, arena_x, arena_z]() mutable {
    int N = arena_y.size();
    double stick_len_val = arena_x.val().coeff(N);
    double stick_len_adj = arena_x.adj().coeff(N);
    for (Eigen::Index k = N; k-- > 0;) {
      arena_x.adj().coeffRef(k) -= stick_len_adj;
      stick_len_val += arena_x.val().coeff(k);
      stick_len_adj += arena_x.adj().coeff(k) * arena_z.coeff(k);
      double arena_z_adj = arena_x.adj().coeff(k) * stick_len_val;
      arena_y.adj().coeffRef(k)
          += arena_z_adj * arena_z.coeff(k) * (1.0 - arena_z.coeff(k));
    }
  });

  return ret_type(arena_x);
}

/**
 * Return the simplex corresponding to the specified free vector
 * and increment the specified log probability reference with
 * the log absolute Jacobian determinant of the transform.
 *
 * The simplex transform is defined through a centered
 * stick-breaking process.
 *
 * @tparam T type of the vector to constrain
 * @param y Free vector input of dimensionality N.
 * @param lp Log probability reference to increment.
 * @return Simplex of dimensionality N + 1.
 */
template <typename T, require_rev_col_vector_t<T>* = nullptr>
auto simplex_constrain(const T& y, scalar_type_t<T>& lp) {
  using ret_type = plain_type_t<T>;
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (NICO_A_SIMPLEX_RUN_BY_CHUNKS(T)) {
    if (::nico::chunked_functions::simplex_runs_by_chunks(y)) {
      return ret_type(::nico::chunked_functions::simplex_constrain_by_chunks<true>(y, &lp));
    }
  }
  // NICO_A_SIMPLEX_THAT_CANNOT_RUN_BY_CHUNKS(y)
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("simplex_constrain", static_cast<long>(y.size()) + 1);
#endif

  size_t N = y.size();
  arena_t<T> arena_y = y;
  arena_t<Eigen::VectorXd> arena_z(N);
  Eigen::VectorXd x_val(N + 1);

  double stick_len(1.0);
  for (Eigen::Index k = 0; k < N; ++k) {
    double log_N_minus_k = std::log(N - k);
    double adj_y_k = arena_y.val().coeff(k) - log_N_minus_k;
    arena_z.coeffRef(k) = inv_logit(adj_y_k);
    x_val.coeffRef(k) = stick_len * arena_z.coeff(k);
    lp += log(stick_len);
    lp -= log1p_exp(-adj_y_k);
    lp -= log1p_exp(adj_y_k);
    stick_len -= x_val(k);
  }
  x_val.coeffRef(N) = stick_len;

  arena_t<ret_type> arena_x = x_val;

  if (unlikely(N == 0)) {
    return ret_type(arena_x);
  }

  reverse_pass_callback([arena_y, arena_x, arena_z, lp]() mutable {
    int N = arena_y.size();
    double stick_len_val = arena_x.val().coeff(N);
    double stick_len_adj = arena_x.adj().coeff(N);
    for (Eigen::Index k = N; k-- > 0;) {
      arena_x.adj().coeffRef(k) -= stick_len_adj;
      stick_len_val += arena_x.val().coeff(k);
      double log_N_minus_k = std::log(N - k);
      double adj_y_k = arena_y.val().coeff(k) - log_N_minus_k;
      arena_y.adj().coeffRef(k) -= lp.adj() * inv_logit(adj_y_k);
      arena_y.adj().coeffRef(k) += lp.adj() * inv_logit(-adj_y_k);
      stick_len_adj += lp.adj() / stick_len_val;
      stick_len_adj += arena_x.adj().coeff(k) * arena_z.coeff(k);
      double arena_z_adj = arena_x.adj().coeff(k) * stick_len_val;
      arena_y.adj().coeffRef(k)
          += arena_z_adj * arena_z.coeff(k) * (1.0 - arena_z.coeff(k));
    }
  });

  return ret_type(arena_x);
}

}  // namespace math
}  // namespace stan
#endif
