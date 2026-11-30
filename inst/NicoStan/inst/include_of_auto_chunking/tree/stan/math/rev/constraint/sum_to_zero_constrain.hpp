#ifndef STAN_MATH_REV_CONSTRAINT_SUM_TO_ZERO_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_SUM_TO_ZERO_CONSTRAIN_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/constraint/sum_to_zero_constrain.hpp>
#include <cmath>
#include <tuple>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sum_to_zero_constrain_declared.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return a vector with sum zero corresponding to the specified
 * free vector.
 *
 * The sum-to-zero transform is defined using a modified version of
 * the inverse of the isometric log ratio transform (ILR).
 * See:
 * Egozcue, Juan Jose; Pawlowsky-Glahn, Vera; Mateu-Figueras, Gloria;
 * Barcelo-Vidal, Carles (2003), "Isometric logratio transformations for
 * compositional data analysis", Mathematical Geology, 35 (3): 279–300,
 * doi:10.1023/A:1023818214614, S2CID 122844634
 *
 * This implementation is closer to the description of the same using "pivot
 * coordinates" in
 * Filzmoser, P., Hron, K., Templ, M. (2018). Geometrical Properties of
 * Compositional Data. In: Applied Compositional Data Analysis. Springer Series
 * in Statistics. Springer, Cham. https://doi.org/10.1007/978-3-319-96422-5_3
 *
 * This is a linear transform, with no Jacobian.
 *
 * @tparam T type of the vector
 * @param y Free vector input of dimensionality K - 1.
 * @return Zero-sum vector of dimensionality K.
 */
template <typename T, require_rev_col_vector_t<T>* = nullptr>
//// (agent 014, 25 Nov: with auto-chunking the return type is written out, plain_type_t<T>, so the chunked route and
////  stock's two returns (arena_t<ret_type>, which converts to it) give one type; without the flag, stock's auto)
#ifdef NICOSTAN_AUTO_CHUNKING
inline plain_type_t<T> sum_to_zero_constrain(T&& y) {
#else
inline auto sum_to_zero_constrain(T&& y) {
#endif
  using ret_type = plain_type_t<T>;
  //// (auto-chunking: a read of K rows bigger than min(50, chunk_size) runs Stan's own body chunk by chunk in
  ////  stan/io/deserializer.hpp's read_constrain_sum_to_zero, NicoStan/auto_chunking_in_var/functions/
  ////  sum_to_zero_constrain.hpp; a y of more than min(50, chunk_size) rows, cut, that reaches this whole-size body:
  ////  never run, a named error instead, his rules B03 / G04)
  //// (agent 014, 25 Nov: the thrower kept below as a comment became the recipe's route, then the one stop)
  //// if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()) + 1)
  ////     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(y.size()) + 1)) {
  ////   throw std::domain_error(
  ////       "auto-chunking: sum_to_zero_constrain of a y the engine holds for another operation cannot run "
  ////       "by chunks yet (rows bigger than min(50, chunk_size))");
  //// }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value) {
    if (::nico::chunked_functions::sum_to_zero_runs_by_chunks(y)) {
      return ::nico::chunked_functions::sum_to_zero_constrain_by_chunks(y);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sum_to_zero_constrain",
                                                                static_cast<long>(y.size()) + 1);
#endif
  if (unlikely(y.size() == 0)) {
    return arena_t<ret_type>(Eigen::VectorXd{{0}});
  }
  auto arena_y = to_arena(std::forward<T>(y));
  arena_t<ret_type> arena_z = sum_to_zero_constrain(arena_y.val());

  reverse_pass_callback([arena_y, arena_z]() mutable {
    const auto N = arena_y.size();

    double sum_u_adj = 0;
    for (int i = 0; i < N; ++i) {
      double n = static_cast<double>(i + 1);

      // adjoint of the reverse cumulative sum computed in the forward mode
      sum_u_adj += arena_z.adj()(i);

      // adjoint of the offset subtraction
      double v_adj = -arena_z.adj()(i + 1) * n;

      double w_adj = v_adj + sum_u_adj;

      arena_y.adj()(i) += w_adj / sqrt(n * (n + 1));
    }
  });

  return arena_z;
}

/**
 * Return a vector with sum zero corresponding to the specified
 * free vector.
 *
 * The sum-to-zero transform is defined using a modified version of
 * the inverse of the isometric log ratio transform (ILR).
 * See:
 * Egozcue, Juan Jose; Pawlowsky-Glahn, Vera; Mateu-Figueras, Gloria;
 * Barcelo-Vidal, Carles (2003), "Isometric logratio transformations for
 * compositional data analysis", Mathematical Geology, 35 (3): 279–300,
 * doi:10.1023/A:1023818214614, S2CID 122844634
 *
 * This implementation is closer to the description of the same using "pivot
 * coordinates" in
 * Filzmoser, P., Hron, K., Templ, M. (2018). Geometrical Properties of
 * Compositional Data. In: Applied Compositional Data Analysis. Springer Series
 * in Statistics. Springer, Cham. https://doi.org/10.1007/978-3-319-96422-5_3
 *
 * This is a linear transform, with no Jacobian.
 *
 * @tparam Vec type of the vector
 * @param y Free vector input of dimensionality K - 1.
 * @param lp unused
 * @return Zero-sum vector of dimensionality K.
 */
template <typename T, require_rev_col_vector_t<T>* = nullptr>
inline auto sum_to_zero_constrain(T&& y, scalar_type_t<T>& lp) {
  return sum_to_zero_constrain(std::forward<T>(y));
}

}  // namespace math
}  // namespace stan
#endif
