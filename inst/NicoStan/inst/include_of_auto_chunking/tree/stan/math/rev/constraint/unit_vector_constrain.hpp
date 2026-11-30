#ifndef STAN_MATH_REV_CONSTRAINT_UNIT_VECTOR_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_UNIT_VECTOR_CONSTRAIN_HPP

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/unit_vector_constrain_declared.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the unit length vector corresponding to the free vector y.
 * See https://en.wikipedia.org/wiki/N-sphere#Generating_random_points
 *
 * @tparam EigMat type inheriting from `EigenBase` that has a `var`
 *  scalar type.
 * @param y vector of K unrestricted variables
 * @return Unit length vector of dimension K
 **/
template <typename T, require_rev_col_vector_t<T>* = nullptr>
inline auto unit_vector_constrain(const T& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a plain column of vars: Stan's own body chunk by chunk, functions/unit_vector_constrain.hpp)
  if constexpr (is_eigen<T>::value && std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::unit_vector_runs_by_chunks(y)) {
      return ::nico::chunked_functions::unit_vector_constrain_by_chunks<false>(y, nullptr);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("unit_vector_constrain", static_cast<long>(y.size()));
#endif
  using ret_type = return_var_matrix_t<T>;
  check_nonzero_size("unit_vector", "y", y);

  arena_t<T> arena_y = y;
  arena_t<promote_scalar_t<double, T>> arena_y_val = arena_y.val();

  const double r = arena_y_val.norm();
  arena_t<ret_type> res = arena_y_val / r;

  reverse_pass_callback([arena_y, res, r, arena_y_val]() mutable {
    arena_y.adj() += res.adj() / r
                     - arena_y_val
                           * ((arena_y_val.array() * res.adj().array()).sum()
                              / (r * r * r));
  });

  return ret_type(res);
}

/**
 * Return the unit length vector corresponding to the free vector y.
 * See https://en.wikipedia.org/wiki/N-sphere#Generating_random_points
 *
 * @tparam EigMat type inheriting from `EigenBase` that has a `var`
 *  scalar type.
 * @param y vector of K unrestricted variables
 * @return Unit length vector of dimension K
 * @param lp Log probability reference to increment.
 **/
template <typename T, require_eigen_col_vector_vt<is_var, T>* = nullptr>
inline auto unit_vector_constrain(const T& y, var& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a plain column of vars: Stan's own body and its lp term -0.5 dot_self(y) chunk by chunk)
  if constexpr (std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::unit_vector_runs_by_chunks(y)) {
      return ::nico::chunked_functions::unit_vector_constrain_by_chunks<true>(y, &lp);
    }
  }
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("unit_vector_constrain", static_cast<long>(y.size()));
#endif
  const auto& y_ref = to_ref(y);
  auto x = unit_vector_constrain(y_ref);
  lp -= 0.5 * dot_self(y_ref);
  return x;
}

/**
 * Return the unit length vector corresponding to the free vector y.
 * See https://en.wikipedia.org/wiki/N-sphere#Generating_random_points
 *
 * @tparam EigMat type inheriting from `EigenBase` that has a `var`
 *  scalar type.
 * @param y vector of K unrestricted variables
 * @return Unit length vector of dimension K
 * @param lp Log probability reference to increment.
 **/
template <typename T, require_var_col_vector_t<T>* = nullptr>
inline auto unit_vector_constrain(const T& y, var& lp) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var of a column, var_value<Eigen::Matrix<double, -1, 1>>: no chunked route reads it yet)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("unit_vector_constrain", static_cast<long>(y.size()));
#endif
  auto x = unit_vector_constrain(y);
  lp -= 0.5 * dot_self(y);
  return x;
}

}  // namespace math
}  // namespace stan
#endif
