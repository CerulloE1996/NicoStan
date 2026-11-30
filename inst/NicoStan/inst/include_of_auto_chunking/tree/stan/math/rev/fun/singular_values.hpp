#ifndef STAN_MATH_REV_FUN_SINGULAR_VALUES_HPP
#define STAN_MATH_REV_FUN_SINGULAR_VALUES_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/jacobi_svd_routes_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>

namespace stan {
namespace math {

/**
 * Return the singular values of the specified matrix.
 *
 * Adjoint update equation comes from Equation (4) in Differentiable Programming
 * Tensor Networks(H. Liao, J. Liu, et al., arXiv:1903.09650).
 *
 * @tparam EigMat type of input matrix
 * @param m MxN input matrix
 * @return Singular values of matrix
 */
template <typename EigMat, require_rev_matrix_t<EigMat>* = nullptr>
inline auto singular_values(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value or a plain matrix of vars of more than min(50, chunk_size) elements: Stan's own body below over the
  ////  store of the evaluation, Eigen's JacobiSVD steps and Stan's own reverse by chunks of columns,
  ////  functions/jacobi_svd_in_the_store.hpp)
  if constexpr (is_var_matrix<std::decay_t<EigMat>>::value
                || std::is_same<std::decay_t<EigMat>, plain_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::singular_values_by_chunks<
          return_var_matrix_t<Eigen::Matrix<double, -1, 1>, EigMat>>(m);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("singular_values", static_cast<long>(m.size()));
#endif

  using ret_type = return_var_matrix_t<Eigen::Matrix<double, -1, 1>, EigMat>;
  if (unlikely(m.size() == 0)) {
    return ret_type(Eigen::Matrix<double, -1, 1>(0));
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (no fallback, his rules B03 / G04, 25 Nov: the old reverse of a fixed width of 32 is gone; no chunked route of
  ////  the decomposition exists yet, so a matrix bigger than min(50, chunk_size) stops with the error naming it)
  //// (agent 092, 25 Nov: the chunked route above takes the call now, and the named stop is
  ////  stop_if_stans_whole_body_would_run before the body; the earlier stop kept here as a comment)
  // ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
  //     "auto-chunking: singular_values of a matrix of vars bigger than min(50, chunk_size) cannot run by chunks yet",
  //     static_cast<long>(m.size()));
#endif
  auto arena_m = to_arena(m);

  Eigen::JacobiSVD<Eigen::Matrix<double, -1, -1>> svd(
      arena_m.val(), Eigen::ComputeThinU | Eigen::ComputeThinV);

  arena_t<ret_type> singular_values = svd.singularValues();

  auto arena_U = to_arena(svd.matrixU());
  auto arena_V = to_arena(svd.matrixV());

  //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
  ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  reverse_pass_callback([arena_m, arena_U, singular_values, arena_V]() mutable {
    arena_m.adj()
        += arena_U * singular_values.adj().asDiagonal() * arena_V.transpose();
  });

  return ret_type(singular_values);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_singular_values>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_singular_values, false>(
          [](const auto&... nico_a) { return singular_values(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return singular_values(nico_a...); }(m));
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
