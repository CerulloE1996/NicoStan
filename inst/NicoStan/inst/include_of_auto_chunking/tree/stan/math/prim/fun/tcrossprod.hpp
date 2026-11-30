#ifndef STAN_MATH_PRIM_FUN_TCROSSPROD_HPP
#define STAN_MATH_PRIM_FUN_TCROSSPROD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/tcrossprod_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <algorithm>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/typedefs.hpp>

namespace stan {
namespace math {

/**
 * Returns the result of post-multiplying a matrix by its
 * own transpose.
 *
 * @tparam T type of the matrix (must be derived from \c Eigen::MatrixBase)
 * @param M Matrix to multiply.
 * @return M times its transpose.
 */
template <typename T, require_eigen_vt<std::is_arithmetic, T>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (agent 087, 25 Nov: a K x K result of numbers is given as a view of its numbers in the storage made once
////  (functions/draws_of_an_rng_in_storage_made_once.hpp, as the _rng results of numbers are), so no K x K matrix is
////  made; the model's assign copies the view into its own matrix, as it copies Stan's result)
inline std::conditional_t<std::is_same<value_type_t<T>, double>::value,
                          Eigen::Map<plain_type_t<decltype(std::declval<const T&>() * std::declval<const T&>().transpose())>>,
                          plain_type_t<decltype(std::declval<const T&>() * std::declval<const T&>().transpose())>>
#else
inline Eigen::Matrix<value_type_t<T>, T::RowsAtCompileTime,
                     T::RowsAtCompileTime>
#endif
tcrossprod(const T& M) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the type of the K x K result, Matrix<value_type_t<T>, Rows, Rows>: a type, nothing made)
  using nico_matrix_of_the_result = plain_type_t<decltype(M * M.transpose())>;
  const long nico_elements = std::max(static_cast<long>(M.rows()) * static_cast<long>(M.rows()),
                                      static_cast<long>(M.size()));
  if constexpr (std::is_same<value_type_t<T>, double>::value) {
    //// (chunk by chunk over the result's columns in functions/multiply.hpp, tcrossprod_of_numbers_by_chunks: M a
    ////  matrix or a view of one whose numbers are read in place)
    if constexpr (::nico::chunked_functions::tcrossprod_takes<T>()) {
      if (::nico::chunked_functions::runs_by_chunks(nico_elements)) {
        return ::nico::chunked_functions::tcrossprod_of_numbers_by_chunks<nico_matrix_of_the_result>(M);
      }
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("tcrossprod", nico_elements);
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<T>, T::RowsAtCompileTime, T::RowsAtCompileTime> {
#endif

  if (M.rows() == 0) {
    return {};
  }
  const auto& M_ref = to_ref(M);
  if (M.rows() == 1) {
    return M_ref * M_ref.transpose();
  }
  Eigen::Matrix<value_type_t<T>, T::RowsAtCompileTime, T::RowsAtCompileTime>
      result(M.rows(), M.rows());
  return result.setZero().template selfadjointView<Eigen::Upper>().rankUpdate(
      M_ref);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (std::is_same<value_type_t<T>, double>::value) {
    //// (at most min(50, chunk_size) elements, or no evaluation runs: Stan's own body, its result given in the storage
    ////  made once as above)
    const nico_matrix_of_the_result nico_result = ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    Eigen::Map<nico_matrix_of_the_result> nico_view
        = ::nico::chunked_functions::eigen_of_draws_in_storage_made_once<nico_matrix_of_the_result>(
            nico_result.rows(), nico_result.cols());
    nico_view = nico_result;
    return nico_view;
  } else if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(M)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tcrossprod>(M)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_tcrossprod, false>(
          [](const auto&... nico_a) { return tcrossprod(nico_a...); }, M);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(M)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return tcrossprod(nico_a...); }(M));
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
