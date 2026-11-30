#ifndef STAN_MATH_PRIM_FUN_MULTIPLY_LOWER_TRI_SELF_TRANSPOSE_HPP
#define STAN_MATH_PRIM_FUN_MULTIPLY_LOWER_TRI_SELF_TRANSPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <algorithm>
#endif

#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/square.hpp>

namespace stan {
namespace math {

/**
 * Returns the result of multiplying the lower triangular
 * portion of the input matrix by its own transpose.
 *
 * @param L Matrix to multiply.
 * @return The lower triangular values in L times their own
 * transpose.
 */
template <typename EigMat, require_eigen_matrix_dynamic_t<EigMat>* = nullptr,
          require_not_st_autodiff<EigMat>* = nullptr>
inline matrix_d multiply_lower_tri_self_transpose(const EigMat& L) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> matrix_d {
  //// (agent 102, 25 Nov: numbers only; stock's return type is a whole K x K matrix_d of its own, which no route can
  ////  give without making it, so above min(50, chunk_size) elements inside an evaluation the call stops by name)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "multiply_lower_tri_self_transpose",
      static_cast<long>(L.rows() * L.rows() > L.size() ? L.rows() * L.rows() : L.size()));
#endif
  int K = L.rows();
  if (K == 0) {
    return L;
  }
  if (K == 1) {
    matrix_d result(1, 1);
    result.coeffRef(0) = square(L.coeff(0, 0));
    return result;
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  const int J = static_cast<int>(L.cols());
  matrix_d LLt(K, K);
  double* const out = LLt.data();
  const int J_eff = (J < K) ? J : K;
  if (J_eff <= 0) {
    std::fill(out, out + static_cast<std::size_t>(K) * static_cast<std::size_t>(K), 0.0);
    return LLt;
  }
  const auto& L_ref = to_ref(L);
  for (int m = 0; m < K; m++) {
    const double lm0 = L_ref.coeff(m, 0);
    double* const col_m = out + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
    col_m[m] = lm0 * lm0;
    for (int n = m + 1; n < K; n++) {
      col_m[n] = lm0 * L_ref.coeff(n, 0);
    }
  }
  for (int c = 1; c < J_eff; c++) {
    for (int m = c; m < K; m++) {
      const double lmc = L_ref.coeff(m, c);
      double* const col_m = out + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
      col_m[m] += lmc * lmc;
      for (int n = m + 1; n < K; n++) {
        col_m[n] += lmc * L_ref.coeff(n, c);
      }
    }
  }
  for (int m = 0; m < K; m++) {
    const double* const col_m = out + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
    for (int n = m + 1; n < K; n++) {
      out[static_cast<std::size_t>(n) * static_cast<std::size_t>(K) + m] = col_m[n];
    }
  }
  return LLt;
#else
  int J = L.cols();
  matrix_d LLt(K, K);
  matrix_d Lt = L.transpose();
  for (int m = 0; m < K; ++m) {
    int k = (J < m + 1) ? J : m + 1;
    LLt(m, m) = Lt.col(m).head(k).squaredNorm();
    for (int n = (m + 1); n < K; ++n) {
      LLt(n, m) = LLt(m, n) = Lt.col(m).head(k).dot(Lt.col(n).head(k));
    }
  }
  return LLt;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(L)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply_lower_tri_self_transpose>(L)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply_lower_tri_self_transpose, false>(
          [](const auto&... nico_a) { return multiply_lower_tri_self_transpose(nico_a...); }, L);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(L)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply_lower_tri_self_transpose(nico_a...); }(L));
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
