#ifndef STAN_MATH_REV_FUN_VARIANCE_HPP
#define STAN_MATH_REV_FUN_VARIANCE_HPP
#include <NicoStan/auto_chunking_in_var/hooks.hpp>

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/variance.hpp>
#include <vector>

namespace stan {
namespace math {
namespace internal {

inline var calc_variance(size_t size, const var* dtrs) {
  vari** varis = ChainableStack::instance_->memalloc_.alloc_array<vari*>(size);
  double* partials
      = ChainableStack::instance_->memalloc_.alloc_array<double>(size);

  Eigen::Map<const vector_v> dtrs_map(dtrs, size);
  Eigen::Map<vector_vi>(varis, size) = dtrs_map.vi();
  vector_d dtrs_vals = dtrs_map.val();

  vector_d diff = dtrs_vals.array() - dtrs_vals.mean();
  double size_m1 = size - 1;
  Eigen::Map<vector_d>(partials, size) = 2 * diff.array() / size_m1;
  double variance = diff.squaredNorm() / size_m1;

  return {new stored_gradient_vari(variance, size, varis, partials)};
}

}  // namespace internal

/**
 * Return the sample variance of the specified standard
 * vector.  Raise domain error if size is not greater than zero.
 *
 * @param[in] v a vector
 * @return sample variance of specified vector
 */

#ifdef NICOSTAN_AUTO_CHUNKING
#ifndef NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_VARIANCE
#define NICOSTAN_FALLBACK_OF_NICO_UNHOOKED_VARIANCE
template <typename... NicoArgs>
inline auto nico_unhooked_variance(const NicoArgs&... args) -> decltype(variance(args...)) {
  return variance(args...);
}
#endif
#endif
inline var variance(const std::vector<var>& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(v)>::takes_over) {
    if (::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(v)>::takes_over_now(v)) {
      return ::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(v)>::apply(v);
    }
  }
  {
#endif

  check_nonzero_size("variance", "v", v);
  if (v.size() == 1) {
    return var{0.0};
  }
  return {internal::calc_variance(v.size(), &v[0])};

#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}
#ifdef NICOSTAN_AUTO_CHUNKING
inline var nico_unhooked_variance(const std::vector<var>& v) {
  check_nonzero_size("variance", "v", v);
  if (v.size() == 1) {
    return var{0.0};
  }
  return {internal::calc_variance(v.size(), &v[0])};
}
#endif


/**
 * Return the sample variance of the specified vector, row vector,
 * or matrix.  Raise domain error if size is not greater than
 * zero.
 *
 * @tparam EigMat type inheriting from `EigenBase` that has a `var`
 *  scalar type.
 * @param[in] m input matrix
 * @return sample variance of specified matrix
 */
template <typename EigMat, require_eigen_vt<is_var, EigMat>* = nullptr>
var variance(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(m)>::takes_over) {
    if (::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(m)>::takes_over_now(m)) {
      return ::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(m)>::apply(m);
    }
  }
  {
#endif

  const auto& mat = to_ref(m);
  check_nonzero_size("variance", "m", mat);
  if (mat.size() == 1) {
    return var{0.0};
  }
  return {internal::calc_variance(mat.size(), mat.data())};

#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename EigMat, require_eigen_vt<is_var, EigMat>* = nullptr>
var nico_unhooked_variance(const EigMat& m) {
  const auto& mat = to_ref(m);
  check_nonzero_size("variance", "m", mat);
  if (mat.size() == 1) {
    return var{0.0};
  }
  return {internal::calc_variance(mat.size(), mat.data())};
}
#endif


/**
 * Return the sample variance of the var_value matrix
 * Raise domain error if size is not greater than zero.
 *
 * @tparam Mat input matrix type
 * @param[in] x a input
 * @return sample variance of input
 */
template <typename Mat, require_var_matrix_t<Mat>* = nullptr>
inline var variance(const Mat& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(x)>::takes_over) {
    if (::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(x)>::takes_over_now(x)) {
      return ::nico::chunked_var::hook<::nico::chunked_var::tag_variance, decltype(x)>::apply(x);
    }
  }
  {
#endif

  check_nonzero_size("variance", "x", x);

  if (x.size() == 1) {
    return 0.0;
  }

  double mean = x.val().mean();
  arena_t<promote_scalar_t<double, Mat>> arena_diff(x.rows(), x.cols());

  double squaredNorm = 0.0;
  for (Eigen::Index i = 0; i < arena_diff.size(); ++i) {
    double diff = x.val().coeff(i) - mean;
    arena_diff.coeffRef(i) = diff;
    squaredNorm += diff * diff;
  }

  var res = squaredNorm / (x.size() - 1);

  reverse_pass_callback([x, res, arena_diff]() mutable {
    x.adj() += (2.0 * res.adj() / (x.size() - 1)) * arena_diff;
  });

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  }
#endif
}
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename Mat, require_var_matrix_t<Mat>* = nullptr>
inline var nico_unhooked_variance(const Mat& x) {
  check_nonzero_size("variance", "x", x);

  if (x.size() == 1) {
    return 0.0;
  }

  double mean = x.val().mean();
  arena_t<promote_scalar_t<double, Mat>> arena_diff(x.rows(), x.cols());

  double squaredNorm = 0.0;
  for (Eigen::Index i = 0; i < arena_diff.size(); ++i) {
    double diff = x.val().coeff(i) - mean;
    arena_diff.coeffRef(i) = diff;
    squaredNorm += diff * diff;
  }

  var res = squaredNorm / (x.size() - 1);

  reverse_pass_callback([x, res, arena_diff]() mutable {
    x.adj() += (2.0 * res.adj() / (x.size() - 1)) * arena_diff;
  });

  return res;
}
#endif


}  // namespace math
}  // namespace stan
#endif
