#ifndef STAN_MATH_REV_FUN_VARIANCE_HPP
#define STAN_MATH_REV_FUN_VARIANCE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/variance_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/variance.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/rev/fun/sum.hpp>
#endif
#include <vector>

namespace stan {
namespace math {
namespace internal {

inline var calc_variance(size_t size, const var* dtrs) {
  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: what reaches Stan's own body bigger than min(50,
  ////  chunk_size) stops with the error naming it, until the chunked route of its owner, Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: variance of vars no route takes, bigger than min(50, chunk_size), cannot run by chunks yet",
      static_cast<long>(size));
#endif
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
inline var variance(const std::vector<var>& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut VR4 a: a std::vector of vars read by chunks takes stock calc_variance's one node chunk by chunk,
  ////  functions/variance.hpp variance_by_chunks, under the gate of the Eigen overload below)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
      && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
    return ::nico::chunked_functions::variance_by_chunks(v);
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (SB6 (2) b: calc_variance makes diff and its partials of v.size(), so the named stop stands first here too)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("variance", static_cast<long>(v.size()));
#endif

  check_nonzero_size("variance", "v", v);
  if (v.size() == 1) {
    return var{0.0};
  }
  return {internal::calc_variance(v.size(), &v[0])};

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance, false>(
          [](const auto&... nico_a) { return variance(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return variance(nico_a...); }(v));
    } else {
      if (v.size() > 1
          && (::nico::auto_chunking::is_a_held_op_array(v)
              || ::nico::auto_chunking::is_a_nuisance_array(v))
          && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(v.size()))
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))) {
        const Eigen::Matrix<stan::math::var_value<double>, -1, 1> tv = stan::math::to_vector(v);
        const stan::math::var mu = stan::math::divide(stan::math::sum(tv), static_cast<double>(tv.size()));
        return stan::math::divide(stan::math::dot_self(stan::math::subtract(tv, mu)), static_cast<double>(tv.size() - 1));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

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
  if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                || std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::variance_by_chunks(m);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("variance", static_cast<long>(m.size()));
#endif

  const auto& mat = to_ref(m);
  check_nonzero_size("variance", "m", mat);
  if (mat.size() == 1) {
    return var{0.0};
  }
  return {internal::calc_variance(mat.size(), mat.data())};

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance, false>(
          [](const auto&... nico_a) { return variance(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return variance(nico_a...); }(m));
    } else {
      if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const Eigen::Index n = m.size();
        bool nico_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
          using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
          const auto& st = reinterpret_cast<const row_st_t&>(m);
          nico_held = st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else {
          using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
          const auto& st = reinterpret_cast<const col_st_t&>(m);
          nico_held = st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
        }
        if (n > 1 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || nico_held) && ::nico::auto_chunking::buffer_can_wait(n)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          //// (cut VR1: a column by reference, never a copy of its R elements made during sampling)
          auto as_col = [&m]() -> decltype(auto) {
            if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(m);
            } else {
              return (m);
            }
          };
          const auto& col_m = as_col();
          const stan::math::var mean_v = stan::math::sum(col_m) / static_cast<double>(n);
          return stan::math::dot_self(stan::math::subtract(col_m, mean_v)) / static_cast<double>(n - 1);
        }
      } else if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        const Eigen::Index R = m.rows();
        const Eigen::Index C = m.cols();
        const Eigen::Index total = R * C;
        if (total > 1 && C > 0
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))
            && reinterpret_cast<const mat_st_t&>(m).nico_in_columns()) {
          stan::math::var s(0.0);
          for (Eigen::Index j = 0; j < C; j++) {
            s += stan::math::sum(stan::math::col(m, static_cast<int>(j + 1)));
          }
          const stan::math::var mean_v = s / static_cast<double>(total);
          stan::math::var ss(0.0);
          for (Eigen::Index j = 0; j < C; j++) {
            ss += stan::math::dot_self(stan::math::subtract(stan::math::col(m, static_cast<int>(j + 1)), mean_v));
          }
          return ss / static_cast<double>(total - 1);
        } else if (total > 1 && R > 0
                   && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && reinterpret_cast<const mat_st_t&>(m).nico_in_rows()) {
          stan::math::var s(0.0);
          for (Eigen::Index i = 0; i < R; i++) {
            s += stan::math::sum(stan::math::to_vector(stan::math::row(m, static_cast<int>(i + 1))));
          }
          const stan::math::var mean_v = s / static_cast<double>(total);
          stan::math::var ss(0.0);
          for (Eigen::Index i = 0; i < R; i++) {
            ss += stan::math::dot_self(stan::math::subtract(stan::math::to_vector(stan::math::row(m, static_cast<int>(i + 1))), mean_v));
          }
          return ss / static_cast<double>(total - 1);
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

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
  //// (cut VR4 b: above min(48, chunk_size - 1), stock's own lines below chunk by chunk on x's values and adjoints
  ////  where they are, functions/variance.hpp variance_of_a_var_matrix_by_chunks; no arena_diff of x.size())
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
    return ::nico::chunked_functions::variance_of_a_var_matrix_by_chunks(x);
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  check_nonzero_size("variance", "x", x);

  if (x.size() == 1) {
    return 0.0;
  }

  //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
  ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix bigger than min(50, chunk_size) stops
  ////  with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: variance of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(x.size()));
#endif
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
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance, false>(
          [](const auto&... nico_a) { return variance(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return variance(nico_a...); }(x));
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
