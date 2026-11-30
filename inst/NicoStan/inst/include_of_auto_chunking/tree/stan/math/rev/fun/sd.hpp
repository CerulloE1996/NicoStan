#ifndef STAN_MATH_REV_FUN_SD_HPP
#define STAN_MATH_REV_FUN_SD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/variance_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/inv_sqrt.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/sd.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/rev/fun/sum.hpp>
#endif
#include <cmath>
#include <vector>

namespace stan {
namespace math {

/**
 * Return the sample standard deviation of a variable which
 * inherits from EigenBase.
 *
 * @tparam T Input type
 * @param[in] x input
 * @return sample standard deviation
 * @throw domain error  size is not greater than zero.
 */
template <typename T, require_eigen_st<is_var, T>* = nullptr>
var sd(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut SD1: a column or row of vars read by chunks takes stock sd's own one node chunk by chunk,
  ////  functions/variance.hpp sd_by_chunks, under variance's own gate (rev/fun/variance.hpp); the sum / subtract /
  ////  dot_self composite below, which made a whole column for x - mean, stays for every other case)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var, 1, -1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::sd_by_chunks(x);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  using std::sqrt;
  using T_vi = promote_scalar_t<vari*, T>;
  using T_d = promote_scalar_t<double, T>;

  check_nonzero_size("sd", "x", x);

  if (x.size() == 1) {
    return 0.0;
  }
  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: what reaches Stan's own body bigger than min(50,
  ////  chunk_size) stops with the error naming it, until the chunked route of its owner, Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sd", static_cast<long>(x.size()));
#endif

  vari** varis
      = ChainableStack::instance_->memalloc_.alloc_array<vari*>(x.size());
  double* partials
      = ChainableStack::instance_->memalloc_.alloc_array<double>(x.size());
  Eigen::Map<T_vi> varis_map(varis, x.rows(), x.cols());
  Eigen::Map<T_d> partials_map(partials, x.rows(), x.cols());

  varis_map = x.vi();
  T_d dtrs_val = x.val();
  double mean = dtrs_val.mean();
  T_d diff = dtrs_val.array() - mean;
  double sum_of_squares = diff.squaredNorm();
  double size_m1 = x.size() - 1;
  double sd = sqrt(sum_of_squares / size_m1);

  if (sum_of_squares < 1e-20) {
    partials_map.fill(inv_sqrt(static_cast<double>(x.size())));
  } else {
    partials_map = diff.array() / (sd * size_m1);
  }
  return var(new stored_gradient_vari(sd, x.size(), varis, partials));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd, false>(
          [](const auto&... nico_a) { return sd(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sd(nico_a...); }(x));
    } else {
      //// (a column of vars the engine holds: sum, subtract and dot_self on the operand itself, each with its own
      ////  route; the row vector's route (a whole to_vector copy), the by-value copy of the column made by the old
      ////  as_col, the matrix held in rows (to_vector(row) copies) and the std::vector route (to_vector(m)) are
      ////  deleted, their copy is in backup_of_the_tree_file_before_agent_06b__stan__math__rev__fun__sd.txt)
      //// (cut SD1, A1: these routes compose sum / subtract / dot_self / sqrt in place of stock 2.6.2 rev/fun/sd.hpp's
      ////  one callback; a held x takes sd_by_chunks above or Stan's own body, behind the named stop)
#if 0
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        const Eigen::Index n = x.size();
        using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
        const auto& st = reinterpret_cast<const col_st_t&>(x);
        const bool nico_held = st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
        if (n > 1 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) || nico_held) && ::nico::auto_chunking::buffer_can_wait(n)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          const stan::math::var mean_v = stan::math::sum(x) / static_cast<double>(n);
          const stan::math::var ss = stan::math::dot_self(stan::math::subtract(x, mean_v));
          if (ss.val() >= 1e-20) {
            return stan::math::sqrt(ss / static_cast<double>(n - 1));
          }
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
        const Eigen::Index total = R * C;
        if (total > 1 && C > 0
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))
            && reinterpret_cast<const mat_st_t&>(x).nico_in_columns()) {
          stan::math::var s(0.0);
          for (Eigen::Index j = 0; j < C; j++) {
            s += stan::math::sum(stan::math::col(x, static_cast<int>(j + 1)));
          }
          const stan::math::var mean_v = s / static_cast<double>(total);
          stan::math::var ss(0.0);
          for (Eigen::Index j = 0; j < C; j++) {
            ss += stan::math::dot_self(stan::math::subtract(stan::math::col(x, static_cast<int>(j + 1)), mean_v));
          }
          if (ss.val() >= 1e-20) {
            return stan::math::sqrt(ss / static_cast<double>(total - 1));
          }
        }
      }
#endif
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the sample standard deviation of the var_value matrix
 *
 * @tparam T Input type
 * @param[in] x input matrix
 * @return sample standard deviation of specified matrix
 * @throw domain error  size is not greater than zero.
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
var sd(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  check_nonzero_size("sd", "x", x);

  if (x.size() == 1) {
    return 0.0;
  }

  //// (the old route of a fixed width of 32 removed 25 Nov: Stan's own body below; the file before the edit:
  ////  fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix bigger than min(50, chunk_size) stops
  ////  with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sd", static_cast<long>(x.size()));
#endif
  auto arena_diff = to_arena((x.val().array() - x.val().mean()).matrix());
  double sum_of_squares = arena_diff.squaredNorm();
  double sd = std::sqrt(sum_of_squares / (x.size() - 1));

  return make_callback_vari(sd, [x, arena_diff](const auto& res) mutable {
    x.adj() += (res.adj() / (res.val() * (x.size() - 1))) * arena_diff;
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd, false>(
          [](const auto&... nico_a) { return sd(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sd(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the sample standard deviation of the specified std vector, column
 * vector, row vector, matrix, or std vector of any of these types.
 *
 * @tparam T Input type
 * @param[in] m input matrix
 * @return sample standard deviation
 * @throw domain error  size is not greater than zero.
 */
template <typename T, require_std_vector_st<is_var, T>* = nullptr>
auto sd(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return apply_vector_unary<T>::reduce(m, [](const auto& x) { return sd(x); });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd, false>(
          [](const auto&... nico_a) { return sd(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sd(nico_a...); }(m));
    } else {
      //// (the std::vector route, a whole to_vector(m) copy, is deleted: Stan's body below maps the array and meets
      ////  the stop of the Eigen overload; its copy is in backup_of_the_tree_file_before_agent_06b__stan__math__rev__fun__sd.txt)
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
