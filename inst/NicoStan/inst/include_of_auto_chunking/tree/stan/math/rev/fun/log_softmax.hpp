#ifndef STAN_MATH_REV_FUN_LOG_SOFTMAX_HPP
#define STAN_MATH_REV_FUN_LOG_SOFTMAX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/softmax.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/log_softmax.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#endif
#include <cmath>
#include <vector>

namespace stan {
namespace math {

namespace internal {

class log_softmax_elt_vari : public vari {
 private:
  vari** alpha_;
  const double* softmax_alpha_;
  const int size_;  // array sizes
  const int idx_;   // in in softmax output

 public:
  log_softmax_elt_vari(double val, vari** alpha, const double* softmax_alpha,
                       int size, int idx)
      : vari(val),
        alpha_(alpha),
        softmax_alpha_(softmax_alpha),
        size_(size),
        idx_(idx) {}
  void chain() {
    for (int m = 0; m < size_; ++m) {
      if (m == idx_) {
        alpha_[m]->adj_ += adj_ * (1 - softmax_alpha_[m]);
      } else {
        alpha_[m]->adj_ -= adj_ * softmax_alpha_[m];
      }
    }
  }
};
}  // namespace internal

/**
 * Return the log softmax of the specified vector
 *
 * @tparam T type of input
 * @param x input
 * @return softmax of the input
 * @throw std::domain_error if the input size is 0
 */
template <typename T, require_eigen_st<is_var, T>* = nullptr>
auto log_softmax(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  const int a_size = x.size();

  check_nonzero_size("log_softmax", "x", x);

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (NicoStan: a vector of min(49, chunk_size) vars or more runs below as max, subtract, exp, sum and log, each
  ////  chunked in its own file; one of fewer than min(49, chunk_size) elements runs here with its small buffer; the old fixed
  ////  32-element route with its whole arena copies is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::auto_chunking::more_than_one_chunk() && a_size > 0
      && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(a_size))) {
    arena_t<plain_type_t<T>> x_arena = x;
    const Eigen::Index n = x_arena.size();
    //// (the small route's buffer at 48, the rule's ceiling, under the engine's own guard; n <= 48 by the test above)
    if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
      std::array<double, 48> sm_buf;
      double max_val = x_arena.val().coeff(0);
      for (Eigen::Index k = 1; k < n; k++) {
        const double v = x_arena.val().coeff(k);
        if (v > max_val) {
          max_val = v;
        }
      }
      double sum_exp = 0.0;
      for (Eigen::Index k = 0; k < n; k++) {
        const double e = std::exp(x_arena.val().coeff(k) - max_val);
        sm_buf[static_cast<std::size_t>(k)] = e;
        sum_exp += e;
      }
      const double lse = max_val + std::log(sum_exp);
      const double inv_sum = 1.0 / sum_exp;
      arena_t<plain_type_t<T>> res(x_arena.rows(), x_arena.cols());
      for (Eigen::Index k = 0; k < n; k++) {
        sm_buf[static_cast<std::size_t>(k)] *= inv_sum;
        res.coeffRef(k) = stan::math::var(x_arena.val().coeff(k) - lse);
      }
      reverse_pass_callback([x_arena, sm_buf, res, n]() mutable {
        double sum_adj = 0.0;
        for (Eigen::Index k = 0; k < n; k++) {
          sum_adj += res.adj().coeff(k);
        }
        if (sum_adj == 0.0) {
          for (Eigen::Index k = 0; k < n; k++) {
            x_arena.adj().coeffRef(k) += res.adj().coeff(k);
          }
        } else {
          for (Eigen::Index k = 0; k < n; k++) {
            x_arena.adj().coeffRef(k)
                += res.adj().coeff(k) - sum_adj * sm_buf[static_cast<std::size_t>(k)];
          }
        }
      });
      return plain_type_t<T>(res);
    }
  }
  //// (a vector of min(49, chunk_size) vars or more which no route takes: stops naming the call, never Stan's
  ////  whole-size body during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(a_size))) {
    throw std::domain_error(
        "auto-chunking: log_softmax of min(49, chunk_size) vars or more that no route takes cannot run by chunks "
        "yet");
  }
#endif
  const auto& x_ref = to_ref(x);

  vari** x_vi_array
      = ChainableStack::instance_->memalloc_.alloc_array<vari*>(a_size);
  Eigen::Map<vector_vi>(x_vi_array, a_size) = x_ref.vi();

  vector_d x_d = x_ref.val();

  // fold logic of math::softmax() and math::log_softmax()
  // to save computations

  vector_d diff = (x_d.array() - x_d.maxCoeff());
  vector_d softmax_x_d = diff.array().exp();
  double sum = softmax_x_d.sum();
  vector_d log_softmax_x_d = diff.array() - std::log(sum);

  // end fold
  double* softmax_x_d_array
      = ChainableStack::instance_->memalloc_.alloc_array<double>(a_size);
  Eigen::Map<vector_d>(softmax_x_d_array, a_size) = softmax_x_d.array() / sum;

  plain_type_t<T> log_softmax_x(a_size);
  for (int k = 0; k < a_size; ++k) {
    log_softmax_x(k) = var(new internal::log_softmax_elt_vari(
        log_softmax_x_d[k], x_vi_array, softmax_x_d_array, a_size, k));
  }
  return log_softmax_x;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_softmax>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_softmax, false>(
          [](const auto&... nico_a) { return log_softmax(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_softmax(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
        const auto& nico_st = reinterpret_cast<const col_st_t&>(x);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance() || nico_st.nico_waits();
        if (x.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          const stan::math::var m = stan::math::max(x);
          const Eigen::Matrix<stan::math::var_value<double>, -1, 1> shifted = stan::math::subtract(x, m);
          const stan::math::var lse = stan::math::log(stan::math::sum(stan::math::exp(shifted)));
          return stan::math::subtract(shifted, lse);
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                           && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
        const auto& nico_st = reinterpret_cast<const row_st_t&>(x);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance_row() || nico_st.nico_waits();
        if (x.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return stan::math::transpose(stan::math::log_softmax(stan::math::to_vector(x)));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("log_softmax", ncf::elements_of_an_operand(x));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the log softmax of the specified vector
 *
 * @tparam T type of input
 * @param x input
 * @return softmax of the input
 * @throw std::domain_error if the input size is 0
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto log_softmax(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  check_nonzero_size("log_softmax", "x", x);

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value vector of min(49, chunk_size) elements or more: Stan's own log_softmax (the max, the log of the sum of
  ////  exp(x - max), x - that), chunk by chunk at the calculator's chunk size (for_each_chunk, chunk_size_of), the
  ////  result's values and adjoints in the store of the evaluation made once; its reverse, Stan's own
  ////  x.adj += res.adj - sum(res.adj) exp(res.val), chunk by chunk. One of fewer than min(49, chunk_size) elements runs
  ////  with its small buffer. The old fixed 32-element route with its two whole arena results is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::var_matrix_runs_by_chunks(x)) {
    using result_values_t = plain_type_t<decltype(x.val())>;
    const long n = static_cast<long>(x.size());
    const double* const x_ptr = x.val().data();
    double max_val = -std::numeric_limits<double>::infinity();
    ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
      max_val = std::max(max_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(x_ptr + b, len).maxCoeff());
    });
    double sum_exp = 0.0;
    ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
      sum_exp += (Eigen::Map<const Eigen::Array<double, -1, 1>>(x_ptr + b, len) - max_val).exp().sum();
    });
    const double lse = max_val + std::log(sum_exp);
    double* result_values = nullptr;
    double* result_adjoints = nullptr;
    plain_type_t<T> res = ::nico::chunked_functions::var_matrix_in_the_store_of_the_evaluation<result_values_t>(
        x.rows(), x.cols(), result_values, result_adjoints);
    ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
      Eigen::Map<Eigen::Array<double, -1, 1>>(result_values + b, len)
          = Eigen::Map<const Eigen::Array<double, -1, 1>>(x_ptr + b, len) - lse;
    });
    reverse_pass_callback([x, result_values, result_adjoints, n]() mutable {
      double* const dx_ptr = x.adj().data();
      double sum_adj = 0.0;
      ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
        sum_adj += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints + b, len).sum();
      });
      ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
        Eigen::Map<Eigen::Array<double, -1, 1>>(dx_ptr + b, len)
            += Eigen::Map<const Eigen::Array<double, -1, 1>>(result_adjoints + b, len)
               - sum_adj * Eigen::Map<const Eigen::Array<double, -1, 1>>(result_values + b, len).exp();
      });
    });
    return res;
  }
  if (::nico::auto_chunking::more_than_one_chunk() && x.size() > 0) {
    const Eigen::Index n = x.size();
    const double* x_ptr = x.val().data();
    using val_mat_t = plain_type_t<decltype(x.val())>;
    if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)))
    //// (the small route's buffer at 48, the rule's ceiling, under the engine's own guard; n <= 48 by the test above)
    if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
      std::array<double, 48> sm_buf;  //// (the var-matrix route's buffer)
      double max_val = x_ptr[0];
      for (Eigen::Index k = 1; k < n; k++) {
        if (x_ptr[k] > max_val) {
          max_val = x_ptr[k];
        }
      }
      double sum_exp = 0.0;
      for (Eigen::Index k = 0; k < n; k++) {
        const double e = std::exp(x_ptr[k] - max_val);
        sm_buf[static_cast<std::size_t>(k)] = e;
        sum_exp += e;
      }
      const double lse = max_val + std::log(sum_exp);
      const double inv_sum = 1.0 / sum_exp;
      arena_t<val_mat_t> res_val(x.rows(), x.cols());
      arena_t<val_mat_t> res_adj(x.rows(), x.cols());
      double* rv_out = res_val.data();
      double* ra_out = res_adj.data();
      for (Eigen::Index k = 0; k < n; k++) {
        sm_buf[static_cast<std::size_t>(k)] *= inv_sum;
        rv_out[k] = x_ptr[k] - lse;
        ra_out[k] = 0.0;
      }
      plain_type_t<T> res(res_val, res_adj);
      reverse_pass_callback([x, res, sm_buf, n]() mutable {
        const double* g_ptr = res.adj().data();
        double* dx_ptr = x.adj().data();
        double sum_adj = 0.0;
        for (Eigen::Index k = 0; k < n; k++) {
          sum_adj += g_ptr[k];
        }
        if (sum_adj == 0.0) {
          for (Eigen::Index k = 0; k < n; k++) {
            dx_ptr[k] += g_ptr[k];
          }
        } else {
          for (Eigen::Index k = 0; k < n; k++) {
            dx_ptr[k] += g_ptr[k] - sum_adj * sm_buf[static_cast<std::size_t>(k)];
          }
        }
      });
      return res;
    }
  }
#endif
  const auto& theta = (x.val().array() - x.val().maxCoeff()).eval();

  return make_callback_var(
      (theta.array() - log(theta.exp().sum())).matrix(),
      [x](const auto& res) mutable {
        x.adj().noalias()
            += res.adj() - (res.adj().sum() * res.val().array().exp()).matrix();
      });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_softmax>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_softmax, false>(
          [](const auto&... nico_a) { return log_softmax(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_softmax(nico_a...); }(x));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("log_softmax", ncf::elements_of_an_operand(x));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the log softmax of the specified `std::vector` or
 * `std::vector` of containers.
 *
 * @tparam T type of input
 * @param x input
 * @return softmax of the input
 * @throw std::domain_error if the input size is 0
 */
template <typename T, require_std_vector_st<is_var, T>* = nullptr>
inline auto log_softmax(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): the std::vector of results is made here, so its count is x.size(); each inner vector keeps its own
  ////  log_softmax with its own route and stop)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_softmax", static_cast<long>(x.size()));
#endif

  return apply_vector_unary<T>::apply(
      x, [](const auto& alpha) { return log_softmax(alpha); });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_softmax>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_softmax, false>(
          [](const auto&... nico_a) { return log_softmax(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_softmax(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, std::vector<stan::math::var>>::value) {
        if (x.size() > 0
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return stan::math::to_array_1d(stan::math::log_softmax(stan::math::to_vector(x)));
        }
      }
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
