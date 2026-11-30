#ifndef STAN_MATH_REV_FUN_LOG_SUM_EXP_HPP
#define STAN_MATH_REV_FUN_LOG_SUM_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/inv_logit.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/core/operator_subtraction.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <type_traits>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_4_of_autochunking_2.hpp>
#endif
#include <cmath>
#include <vector>

namespace stan {
namespace math {
namespace internal {

class log_sum_exp_vv_vari : public op_vv_vari {
 public:
  log_sum_exp_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(log_sum_exp(avi->val_, bvi->val_), avi, bvi) {}
  void chain() {
    avi_->adj_ += adj_ * inv_logit(avi_->val_ - bvi_->val_);
    bvi_->adj_ += adj_ * inv_logit(bvi_->val_ - avi_->val_);
  }
};
class log_sum_exp_vd_vari : public op_vd_vari {
 public:
  log_sum_exp_vd_vari(vari* avi, double b)
      : op_vd_vari(log_sum_exp(avi->val_, b), avi, b) {}
  void chain() {
    if (val_ == NEGATIVE_INFTY) {
      avi_->adj_ += adj_;
    } else {
      avi_->adj_ += adj_ * inv_logit(avi_->val_ - bd_);
    }
  }
};
}  // namespace internal

/**
 * Returns the log sum of exponentials.
 */
__attribute__((always_inline)) inline stan::math::var log_sum_exp(const stan::math::var& a, const stan::math::var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<stan::math::var, ::nico::chunked_var::call::of_log_sum_exp>(a, b);
  }
  auto* const avi = a.vi_.plain();
  auto* const bvi = b.vi_.plain();
  const double av = avi->val_;
  const double bv = bvi->val_;
  if (std::isfinite(av) && std::isfinite(bv)) {
    const double diff = av - bv;
    const double e = std::exp(-std::abs(diff));
    const double out_v = ((av > bv) ? av : bv) + std::log1p(e);
    const double inv_1pe = 1.0 / (1.0 + e);
    const double pa = (diff >= 0.0) ? inv_1pe : (e * inv_1pe);
    const double pb = (diff >= 0.0) ? (e * inv_1pe) : inv_1pe;
    return make_callback_var(out_v, [avi, bvi, pa, pb](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * pa;
      bvi->adj_ += vi.adj_ * pb;
    });
  }
#endif
  return var(new internal::log_sum_exp_vv_vari(a.vi_, b.vi_));
}
/**
 * Returns the log sum of exponentials.
 */
__attribute__((always_inline)) inline stan::math::var log_sum_exp(const stan::math::var& a, double b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<stan::math::var, ::nico::chunked_var::call::of_log_sum_exp>(a, b);
  }
  auto* const avi = a.vi_.plain();
  const double av = avi->val_;
  if (std::isfinite(av) && std::isfinite(b)) {
    const double diff = av - b;
    const double e = std::exp(-std::abs(diff));
    const double out_v = ((av > b) ? av : b) + std::log1p(e);
    const double pa = (diff >= 0.0) ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
    return make_callback_var(out_v, [avi, pa](auto& vi) noexcept {
      avi->adj_ += vi.adj_ * pa;
    });
  }
#endif
  return var(new internal::log_sum_exp_vd_vari(a.vi_, b));
}
/**
 * Returns the log sum of exponentials.
 */
__attribute__((always_inline)) inline stan::math::var log_sum_exp(double a, const stan::math::var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<stan::math::var, ::nico::chunked_var::call::of_log_sum_exp>(a, b);
  }
  auto* const bvi = b.vi_.plain();
  const double bv = bvi->val_;
  if (std::isfinite(a) && std::isfinite(bv)) {
    const double diff = bv - a;
    const double e = std::exp(-std::abs(diff));
    const double out_v = ((bv > a) ? bv : a) + std::log1p(e);
    const double pb = (diff >= 0.0) ? (1.0 / (1.0 + e)) : (e / (1.0 + e));
    return make_callback_var(out_v, [bvi, pb](auto& vi) noexcept {
      bvi->adj_ += vi.adj_ * pb;
    });
  }
#endif
  return var(new internal::log_sum_exp_vd_vari(b.vi_, a));
}

/**
 * Returns the log sum of exponentials of the input.
 *
 * @tparam T A type inheriting from EigenBase with scalar type var
 * @param v input
 */
template <typename T, require_eigen_st<is_var, T>* = nullptr,
          require_not_var_matrix_t<T>* = nullptr>
inline var log_sum_exp(const T& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/log_sum_exp.hpp: a column of vars of more than min(50, chunk_size) rows)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::log_sum_exp_by_chunks(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  //// (NicoStan: a column of vars bigger than min(50, chunk_size) runs chunk by chunk above, functions/log_sum_exp.hpp;
  ////  a row or a matrix held by the engine below, through the chunked functions; the old fixed 32-element block is gone
  ////  (25 Nov), copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov;
  ////  one bigger than min(50, chunk_size) which no route takes stops naming the call, never Stan's whole-size body
  ////  during sampling, rules B03 / G04)
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))) {
    throw std::domain_error(
        "auto-chunking: log_sum_exp of vars bigger than min(50, chunk_size) that no route takes cannot run by chunks "
        "yet");
  }
#endif
  arena_t<decltype(v)> arena_v = v;
  arena_t<decltype(v.val())> arena_v_val = arena_v.val();
  var res = log_sum_exp(arena_v_val);

  reverse_pass_callback([arena_v, arena_v_val, res]() mutable {
    arena_v.adj()
        += res.adj() * (arena_v_val.array().val() - res.val()).exp().matrix();
  });

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp, false>(
          [](const auto&... nico_a) { return log_sum_exp(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_sum_exp(nico_a...); }(v));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
        const auto& nico_st = reinterpret_cast<const col_st_t&>(v);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance() || nico_st.nico_waits();
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) || nico_held) && ::nico::auto_chunking::buffer_can_wait(v.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))) {
          const double m = stan::math::max(v).val();
          if (std::isfinite(m)) {
            const stan::math::var m_c(m);
            return m + stan::math::log(stan::math::sum(stan::math::exp(stan::math::subtract(v, m_c))));
          }
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
        const auto& nico_st = reinterpret_cast<const row_st_t&>(v);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance_row() || nico_st.nico_waits();
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) || nico_held) && ::nico::auto_chunking::buffer_can_wait(v.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))) {
          return stan::math::log_sum_exp(stan::math::to_vector(v));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        const Eigen::Index R = v.rows();
        const Eigen::Index C = v.cols();
        if (R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))
            && reinterpret_cast<const mat_st_t&>(v).nico_in_columns()) {
          stan::math::var acc = stan::math::log_sum_exp(stan::math::col(v, 1));
          for (Eigen::Index j = 1; j < C; j++) {
            acc = stan::math::log_sum_exp(acc, stan::math::log_sum_exp(stan::math::col(v, static_cast<int>(j + 1))));
          }
          return acc;
        } else if (R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && reinterpret_cast<const mat_st_t&>(v).nico_in_rows()) {
          stan::math::var acc = stan::math::log_sum_exp(stan::math::to_vector(stan::math::row(v, 1)));
          for (Eigen::Index i = 1; i < R; i++) {
            acc = stan::math::log_sum_exp(acc, stan::math::log_sum_exp(stan::math::to_vector(stan::math::row(v, static_cast<int>(i + 1)))));
          }
          return acc;
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(v)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_sum_exp", ::nico::chunked_functions::elements_of_an_operand(v));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the log sum of exponentials of the input.
 *
 * @tparam T A `var_value` with an input vector or matrix
 * @param x input
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline var log_sum_exp(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value bigger than min(50, chunk_size): Stan's own log_sum_exp (the max, then the sum of exp(x - max)), its
  ////  values read and its adjoints added chunk by chunk at the calculator's chunk size (for_each_chunk,
  ////  chunk_size_of), in place in the var_value's own values and adjoints, nothing made; the old fixed width of 32
  ////  elements is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size()))) {
    const long n = static_cast<long>(x.size());
    const double* xv = x.val().data();
    double max_val = -std::numeric_limits<double>::infinity();
    ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
      //// (cut LS1: a NaN, once seen, is kept, as stock's maxCoeff of the whole then "not finite: that is the value"
      ////  gives it; std::max(a, NaN) would give a and drop it)
      const double max_of_the_chunk = Eigen::Map<const Eigen::Array<double, -1, 1>>(xv + b, len).maxCoeff();
      if (!std::isnan(max_val) && !(max_of_the_chunk <= max_val)) max_val = max_of_the_chunk;
    });
    //// (Stan's own prim log_sum_exp: a max that is not finite is the value)
    double lse_val = max_val;
    if (std::isfinite(max_val)) {
      double sum_exp = 0.0;
      ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
        sum_exp += (Eigen::Map<const Eigen::Array<double, -1, 1>>(xv + b, len) - max_val).exp().sum();
      });
      lse_val = max_val + std::log(sum_exp);
    }
    {
      return make_callback_vari(lse_val, [x, n](const auto& res) mutable {
        const double g = res.adj();
        const double value = res.val();
        const double* xv_b = x.val().data();
        double* xa_b = x.adj().data();
        ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
          Eigen::Map<Eigen::Array<double, -1, 1>>(xa_b + b, len)
              += g * (Eigen::Map<const Eigen::Array<double, -1, 1>>(xv_b + b, len) - value).exp();
        });
      });
    }
  }
#endif
  return make_callback_vari(log_sum_exp(x.val()), [x](const auto& res) mutable {
    x.adj() += res.adj() * (x.val().array().val() - res.val()).exp().matrix();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp, false>(
          [](const auto&... nico_a) { return log_sum_exp(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_sum_exp(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, std::vector<stan::math::var_value<double>>>::value) {
        if (::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return log_sum_exp(stan::math::to_vector(x));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_sum_exp", ::nico::chunked_functions::elements_of_an_operand(x));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the log sum of exponentials.
 *
 * @tparam T Type of input vector or matrix.
 * @param x matrix
 */
template <typename T, require_std_vector_st<is_var, T>* = nullptr>
inline auto log_sum_exp(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/log_sum_exp.hpp: an array of vars of more than min(50, chunk_size) rows)
  if constexpr (std::is_same<std::decay_t<T>, std::vector<stan::math::var_value<double>>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::log_sum_exp_by_chunks(x);
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  return apply_vector_unary<T>::reduce(
      x, [](const auto& v) { return log_sum_exp(v); });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_sum_exp, false>(
          [](const auto&... nico_a) { return log_sum_exp(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_sum_exp(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, std::vector<stan::math::var_value<double>>>::value) {
        if (::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return log_sum_exp(stan::math::to_vector(x));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_sum_exp", ::nico::chunked_functions::elements_of_an_operand(x));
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
