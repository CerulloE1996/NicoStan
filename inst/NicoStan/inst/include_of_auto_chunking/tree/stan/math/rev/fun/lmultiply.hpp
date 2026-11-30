#ifndef STAN_MATH_REV_FUN_LMULTPLY_HPP
#define STAN_MATH_REV_FUN_LMULTPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct lmultiply_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <stan/math/rev/fun/multiply_log.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/lmultiply.hpp>
#include <cmath>

namespace stan {
namespace math {

namespace internal {
class lmultiply_vv_vari : public op_vv_vari {
 public:
  lmultiply_vv_vari(vari* avi, vari* bvi)
      : op_vv_vari(lmultiply(avi->val_, bvi->val_), avi, bvi) {}
  void chain() {
    using std::log;
    avi_->adj_ += adj_ * log(bvi_->val_);
    bvi_->adj_ += adj_ * avi_->val_ / bvi_->val_;
  }
};
class lmultiply_vd_vari : public op_vd_vari {
 public:
  lmultiply_vd_vari(vari* avi, double b)
      : op_vd_vari(lmultiply(avi->val_, b), avi, b) {}
  void chain() {
    using std::log;
    avi_->adj_ += adj_ * log(bd_);
  }
};
class lmultiply_dv_vari : public op_dv_vari {
 public:
  lmultiply_dv_vari(double a, vari* bvi)
      : op_dv_vari(lmultiply(a, bvi->val_), a, bvi) {}
#ifdef NICOSTAN_AUTO_CHUNKING
  void chain() {
    if (adj_ == 0.0) {
      return;
    }
    bvi_->adj_ += adj_ * ad_ / bvi_->val_;
  }
#else
  void chain() { bvi_->adj_ += adj_ * ad_ / bvi_->val_; }
#endif
};
}  // namespace internal

/**
 * Return the value of a*log(b).
 *
 * When both a and b are 0, the value returned is 0.
 * The partial derivative with respect to a is log(b).
 * The partial derivative with respect to b is a/b.
 *
 * @param a First variable.
 * @param b Second variable.
 * @return Value of a*log(b)
 */
inline var lmultiply(const var& a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_lmultiply>(a, b);
  }
  return stan::math::var(new internal::lmultiply_vv_vari(a.vi_.plain(), b.vi_.plain()));
#else
  return var(new internal::lmultiply_vv_vari(a.vi_, b.vi_));
#endif
}
/**
 * Return the value of a*log(b).
 *
 * When both a and b are 0, the value returned is 0.
 * The partial derivative with respect to a is log(b).
 *
 * @param a First variable.
 * @param b Second scalar.
 * @return Value of a*log(b)
 */
inline var lmultiply(const var& a, double b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_lmultiply>(a, b);
  }
  return stan::math::var(new internal::lmultiply_vd_vari(a.vi_.plain(), b));
#else
  return var(new internal::lmultiply_vd_vari(a.vi_, b));
#endif
}
/**
 * Return the value of a*log(b).
 *
 * When both a and b are 0, the value returned is 0.
 * The partial derivative with respect to b is a/b.
 *
 * @param a First scalar.
 * @param b Second variable.
 * @return Value of a*log(b)
 */
inline var lmultiply(double a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<
        stan::math::var, ::nico::chunked_var::call::of_lmultiply>(a, b);
  }
  if (a == 1.0) {
    return log(b);
  }
  return stan::math::var(new internal::lmultiply_dv_vari(a, b.vi_.plain()));
#else
  if (a == 1.0) {
    return log(b);
  }
  return var(new internal::lmultiply_dv_vari(a, b.vi_));
#endif
}

/**
 * Return the elementwise product `a * log(b)`.
 *
 * Both `T1` and `T2` are matrices, and one of `T1` or `T2` must be a
 * `var_value`
 *
 * @tparam T1 Type of first argument
 * @tparam T2 Type of second argument
 * @param a First argument
 * @param b Second argument
 * @return elementwise product of `a` and `log(b)`
 */
template <typename T1, typename T2, require_all_matrix_t<T1, T2>* = nullptr,
          require_any_var_matrix_t<T1, T2>* = nullptr>
inline auto lmultiply(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lmultiply",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                           ::nico::chunked_functions::elements_of_an_operand(b)));
#endif

  check_matching_dims("lmultiply", "a", a, "b", b);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size), with a var_value matrix, a matrix of numbers or a column of
  ////  vars: Stan's own lmultiply, functions/lmultiply.hpp, chunk by chunk at the calculator's chunk size through the
  ////  elementwise route of a pair (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints
  ////  in the store of the evaluation; the old three fixed 32-element blocks with their whole arena results are gone
  ////  (25 Nov), copy in /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
        ::nico::chunked_functions::lmultiply_run_by_chunks>(a, b);
  }
#endif
  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_a = a;
    arena_t<promote_scalar_t<var, T2>> arena_b = b;

    return make_callback_var(
        lmultiply(arena_a.val(), arena_b.val()),
        [arena_a, arena_b](const auto& res) mutable {
          arena_a.adj().array()
              += res.adj().array() * arena_b.val().array().log();
          arena_b.adj().array() += res.adj().array() * arena_a.val().array()
                                   / arena_b.val().array();
        });
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_a = a;
    arena_t<promote_scalar_t<double, T2>> arena_b = value_of(b);

    return make_callback_var(lmultiply(arena_a.val(), arena_b),
                             [arena_a, arena_b](const auto& res) mutable {
                               arena_a.adj().array()
                                   += res.adj().array()
                                      * arena_b.val().array().log();
                             });
  } else {
    arena_t<promote_scalar_t<double, T1>> arena_a = value_of(a);
    arena_t<promote_scalar_t<var, T2>> arena_b = b;

    return make_callback_var(lmultiply(arena_a, arena_b.val()),
                             [arena_a, arena_b](const auto& res) mutable {
                               arena_b.adj().array() += res.adj().array()
                                                        * arena_a.val().array()
                                                        / arena_b.val().array();
                             });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply, false>(
          [](const auto&... nico_a) { return lmultiply(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmultiply(nico_a...); }(a, b));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("lmultiply", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product `a * log(b)`.
 *
 * @tparam T1 Type of matrix argument
 * @tparam T2 Type of scalar argument
 * @param a Matrix argument
 * @param b Scalar argument
 * @return Product of `a` and `log(b)`
 */
template <typename T1, typename T2, require_var_matrix_t<T1>* = nullptr,
          require_stan_scalar_t<T2>* = nullptr>
inline auto lmultiply(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, a's elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lmultiply",
                                                                  ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  using std::log;

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix bigger than min(50, chunk_size) and a var or a number: Stan's own lmultiply,
  ////  functions/lmultiply.hpp, chunk by chunk at the calculator's chunk size through the elementwise route of a pair
  ////  (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store of the
  ////  evaluation, the var's partial summed over the elements; the old three fixed 32-element blocks with their whole
  ////  arena results are gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
        ::nico::chunked_functions::lmultiply_run_by_chunks>(a, b);
  }
#endif
  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_a = a;
    var arena_b = b;

    return make_callback_var(
        lmultiply(arena_a.val(), arena_b.val()),
        [arena_a, arena_b](const auto& res) mutable {
          arena_a.adj().array() += res.adj().array() * log(arena_b.val());
          arena_b.adj() += (res.adj().array() * arena_a.val().array()).sum()
                           / arena_b.val();
        });
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_a = a;

    return make_callback_var(lmultiply(arena_a.val(), value_of(b)),
                             [arena_a, b](const auto& res) mutable {
                               arena_a.adj().array()
                                   += res.adj().array() * log(value_of(b));
                             });
  } else {
    arena_t<promote_scalar_t<double, T1>> arena_a = value_of(a);
    var arena_b = b;

    return make_callback_var(
        lmultiply(arena_a, arena_b.val()),
        [arena_a, arena_b](const auto& res) mutable {
          arena_b.adj()
              += (res.adj().array() * arena_a.array()).sum() / arena_b.val();
        });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply, false>(
          [](const auto&... nico_a) { return lmultiply(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmultiply(nico_a...); }(a, b));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("lmultiply", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product `a * log(b)`.
 *
 * @tparam T1 Type of scalar argument
 * @tparam T2 Type of matrix argument
 * @param a Scalar argument
 * @param b Matrix argument
 * @return Product of `a` and `log(b)`
 */
template <typename T1, typename T2, require_stan_scalar_t<T1>* = nullptr,
          require_var_matrix_t<T2>* = nullptr>
inline auto lmultiply(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), the named stop as the lambda's first statement, b's elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("lmultiply",
                                                                  ::nico::chunked_functions::elements_of_an_operand(b));
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var or a number and a var_value matrix bigger than min(50, chunk_size): Stan's own lmultiply,
  ////  functions/lmultiply.hpp, chunk by chunk at the calculator's chunk size through the elementwise route of a pair
  ////  (functions/elementwise_function_run_by_chunks.hpp), the result's values and adjoints in the store of the
  ////  evaluation, the var's partial summed over the elements; the old three fixed 32-element blocks with their whole
  ////  arena results are gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(a, b)) {
    return ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
        ::nico::chunked_functions::lmultiply_run_by_chunks>(a, b);
  }
#endif
  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    var arena_a = a;
    arena_t<promote_scalar_t<var, T2>> arena_b = b;

    return make_callback_var(
        lmultiply(arena_a.val(), arena_b.val()),
        [arena_a, arena_b](const auto& res) mutable {
          arena_a.adj()
              += (res.adj().array() * arena_b.val().array().log()).sum();
          arena_b.adj().array()
              += arena_a.val() * res.adj().array() / arena_b.val().array();
        });
  } else if (!is_constant<T1>::value) {
    var arena_a = a;
    arena_t<promote_scalar_t<double, T2>> arena_b = value_of(b);

    return make_callback_var(
        lmultiply(arena_a.val(), arena_b),
        [arena_a, arena_b](const auto& res) mutable {
          arena_a.adj()
              += (res.adj().array() * arena_b.val().array().log()).sum();
        });
  } else {
    arena_t<promote_scalar_t<var, T2>> arena_b = b;

    return make_callback_var(lmultiply(value_of(a), arena_b.val()),
                             [a, arena_b](const auto& res) mutable {
                               arena_b.adj().array() += value_of(a)
                                                        * res.adj().array()
                                                        / arena_b.val().array();
                             });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_lmultiply, false>(
          [](const auto&... nico_a) { return lmultiply(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return lmultiply(nico_a...); }(a, b));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(a)>, std::decay_t<decltype(b)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("lmultiply", std::max(ncf::elements_of_an_operand(a), ncf::elements_of_an_operand(b)));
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
