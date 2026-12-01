#ifndef STAN_MATH_REV_CORE_OPERATOR_ADDITION_HPP
#define STAN_MATH_REV_CORE_OPERATOR_ADDITION_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/operator_addition_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#endif
#include <stan/math/rev/core/var.hpp>
#include <stan/math/prim/err/check_matching_dims.hpp>
#include <stan/math/rev/core/callback_vari.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace stan {
namespace math {

/**
 * Addition operator for variables (C++).
 *
 * The partial derivatives are defined by
 *
 * \f$\frac{\partial}{\partial x} (x+y) = 1\f$, and
 *
 * \f$\frac{\partial}{\partial y} (x+y) = 1\f$.
 *
 *
   \f[
   \mbox{operator+}(x, y) =
   \begin{cases}
     x+y & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{operator+}(x, y)}{\partial x} =
   \begin{cases}
     1 & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{operator+}(x, y)}{\partial y} =
   \begin{cases}
     1 & \mbox{if } -\infty\leq x, y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN or } y = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
__attribute__((always_inline)) inline var operator+(const var& a, const var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_add>(a, b);
  }
  auto* const avi = a.vi_.plain();
  auto* const bvi = b.vi_.plain();
  return make_callback_vari(avi->val_ + bvi->val_,
                            [avi, bvi](const auto& vi) noexcept {
                              avi->adj_ += vi.adj_;
                              bvi->adj_ += vi.adj_;
                            });
#else
  return make_callback_vari(a.vi_->val_ + b.vi_->val_,
                            [avi = a.vi_, bvi = b.vi_](const auto& vi) mutable {
                              avi->adj_ += vi.adj_;
                              bvi->adj_ += vi.adj_;
                            });
#endif
}

/**
 * Addition operator for variable and scalar (C++).
 *
 * The derivative with respect to the variable is
 *
 * \f$\frac{d}{dx} (x + c) = 1\f$.
 *
 * @tparam Arith An arithmetic type
 * @param a First variable operand.
 * @param b Second scalar operand.
 * @return Result of adding variable and scalar.
 */
template <typename Arith, require_arithmetic_t<Arith>* = nullptr>
__attribute__((always_inline)) inline var operator+(const var& a, Arith b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::chunked_var::scalar_call_reads_a_handle(a, b)) {
    return ::nico::chunked_var::scalar_call_recorded<var, ::nico::chunked_var::call::of_add>(a, b);
  }
  if (unlikely(b == 0.0)) {
    return a;
  }
  auto* const avi = a.vi_.plain();
  return make_callback_vari(
      avi->val_ + b,
      [avi](const auto& vi) noexcept { avi->adj_ += vi.adj_; });
#else
  if (unlikely(b == 0.0)) {
    return a;
  }
  return make_callback_vari(
      a.vi_->val_ + b,
      [avi = a.vi_](const auto& vi) mutable { avi->adj_ += vi.adj_; });
#endif
}

/**
 * Addition operator for scalar and variable (C++).
 *
 * The derivative with respect to the variable is
 *
 * \f$\frac{d}{dy} (c + y) = 1\f$.
 *
 * @tparam Arith An arithmetic type
 * @param a First scalar operand.
 * @param b Second variable operand.
 * @return Result of adding variable and scalar.
 */
template <typename Arith, require_arithmetic_t<Arith>* = nullptr>
__attribute__((always_inline)) inline var operator+(Arith a, const var& b) {
  return b + a;  // by symmetry
}

/**
 * Addition operator for matrix variables (C++).
 *
 * @tparam VarMat1 A matrix of vars or a var with an underlying matrix type.
 * @tparam VarMat2 A matrix of vars or a var with an underlying matrix type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename VarMat1, typename VarMat2,
          require_all_rev_matrix_t<VarMat1, VarMat2>* = nullptr>
inline auto add(VarMat1&& a, VarMat2&& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 056 of the one worker, 25 Nov 2026: two columns, at least one of vars, run chunk by chunk through
  ////  functions/operator_addition_declared.hpp; no chunked route took the call: Stan's own whole body never runs above
  ////  min(50, chunk_size) elements)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<VarMat1>, std::decay_t<VarMat2>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  //// (two matrices of vars the engine holds in columns or rows: Stan's own add chunk by chunk through the held reader
  ////  and the var_value pair route, functions/elementwise_function_run_by_chunks.hpp; the result held over two stores,
  ////  the plain matrix of vars this call's every_call branch returns)
  if constexpr (std::is_same<std::decay_t<VarMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<VarMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<::nico::chunked_var::plain_result_of_every_call_t<
                                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>,
                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>, decltype(a), decltype(b)>::value) {
    if (::nico::chunked_functions::held_matrix_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::held_matrix_elementwise_of_a_pair_by_chunks<
          Eigen::Matrix<stan::math::var_value<double>, -1, -1>,
          ::nico::chunked_functions::operator_addition_run_by_chunks>("add", a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (the stop outside the pair-only test, FIX B: a var_value matrix reaches Stan's own body too)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add",
                                                                ::nico::chunked_functions::elements_of_an_operand(a)
                                                                        > ::nico::chunked_functions::elements_of_an_operand(b)
                                                                    ? ::nico::chunked_functions::elements_of_an_operand(a)
                                                                    : ::nico::chunked_functions::elements_of_an_operand(b));
#endif

  check_matching_dims("add", "a", a, "b", b);
  using op_ret_type = decltype(a.val() + b.val());
  using ret_type = return_var_matrix_t<op_ret_type, VarMat1, VarMat2>;
  arena_t<VarMat1> arena_a(std::forward<VarMat1>(a));
  arena_t<VarMat2> arena_b(std::forward<VarMat2>(b));
  arena_t<ret_type> ret(arena_a.val() + arena_b.val());
  reverse_pass_callback([ret, arena_a, arena_b]() mutable {
    for (Eigen::Index j = 0; j < ret.cols(); ++j) {
      for (Eigen::Index i = 0; i < ret.rows(); ++i) {
        const auto ref_adj = ret.adj().coeffRef(i, j);
        arena_a.adj().coeffRef(i, j) += ref_adj;
        arena_b.adj().coeffRef(i, j) += ref_adj;
      }
    }
  });
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for a matrix variable and arithmetic (C++).
 *
 * @tparam VarMat A matrix of vars or a var with an underlying matrix type.
 * @tparam Arith A type with an arithmetic Scalar type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename Arith, typename VarMat,
          require_st_arithmetic<Arith>* = nullptr,
          require_rev_matrix_t<VarMat>* = nullptr>
inline auto add(VarMat&& a, const Arith& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column and numbers, run chunk by chunk through the pair route of the two-column overload above,
  ////  functions/operator_addition_declared.hpp; else the stop in front of Stan's own whole body)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<VarMat>, std::decay_t<Arith>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  //// (a matrix of vars the engine holds in columns or rows and numbers (a plain or Map matrix, or a number): Stan's own
  ////  add chunk by chunk through the held reader and the var_value pair route,
  ////  functions/elementwise_function_run_by_chunks.hpp; the result held over two stores, the plain matrix of vars this
  ////  call's every_call branch returns)
  if constexpr (std::is_same<std::decay_t<VarMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<::nico::chunked_var::plain_result_of_every_call_t<
                                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>,
                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>, decltype(a), decltype(b)>::value) {
    if (::nico::chunked_functions::held_matrix_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::held_matrix_elementwise_of_a_pair_by_chunks<
          Eigen::Matrix<stan::math::var_value<double>, -1, -1>,
          ::nico::chunked_functions::operator_addition_run_by_chunks>("add", a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add",
                                                                ::nico::chunked_functions::elements_of_an_operand(a)
                                                                        > ::nico::chunked_functions::elements_of_an_operand(b)
                                                                    ? ::nico::chunked_functions::elements_of_an_operand(a)
                                                                    : ::nico::chunked_functions::elements_of_an_operand(b));
#endif

  if (is_eigen<Arith>::value) {
    check_matching_dims("add", "a", a, "b", b);
  }
  using op_ret_type
      = decltype((a.val().array() + as_array_or_scalar(b)).matrix());
  using ret_type = return_var_matrix_t<op_ret_type, VarMat>;
  arena_t<VarMat> arena_a(std::forward<VarMat>(a));
  arena_t<ret_type> ret(arena_a.val().array() + as_array_or_scalar(b));
  reverse_pass_callback(
      [ret, arena_a]() mutable { arena_a.adj() += ret.adj_op(); });
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for an arithmetic type and matrix variable (C++).
 *
 * @tparam VarMat A matrix of vars or a var with an underlying matrix type.
 * @tparam Arith A type with an arithmetic Scalar type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename Arith, typename VarMat,
          require_st_arithmetic<Arith>* = nullptr,
          require_rev_matrix_t<VarMat>* = nullptr>
inline auto add(const Arith& a, VarMat&& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as add(VarMat, Arith) above: the pair route, else the stop in front of Stan's own whole body)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<Arith>, std::decay_t<VarMat>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  //// (numbers and a matrix of vars the engine holds in columns or rows, as add(VarMat, Arith) above)
  if constexpr (std::is_same<std::decay_t<VarMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<::nico::chunked_var::plain_result_of_every_call_t<
                                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>>,
                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    arena_t<Eigen::Matrix<stan::math::var_value<double>, -1, -1>>, decltype(a), decltype(b)>::value) {
    if (::nico::chunked_functions::held_matrix_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::held_matrix_elementwise_of_a_pair_by_chunks<
          Eigen::Matrix<stan::math::var_value<double>, -1, -1>,
          ::nico::chunked_functions::operator_addition_run_by_chunks>("add", a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add",
                                                                ::nico::chunked_functions::elements_of_an_operand(a)
                                                                        > ::nico::chunked_functions::elements_of_an_operand(b)
                                                                    ? ::nico::chunked_functions::elements_of_an_operand(a)
                                                                    : ::nico::chunked_functions::elements_of_an_operand(b));
#endif

  return add(std::forward<VarMat>(b), a);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for an arithmetic matrix and variable (C++).
 *
 * @tparam Var A `var_value` with an underlying arithmetic type.
 * @tparam EigMat An Eigen Matrix type with an arithmetic Scalar type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename Var, typename EigMat,
          require_var_vt<std::is_arithmetic, Var>* = nullptr,
          require_eigen_vt<std::is_arithmetic, EigMat>* = nullptr>
inline auto add(const Var& a, const EigMat& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as add(VarMat, Arith) above: the pair route, else the stop in front of Stan's own whole body)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<Var>, std::decay_t<EigMat>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add", ::nico::chunked_functions::elements_of_an_operand(b));
#endif

  using ret_type = return_var_matrix_t<EigMat>;
  arena_t<ret_type> ret(a.val() + b.array());
  reverse_pass_callback([ret, a]() mutable { a.adj() += ret.adj().sum(); });
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for a variable and arithmetic matrix (C++).
 *
 * @tparam EigMat An Eigen Matrix type with an arithmetic Scalar type.
 * @tparam Var A `var_value` with an underlying arithmetic type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename EigMat, typename Var,
          require_eigen_vt<std::is_arithmetic, EigMat>* = nullptr,
          require_var_vt<std::is_arithmetic, Var>* = nullptr>
inline auto add(const EigMat& a, const Var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as add(VarMat, Arith) above: the pair route, else the stop in front of Stan's own whole body)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<EigMat>, std::decay_t<Var>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  return add(b, a);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for a variable and variable matrix (C++).
 *
 * @tparam Var A `var_value` with an underlying arithmetic type.
 * @tparam VarMat An Eigen Matrix type with a variable Scalar type or a
 * `var_value` with an underlying matrix type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename Var, typename VarMat,
          require_var_vt<std::is_arithmetic, Var>* = nullptr,
          require_rev_matrix_t<VarMat>* = nullptr>
inline auto add(const Var& a, VarMat&& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as add(VarMat, Arith) above: the pair route, else the stop in front of Stan's own whole body)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<Var>, std::decay_t<VarMat>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add", ::nico::chunked_functions::elements_of_an_operand(b));
#endif

  using ret_type = return_var_matrix_t<VarMat>;
  arena_t<VarMat> arena_b(std::forward<VarMat>(b));
  arena_t<ret_type> ret(a.val() + arena_b.val().array());
  reverse_pass_callback([ret, a, arena_b]() mutable {
    for (Eigen::Index j = 0; j < ret.cols(); ++j) {
      for (Eigen::Index i = 0; i < ret.rows(); ++i) {
        const auto ret_adj = ret.adj().coeffRef(i, j);
        a.adj() += ret_adj;
        arena_b.adj().coeffRef(i, j) += ret_adj;
      }
    }
  });
  return ret;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for a variable matrix and variable (C++).
 *
 * @tparam VarMat An Eigen Matrix type with a variable Scalar type or a
 * `var_value` with an underlying matrix type.
 * @tparam Var A `var_value` with an underlying arithmetic type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename Var, typename VarMat,
          require_var_vt<std::is_arithmetic, Var>* = nullptr,
          require_rev_matrix_t<VarMat>* = nullptr>
inline auto add(VarMat&& a, const Var& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as add(VarMat, Arith) above: the pair route, else the stop in front of Stan's own whole body)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<std::decay_t<VarMat>, std::decay_t<Var>>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::operator_addition_by_chunks(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add", ::nico::chunked_functions::elements_of_an_operand(a));
#endif

  return add(b, std::forward<VarMat>(a));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T1, typename T2,
          require_any_var_vt<std::is_arithmetic, T1, T2>* = nullptr,
          require_any_arithmetic_t<T1, T2>* = nullptr>
inline auto add(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return a + b;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T1, typename T2,
          require_all_var_vt<std::is_arithmetic, T1, T2>* = nullptr>
inline auto add(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return a + b;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add, false>(
          [](const auto&... nico_a) { return add(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Addition operator for matrix variables.
 *
 * @tparam VarMat1 A matrix of vars or a var with an underlying matrix type.
 * @tparam VarMat2 A matrix of vars or a var with an underlying matrix type.
 * @param a First variable operand.
 * @param b Second variable operand.
 * @return Variable result of adding two variables.
 */
template <typename VarMat1, typename VarMat2,
          require_any_var_matrix_t<VarMat1, VarMat2>* = nullptr>
inline auto operator+(VarMat1&& a, VarMat2&& b) {
  return add(std::forward<VarMat1>(a), std::forward<VarMat2>(b));
}

}  // namespace math
}  // namespace stan
#endif
