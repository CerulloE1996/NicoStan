#ifndef STAN_MATH_REV_FUN_FMA_HPP
#define STAN_MATH_REV_FUN_FMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#include <algorithm>
#include <cmath>
#include <type_traits>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/fma.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#endif

namespace stan {
namespace math {

/**
 * The fused multiply-add function for three variables (C99).
 * This function returns the product of the first two arguments
 * plus the third argument.
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial x} (x * y) + z = y\f$, and
 *
 * \f$\frac{\partial}{\partial y} (x * y) + z = x\f$, and
 *
 * \f$\frac{\partial}{\partial z} (x * y) + z = 1\f$.
 *
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
inline var fma(const var& x, const var& y, const var& z) {
  return make_callback_var(fma(x.val(), y.val(), z.val()), [x, y, z](auto& vi) {
    x.adj() += vi.adj() * y.val();
    y.adj() += vi.adj() * x.val();
    z.adj() += vi.adj();
  });
}

/**
 * The fused multiply-add function for two variables and a value
 * (C99).  This function returns the product of the first two
 * arguments plus the third argument.
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial x} (x * y) + z = y\f$, and
 *
 * \f$\frac{\partial}{\partial y} (x * y) + z = x\f$.
 *
 * @tparam Tc type of the summand
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename Tc, require_arithmetic_t<Tc>* = nullptr>
inline var fma(const var& x, const var& y, Tc&& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return make_callback_var(fma(x.val(), y.val(), z), [x, y](auto& vi) {
    x.adj() += vi.adj() * y.val();
    y.adj() += vi.adj() * x.val();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The fused multiply-add function for a variable, value, and
 * variable (C99).  This function returns the product of the first
 * two arguments plus the third argument.
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial x} (x * y) + z = y\f$, and
 *
 * \f$\frac{\partial}{\partial z} (x * y) + z = 1\f$.
 *
 * @tparam Ta type of the first multiplicand
 * @tparam Tb type of the second multiplicand
 * @tparam Tc type of the summand
 *
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename Tb, require_arithmetic_t<Tb>* = nullptr>
inline var fma(const var& x, Tb&& y, const var& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return make_callback_var(fma(x.val(), y, z.val()), [x, y, z](auto& vi) {
    x.adj() += vi.adj() * y;
    z.adj() += vi.adj();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The fused multiply-add function for a variable and two values
 * (C99).  This function returns the product of the first two
 * arguments plus the third argument.
 *
 * The double-based version
 * <code>::%fma(double, double, double)</code> is defined in
 * <code>&lt;cmath&gt;</code>.
 *
 * The derivative is
 *
 * \f$\frac{d}{d x} (x * y) + z = y\f$.
 *
 * @tparam Tb type of the second multiplicand
 * @tparam Tc type of the summand
 *
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename Tb, typename Tc, require_all_arithmetic_t<Tb, Tc>* = nullptr>
inline var fma(const var& x, Tb&& y, Tc&& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return make_callback_var(fma(x.val(), y, z),
                           [x, y](auto& vi) { x.adj() += vi.adj() * y; });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The fused multiply-add function for a value, variable, and
 * value (C99).  This function returns the product of the first
 * two arguments plus the third argument.
 *
 * The derivative is
 *
 * \f$\frac{d}{d y} (x * y) + z = x\f$, and
 *
 * @tparam Ta type of the first multiplicand
 * @tparam Tc type of the summand
 *
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename Ta, typename Tc, require_all_arithmetic_t<Ta, Tc>* = nullptr>
inline var fma(Ta&& x, const var& y, Tc&& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return make_callback_var(fma(x, y.val(), z),
                           [x, y](auto& vi) { y.adj() += vi.adj() * x; });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The fused multiply-add function for two values and a variable,
 * and value (C99).  This function returns the product of the
 * first two arguments plus the third argument.
 *
 * The derivative is
 *
 * \f$\frac{\partial}{\partial z} (x * y) + z = 1\f$.
 *
 * @tparam Ta type of the first multiplicand
 * @tparam Tb type of the second multiplicand
 *
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename Ta, typename Tb, require_all_arithmetic_t<Ta, Tb>* = nullptr>
inline var fma(Ta&& x, Tb&& y, const var& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return make_callback_var(fma(x, y, z.val()),
                           [z](auto& vi) { z.adj() += vi.adj(); });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The fused multiply-add function for a value and two variables
 * (C99).  This function returns the product of the first two
 * arguments plus the third argument.
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial y} (x * y) + z = x\f$, and
 *
 * \f$\frac{\partial}{\partial z} (x * y) + z = 1\f$.
 *
 * @tparam Ta type of the first multiplicand
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename Ta, require_arithmetic_t<Ta>* = nullptr>
inline var fma(Ta&& x, const var& y, const var& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  return make_callback_var(fma(x, y.val(), z.val()), [x, y, z](auto& vi) {
    y.adj() += vi.adj() * x;
    z.adj() += vi.adj();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

namespace internal {
/**
 * Overload for matrix, matrix, matrix
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_all_matrix_t<T1, T2, T3>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<plain_type_t<promote_scalar_t<var, T1>>>;
    using T2_var = arena_t<plain_type_t<promote_scalar_t<var, T2>>>;
    using T3_var = arena_t<plain_type_t<promote_scalar_t<var, T3>>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj().array()
          += ret.adj().array() * value_of(arena_y).array();
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj().array()
          += ret.adj().array() * value_of(arena_x).array();
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj().array() += ret.adj().array();
    }
  };
}

/**
 * Overload for scalar, matrix, matrix
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_all_matrix_t<T2, T3>* = nullptr,
          require_stan_scalar_t<T1>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<promote_scalar_t<var, T1>>;
    using T2_var = arena_t<promote_scalar_t<var, T2>>;
    using T3_var = arena_t<promote_scalar_t<var, T3>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj()
          += (ret.adj().array() * value_of(arena_y).array()).sum();
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj().array()
          += ret.adj().array() * value_of(arena_x);
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj().array() += ret.adj().array();
    }
  };
}

/**
 * Overload for matrix, scalar, matrix
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_all_matrix_t<T1, T3>* = nullptr,
          require_stan_scalar_t<T2>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<promote_scalar_t<var, T1>>;
    using T2_var = arena_t<promote_scalar_t<var, T2>>;
    using T3_var = arena_t<promote_scalar_t<var, T3>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj().array()
          += ret.adj().array() * value_of(arena_y);
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj()
          += (ret.adj().array() * value_of(arena_x).array()).sum();
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj().array() += ret.adj().array();
    }
  };
}

/**
 * Overload for scalar, scalar, matrix
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_matrix_t<T3>* = nullptr,
          require_all_stan_scalar_t<T1, T2>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<promote_scalar_t<var, T1>>;
    using T2_var = arena_t<promote_scalar_t<var, T2>>;
    using T3_var = arena_t<promote_scalar_t<var, T3>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj()
          += (ret.adj().array() * value_of(arena_y)).sum();
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj()
          += (ret.adj().array() * value_of(arena_x)).sum();
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj().array() += ret.adj().array();
    }
  };
}

/**
 * Overload for matrix, matrix, scalar
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_all_matrix_t<T1, T2>* = nullptr,
          require_stan_scalar_t<T3>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<promote_scalar_t<var, T1>>;
    using T2_var = arena_t<promote_scalar_t<var, T2>>;
    using T3_var = arena_t<promote_scalar_t<var, T3>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj().array()
          += ret.adj().array() * value_of(arena_y).array();
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj().array()
          += ret.adj().array() * value_of(arena_x).array();
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj() += ret.adj().sum();
    }
  };
}

/**
 * Overload for scalar, matrix, scalar
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_matrix_t<T2>* = nullptr,
          require_all_stan_scalar_t<T1, T3>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<promote_scalar_t<var, T1>>;
    using T2_var = arena_t<promote_scalar_t<var, T2>>;
    using T3_var = arena_t<promote_scalar_t<var, T3>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj()
          += (ret.adj().array() * value_of(arena_y).array()).sum();
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj().array()
          += ret.adj().array() * value_of(arena_x);
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj() += ret.adj().sum();
    }
  };
}

/**
 * Overload for matrix, scalar, scalar
 */
template <typename T1, typename T2, typename T3, typename T4,
          require_matrix_t<T1>* = nullptr,
          require_all_stan_scalar_t<T2, T3>* = nullptr>
inline auto fma_reverse_pass(T1& arena_x, T2& arena_y, T3& arena_z, T4& ret) {
  return [arena_x, arena_y, arena_z, ret]() mutable {
    using T1_var = arena_t<promote_scalar_t<var, T1>>;
    using T2_var = arena_t<promote_scalar_t<var, T2>>;
    using T3_var = arena_t<promote_scalar_t<var, T3>>;
    if (!is_constant<T1>::value) {
      forward_as<T1_var>(arena_x).adj().array()
          += ret.adj().array() * value_of(arena_y);
    }
    if (!is_constant<T2>::value) {
      forward_as<T2_var>(arena_y).adj()
          += (ret.adj().array() * value_of(arena_x).array()).sum();
    }
    if (!is_constant<T3>::value) {
      forward_as<T3_var>(arena_z).adj() += ret.adj().sum();
    }
  };
}

}  // namespace internal

/**
 * The fused multiply-add function for three variables (C99).
 * This function returns the product of the first two arguments
 * plus the third argument.
 *
 * The partial derivatives are
 *
 * \f$\frac{\partial}{\partial x} (x * y) + z = y\f$, and
 *
 * \f$\frac{\partial}{\partial y} (x * y) + z = x\f$, and
 *
 * \f$\frac{\partial}{\partial z} (x * y) + z = 1\f$.
 *
 * @param x First multiplicand.
 * @param y Second multiplicand.
 * @param z Summand.
 * @return Product of the multiplicands plus the summand, ($a * $b) + $c.
 */
template <typename T1, typename T2, typename T3,
          require_any_matrix_t<T1, T2, T3>* = nullptr,
          require_var_t<return_type_t<T1, T2, T3>>* = nullptr>
inline auto fma(const T1& x, const T2& y, const T3& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (var_value matrices: chunk by chunk in its own file, functions/fma.hpp, before any arena copy of an operand;
  ////  Stan's own checks of the dimensions first; the route gives Stan's own result type, a var_value of the plain
  ////  value type)
  if constexpr (::nico::chunked_functions::elementwise_of_var_values_takes<T1, T2, T3>::value) {
    if (::nico::chunked_functions::runs_by_chunks(
            std::max(::nico::chunked_functions::elements_of_an_operand(x),
                     std::max(::nico::chunked_functions::elements_of_an_operand(y),
                              ::nico::chunked_functions::elements_of_an_operand(z))))) {
      if (is_matrix<T1>::value && is_matrix<T2>::value) {
        check_matching_dims("fma", "x", x, "y", y);
      }
      if (is_matrix<T1>::value && is_matrix<T3>::value) {
        check_matching_dims("fma", "x", x, "z", z);
      }
      if (is_matrix<T2>::value && is_matrix<T3>::value) {
        check_matching_dims("fma", "y", y, "z", z);
      }
      return ::nico::chunked_functions::fma_of_var_values<
          plain_type_t<decltype(fma(value_of(x), value_of(y), value_of(z)))>>(x, y, z);
    }
  }
#endif

  arena_t<T1> arena_x = x;
  arena_t<T2> arena_y = y;
  arena_t<T3> arena_z = z;
  if (is_matrix<T1>::value && is_matrix<T2>::value) {
    check_matching_dims("fma", "x", arena_x, "y", arena_y);
  }
  if (is_matrix<T1>::value && is_matrix<T3>::value) {
    check_matching_dims("fma", "x", arena_x, "z", arena_z);
  }
  if (is_matrix<T2>::value && is_matrix<T3>::value) {
    check_matching_dims("fma", "y", arena_y, "z", arena_z);
  }
  using inner_ret_type
      = decltype(fma(value_of(arena_x), value_of(arena_y), value_of(arena_z)));
  using ret_type = return_var_matrix_t<inner_ret_type, T1, T2, T3>;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements, the
  ////  result's, the largest operand's)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "fma", std::max(::nico::chunked_functions::elements_of_an_operand(arena_x),
                      std::max(::nico::chunked_functions::elements_of_an_operand(arena_y),
                               ::nico::chunked_functions::elements_of_an_operand(arena_z))));
#endif
  arena_t<ret_type> ret
      = fma(value_of(arena_x), value_of(arena_y), value_of(arena_z));
  reverse_pass_callback(
      internal::fma_reverse_pass(arena_x, arena_y, arena_z, ret));
  return ret_type(ret);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma>(x, y, z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_fma, false>(
          [](const auto&... nico_a) { return fma(nico_a...); }, x, y, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y), decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return fma(nico_a...); }(x, y, z));
    } else {
      constexpr bool out_vcol = std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value;
      constexpr bool out_vrow = std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
      constexpr bool out_vmat = std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value;
      if constexpr ((out_vcol || out_vrow || out_vmat)
                    && !is_var_matrix<T1>::value && !is_var_matrix<T2>::value && !is_var_matrix<T3>::value) {
        Eigen::Index out_r = 0;
        Eigen::Index out_c = 0;
        bool dims_ok = true;
        if constexpr (is_matrix<T1>::value) {
          out_r = x.rows();
          out_c = x.cols();
        } else if constexpr (is_matrix<T2>::value) {
          out_r = y.rows();
          out_c = y.cols();
        } else if constexpr (is_matrix<T3>::value) {
          out_r = z.rows();
          out_c = z.cols();
        }
        if constexpr (is_matrix<T1>::value && is_matrix<T2>::value) {
          dims_ok = dims_ok && (x.rows() == y.rows() && x.cols() == y.cols());
        }
        if constexpr (is_matrix<T1>::value && is_matrix<T3>::value) {
          dims_ok = dims_ok && (x.rows() == z.rows() && x.cols() == z.cols());
        }
        if constexpr (is_matrix<T2>::value && is_matrix<T3>::value) {
          dims_ok = dims_ok && (y.rows() == z.rows() && y.cols() == z.cols());
        }
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        const bool any_held = nico_is_held(x) || nico_is_held(y) || nico_is_held(z);
        bool cut_ok = false;
        if constexpr (out_vmat) {
          const bool col_cut = (out_r > 0 && out_c > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(out_c)) || any_held)
                                && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(out_r)) || any_held)
                                && ::nico::auto_chunking::buffer_can_wait(out_r)
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(out_r)));
          const bool row_cut = (out_r > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(out_r)) || any_held) && out_c > 0
                                && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(out_c)) || any_held)
                                && ::nico::auto_chunking::buffer_can_wait(out_c)
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(out_c)));
          if (dims_ok && row_cut) {
            using v_t = stan::math::var_value<double>;
            using vec_t = Eigen::Matrix<v_t, -1, 1>;
            using mat_t = Eigen::Matrix<v_t, -1, -1>;
            using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
            using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
            auto is_vmat_in_rows = [](const auto& obj) -> bool {
              using Obj = std::decay_t<decltype(obj)>;
              if constexpr (std::is_same<Obj, mat_t>::value) {
                return reinterpret_cast<const mat_st_t&>(obj).nico_in_rows();
              } else {
                return false;
              }
            };
            auto vmat_row_ok = [](const auto& obj) -> bool {
              using Obj = std::decay_t<decltype(obj)>;
              if constexpr (std::is_same<Obj, mat_t>::value) {
                return reinterpret_cast<const mat_st_t&>(obj).nico_in_rows();
              } else {
                return !is_matrix<Obj>::value;
              }
            };
            if ((is_vmat_in_rows(x) || is_vmat_in_rows(y) || is_vmat_in_rows(z))
                && vmat_row_ok(x) && vmat_row_ok(y) && vmat_row_ok(z)) {
              mat_t out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              out_st.nico_wait_in_rows(out_r, out_c);
              bool all_held = true;
              auto row_arg = [](const auto& obj, Eigen::Index i) {
                using Obj = std::decay_t<decltype(obj)>;
                if constexpr (std::is_same<Obj, mat_t>::value) {
                  return stan::math::to_vector(stan::math::row(obj, static_cast<int>(i + 1)));
                } else {
                  return obj;
                }
              };
              for (Eigen::Index i = 0; i < out_r; i++) {
                vec_t ri = stan::math::fma(row_arg(x, i), row_arg(y, i), row_arg(z, i));
                const auto& ri_st = reinterpret_cast<const col_st_t&>(ri);
                if (!ri_st.nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
                const std::uintptr_t hh = ri_st.nico_operation();
                ::nico::auto_chunking::operation_is_shared(hh);
                ::nico::auto_chunking::a_vector_holds_the_operation(hh);
                out_st.nico_hold_the_row(i, hh);
              }
              if (all_held) {
                return out;
              }
            }
          }
          cut_ok = col_cut || row_cut;
        } else {
          const Eigen::Index cut_len = out_vrow ? out_c : out_r;
          cut_ok = (cut_len > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(cut_len)) || any_held)
                    && ::nico::auto_chunking::buffer_can_wait(cut_len)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(cut_len)));
        }
        if (dims_ok && cut_ok) {
          if constexpr (is_matrix<T1>::value && is_matrix<T2>::value) {
            return stan::math::add(stan::math::elt_multiply(x, y), z);
          } else if constexpr (is_matrix<T1>::value || is_matrix<T2>::value) {
            return stan::math::add(stan::math::multiply(x, y), z);
          } else {
            return stan::math::add(x * y, z);
          }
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
