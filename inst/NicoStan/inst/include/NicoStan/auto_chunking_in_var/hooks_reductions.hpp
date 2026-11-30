#pragma once
////
//// ---- Hooks of the reductions: which calls auto-chunking takes over (declarations only) ----
////
//// A reduction closes an R-row expression into one scalar. It is taken over only when an argument is an R-row
//// expression (a chain to close); a plain vector of var has no chain and is reduced by Stan. Every apply returns
//// var, so that a hook put into one of Stan's non-template definitions (log_sum_exp(var, var), variance of a
//// std::vector of var, ...) compiles; there its takes_over is false and the call is never made.
////
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_var {

struct tag_dot_self {};
struct tag_dot_product {};
struct tag_squared_distance {};
struct tag_log_sum_exp {};
struct tag_mean {};
struct tag_variance {};
struct tag_sd {};

using var_of_reductions = stan::math::var_value<double>;

//// two arguments of R rows each: column vectors, at least one an R-row expression
template <typename T>
constexpr bool is_vector_of_reduction_v = is_var_vector_v<T> || is_double_vector_v<T>;
template <typename A, typename B>
constexpr bool reduction_of_two_takes_over_v = (is_chunked_v<A> && is_vector_of_reduction_v<B>)
                                               || (is_chunked_v<B> && is_vector_of_reduction_v<A>);

template <typename A, typename B>
inline var_of_reductions nico_dot_product(const A& a, const B& b);

template <typename A>
struct hook<tag_dot_self, A> {
      static constexpr bool takes_over = is_chunked_v<A>;
      template <typename X>
      static var_of_reductions apply(const X& a);
};

template <typename A, typename B>
struct hook<tag_dot_product, A, B> {
      static constexpr bool takes_over = reduction_of_two_takes_over_v<A, B>;
      template <typename X, typename Y>
      static var_of_reductions apply(const X& a, const Y& b);
};

template <typename A, typename B>
struct hook<tag_squared_distance, A, B> {
      static constexpr bool takes_over = reduction_of_two_takes_over_v<A, B>;
      template <typename X, typename Y>
      static var_of_reductions apply(const X& a, const Y& b);
};

template <typename A>
struct hook<tag_log_sum_exp, A> {
      static constexpr bool takes_over = is_chunked_v<A>;
      template <typename X>
      static var_of_reductions apply(const X& a);
};

//// log_sum_exp of two scalars: Stan's own
template <typename A, typename B>
struct hook<tag_log_sum_exp, A, B> {
      static constexpr bool takes_over = false;
      template <typename X, typename Y>
      static var_of_reductions apply(const X& a, const Y& b);
};

template <typename A>
struct hook<tag_mean, A> {
      static constexpr bool takes_over = is_chunked_v<A>;
      template <typename X>
      static var_of_reductions apply(const X& a);
};

template <typename A>
struct hook<tag_variance, A> {
      static constexpr bool takes_over = is_chunked_v<A>;
      template <typename X>
      static var_of_reductions apply(const X& a);
};

template <typename A>
struct hook<tag_sd, A> {
      static constexpr bool takes_over = is_chunked_v<A>;
      template <typename X>
      static var_of_reductions apply(const X& a);
};

}  // namespace chunked_var
}  // namespace nico
