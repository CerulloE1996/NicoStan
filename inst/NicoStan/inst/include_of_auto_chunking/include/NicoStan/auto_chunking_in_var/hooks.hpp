#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// What a patched Stan Math function asks before its own body. takes_over (a constant): may auto-chunking take a
//// call of these types; takes_over_now (the call): are its rows cut (the model's N and N_chunks), outside every
//// piece; apply: the call held (a function that works value by value) or closed (a function that sums them)
//// through the connection. A call not taken runs the function's own body; inside a piece no call is taken, so
//// every piece runs Stan's own functions on its own rows.
////
//// Included from inside Stan Math's own headers, after the connection's entry points: only traits and
//// declarations here, and every Stan name in a body is a dependent one (found when the call is made).
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/entry_points_of_the_connection.hpp>
#include <stan/math/prim/meta/is_eigen_dense_base.hpp>

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace stan {
namespace math {

//// (a density hooked outside a template of propto: never taken)
constexpr int propto = 2;

}  // namespace math
}  // namespace stan

namespace nico {
namespace chunked_var {

struct tag_add {};
struct tag_subtract {};
struct tag_elt_multiply {};
struct tag_elt_divide {};
struct tag_divide {};
struct tag_multiply {};
struct tag_minus {};
struct tag_sum {};
struct tag_fmax {};
struct tag_fmin {};
struct tag_dot_self {};
struct tag_dot_product {};
struct tag_squared_distance {};
struct tag_log_sum_exp {};
struct tag_mean {};
struct tag_variance {};
struct tag_sd {};
struct tag_rows_dot_product {};
struct tag_columns_dot_product {};
struct tag_diag_pre_multiply {};
struct tag_diag_post_multiply {};
struct tag_fma {};
struct tag_pow {};

//// (nothing is ever made whole for a reader: a read barrier has nothing to do)
template <typename... Args>
inline void nico_materialise_open_operands_in(const char*,
                                              const Args&...) {}

////
//// ---- The operands a call may have ---------------------------------------------------------------------------
////
using var_t = stan::math::var_value<double>;

template <typename T>
inline constexpr bool is_var_v = std::is_same<std::decay_t<T>, var_t>::value;

template <typename T>
inline constexpr bool is_scalar_v = is_var_v<T> || std::is_arithmetic<std::decay_t<T>>::value;

template <typename T>
inline constexpr bool is_dense_v = stan::is_eigen_dense_base<std::decay_t<T>>::value;

template <typename T, bool = is_dense_v<T>>
struct dense_scalar {

      using type = void;

};
template <typename T>
struct dense_scalar<T, true> {

      using type = typename std::decay_t<T>::Scalar;

};

template <typename T>
struct element_of_an_array {

      using type = void;

};
template <typename E, typename A>
struct element_of_an_array<std::vector<E, A>> {

      using type = E;

};

//// a column vector, row vector or matrix whose sizes are given when it is made (the shapes a held state has)
template <typename T, bool = is_dense_v<T>>
struct can_be_held : std::false_type {};
template <typename T>
struct can_be_held<T, true> {

      using X = std::decay_t<T>;
      static constexpr bool value = (X::RowsAtCompileTime == -1 || X::RowsAtCompileTime == 1)
                                    && (X::ColsAtCompileTime == -1 || X::ColsAtCompileTime == 1)
                                    && !(X::RowsAtCompileTime == 1 && X::ColsAtCompileTime == 1);

};

//// its values one block, next to each other (a vector, or a matrix that is its own object)
template <typename T, bool = is_dense_v<T>>
struct values_in_one_block_of : std::false_type {};
template <typename T>
struct values_in_one_block_of<T, true> {

      using X = std::decay_t<T>;
      static constexpr bool direct = (X::Flags & Eigen::DirectAccessBit) != 0 && X::InnerStrideAtCompileTime == 1;
      static constexpr bool vector = X::RowsAtCompileTime == 1 || X::ColsAtCompileTime == 1;
      static constexpr bool own_object = std::is_same<X, typename X::PlainObject>::value;
      static constexpr bool value = direct && (vector || own_object);

};

//// a container of var a piece can read: dense, of a shape that can be held (an expression's vars are copied
//// to the arena when it is held)
template <typename T>
inline constexpr bool is_var_container_v = is_dense_v<T> && can_be_held<T>::value
                                           && std::is_same<typename dense_scalar<T>::type, var_t>::value;

//// a container of data a piece can read (any dense expression, read by its values), or an array of scalars
template <typename T>
inline constexpr bool is_data_container_v = (is_dense_v<T> && can_be_held<T>::value
                                             && std::is_arithmetic<typename dense_scalar<T>::type>::value)
                                            || std::is_arithmetic<typename element_of_an_array<
                                                   std::decay_t<T>>::type>::value;

template <typename T>
inline constexpr bool is_var_array_v = is_var_v<typename element_of_an_array<std::decay_t<T>>::type>;

template <typename T>
inline constexpr bool is_container_v = is_var_container_v<T> || is_data_container_v<T> || is_var_array_v<T>;

template <typename T>
inline constexpr bool has_vars_v = is_var_v<T> || is_var_container_v<T> || is_var_array_v<T>;

//// a call that works value by value: every operand a scalar or a container, one container at least, and a var
template <typename... Ts>
inline constexpr bool values_call_v = ((is_scalar_v<Ts> || is_container_v<Ts>) && ...)
                                      && (is_container_v<Ts> || ...) && (has_vars_v<Ts> || ...);

//// the held result of such a call: a container of var of the first container's shape
template <typename T, bool = is_dense_v<T>>
struct var_plain_of {

      using type = void;

};
template <typename T>
struct var_plain_of<T, true> {

      using X = std::decay_t<T>;
      using type = Eigen::Matrix<var_t, X::RowsAtCompileTime, X::ColsAtCompileTime>;

};
template <typename... Ts>
struct plain_of_the_call {

      using type = void;

};
template <typename T,
          typename... Rest>
struct plain_of_the_call<T, Rest...> {

      using type = std::conditional_t<!std::is_void<typename var_plain_of<T>::type>::value,
                                      typename var_plain_of<T>::type,
                                      typename plain_of_the_call<Rest...>::type>;

};

//// rows and columns of the first dense operand
template <typename... X>
inline std::pair<Eigen::Index, Eigen::Index> shape_of_the_call(const X&... x) {

      Eigen::Index rows = -1;
      Eigen::Index cols = -1;
      auto one = [&](const auto& y) {

            if constexpr (is_dense_v<decltype(y)>) {
                  if (rows < 0) {
                        rows = y.rows();
                        cols = y.cols();
                  }
            }

      };
      (one(x), ...);
      return {rows, cols};

}

////
//// ---- The hooks ----------------------------------------------------------------------------------------------
////
template <typename Tag, typename... Ts>
struct hook {

      static constexpr bool takes_over = false;

};

//// a function that works value by value, held: Op is Stan's own function, called on each piece's values
template <typename Op, typename... Ts>
struct values_hook {

      static constexpr bool takes_over = values_call_v<Ts...>;

      template <typename... X>
      static bool takes_over_now(const X&... x) {

            return nico_takes_over(x...);

      }
      template <typename... X>
      static auto apply(const X&... x) {

            using Plain = typename plain_of_the_call<X...>::type;
            const std::pair<Eigen::Index, Eigen::Index> shape = shape_of_the_call(x...);
            return nico_defer_rowwise_as<Plain>(shape.first, shape.second, Op{}, x...);

      }

};

//// a piece's numbers for Eigen's elementwise arithmetic: a container as an array, a number as it is (the same
//// arithmetic, value by value, as Stan's functions do on their vars' values)
inline double array_of_numbers(double x) { return x; }
template <typename X,
          std::enable_if_t<stan::is_eigen<X>::value
                           && std::is_same<typename X::Scalar, double>::value>* = nullptr>
inline auto array_of_numbers(const X& x) {

      return x.array();

}

//// (Stan's own functions, found from their operands' namespace when a piece calls them; numbers(...) the same
//// arithmetic on the numbers of a walk of the values only)
struct op_add {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return add(a, b); }
      template <typename A, typename B>
      auto numbers(const A& a,
                   const B& b) const -> decltype((array_of_numbers(a) + array_of_numbers(b)).matrix()) {

            return (array_of_numbers(a) + array_of_numbers(b)).matrix();

      }

};
struct op_subtract {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return subtract(a, b); }
      template <typename A, typename B>
      auto numbers(const A& a,
                   const B& b) const -> decltype((array_of_numbers(a) - array_of_numbers(b)).matrix()) {

            return (array_of_numbers(a) - array_of_numbers(b)).matrix();

      }

};
struct op_elt_multiply {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return elt_multiply(a, b); }
      template <typename A, typename B>
      auto numbers(const A& a,
                   const B& b) const -> decltype((array_of_numbers(a) * array_of_numbers(b)).matrix()) {

            return (array_of_numbers(a) * array_of_numbers(b)).matrix();

      }

};
struct op_elt_divide {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return elt_divide(a, b); }
      template <typename A, typename B>
      auto numbers(const A& a,
                   const B& b) const -> decltype((array_of_numbers(a) / array_of_numbers(b)).matrix()) {

            return (array_of_numbers(a) / array_of_numbers(b)).matrix();

      }

};
struct op_divide {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return divide(a, b); }
      template <typename A, typename B>
      auto numbers(const A& a,
                   const B& b) const -> decltype((array_of_numbers(a) / array_of_numbers(b)).matrix()) {

            return (array_of_numbers(a) / array_of_numbers(b)).matrix();

      }

};
struct op_minus {

      template <typename A>
      auto operator()(const A& a) const { return minus(a); }
      template <typename A>
      auto numbers(const A& a) const -> decltype((-array_of_numbers(a)).matrix()) {

            return (-array_of_numbers(a)).matrix();

      }

};
struct op_fma {

      template <typename A, typename B, typename C>
      auto operator()(const A& a, const B& b, const C& c) const { return fma(a, b, c); }

};
struct op_pow {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return pow(a, b); }

};
struct op_fmin {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return fmin(a, b); }

};
struct op_fmax {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return fmax(a, b); }

};

template <typename A, typename B>
struct hook<tag_add, A, B> : values_hook<op_add, A, B> {};
template <typename A, typename B>
struct hook<tag_subtract, A, B> : values_hook<op_subtract, A, B> {};
template <typename A, typename B>
struct hook<tag_elt_multiply, A, B> : values_hook<op_elt_multiply, A, B> {};
template <typename A, typename B>
struct hook<tag_elt_divide, A, B> : values_hook<op_elt_divide, A, B> {};
template <typename A, typename B>
struct hook<tag_divide, A, B> : values_hook<op_divide, A, B> {};
template <typename A, typename B, typename C>
struct hook<tag_fma, A, B, C> : values_hook<op_fma, A, B, C> {};
template <typename A, typename B>
struct hook<tag_pow, A, B> : values_hook<op_pow, A, B> {};

//// fmin and fmax of containers return Stan's expression of their operands: a call of these types (each operand a
//// scalar or an Eigen container, never an array) returns the plain container, held or not
template <typename A>
inline constexpr bool is_scalar_or_dense_v = is_scalar_v<A> || is_dense_v<A>;
template <typename A, typename B>
struct hook<tag_fmin, A, B> : values_hook<op_fmin, A, B> {

      static constexpr bool takes_over = values_call_v<A, B> && is_scalar_or_dense_v<A>
                                         && is_scalar_or_dense_v<B>;

      template <typename X, typename Y>
      static auto stans_own(const X& a,
                            const Y& b) {

            using Plain = typename plain_of_the_call<X, Y>::type;
            return Plain(apply_scalar_binary(a, b, [](const auto& c,
                                                      const auto& d) { return fmin(c, d); }));

      }

};
template <typename A, typename B>
struct hook<tag_fmax, A, B> : values_hook<op_fmax, A, B> {

      static constexpr bool takes_over = values_call_v<A, B> && is_scalar_or_dense_v<A>
                                         && is_scalar_or_dense_v<B>;

      template <typename X, typename Y>
      static auto stans_own(const X& a,
                            const Y& b) {

            using Plain = typename plain_of_the_call<X, Y>::type;
            return Plain(apply_scalar_binary(a, b, [](const auto& c,
                                                      const auto& d) { return fmax(c, d); }));

      }

};

//// minus returns an expression of its operand: a call of these types returns the plain container, held or not
template <typename A>
struct hook<tag_minus, A> : values_hook<op_minus, A> {

      static constexpr bool takes_over = is_var_container_v<A>;

      template <typename X>
      static auto stans_own(const X& x) {

            return typename var_plain_of<X>::type(-x);

      }

};

//// the elementwise functions of apply_scalar_unary: F is Stan's own functor, F::fun its function of one var (a
//// var of a var, for every functor apply_scalar_unary takes)
template <typename F, typename T>
struct unary_hook {

      static constexpr bool takes_over = is_var_container_v<T>;

      template <typename X>
      static bool takes_over_now(const X& x) {

            return nico_takes_over(x);

      }
      template <typename X>
      static auto apply(const X& x) {

            using Plain = typename var_plain_of<X>::type;
            auto of_the_piece = with_numbers([](const auto& rows) {

                  return rows.unaryExpr([](const auto& v) { return F::fun(v); });

            }, [](const auto& rows) {

                  return rows.unaryExpr([](double v) { return static_cast<double>(F::fun(v)); });

            });
            return nico_defer_rowwise_as<Plain>(x.rows(), x.cols(), of_the_piece, x);

      }
      //// (a call of these types returns the plain container, held or not)
      template <typename X>
      static auto stans_own(const X& x) {

            return typename var_plain_of<X>::type(x.unaryExpr([](const auto& v) { return F::fun(v); }));

      }

};

//// the elementwise nico_ functions of NicoSIMD: K is the nico_ function's own kernel of one chunk (K::value
//// and K::derivative, defined in NicoSIMD's auto_chunking_kernels.hpp, which its stan_external_functions.hpp
//// includes at its end under auto-chunking); a call whose rows are cut is held, each piece running K on its
//// own rows; any other call (not cut, or inside a piece) runs K once on all its values
struct kernel_nico_exp;
struct kernel_nico_expm1;
struct kernel_nico_log;
struct kernel_nico_log1p;
struct kernel_nico_log1m;
struct kernel_nico_log1p_exp;
struct kernel_nico_log1m_exp;
struct kernel_nico_inv_logit;
struct kernel_nico_log_inv_logit;
struct kernel_nico_log1m_inv_logit;
struct kernel_nico_logit;
struct kernel_nico_tanh;
struct kernel_nico_square;
struct kernel_nico_sqrt;
struct kernel_nico_Phi;
struct kernel_nico_log_Phi;
struct kernel_nico_inv_Phi;
struct kernel_nico_Phi_approx;
struct kernel_nico_log_Phi_approx;
struct kernel_nico_inv_Phi_approx;
struct kernel_nico_inv_Phi_approx_from_logit_prob;
struct kernel_nico_sinh;
struct kernel_nico_cosh;
struct kernel_nico_asinh;
struct kernel_nico_acosh;
struct kernel_nico_atanh;

template <typename K, typename T>
struct kernel_hook {

      static constexpr bool takes_over = is_var_container_v<T>;

      template <typename X>
      static typename var_plain_of<X>::type apply(const X& x) {

            using Plain = typename var_plain_of<X>::type;
            if (nico_takes_over(x)) {
                  auto of_the_piece = [](const auto& rows) { return nico_kernel_of<K>(rows); };
                  return nico_defer_rowwise_as<Plain>(x.rows(), x.cols(), of_the_piece, x);
            }
            return nico_kernel_of<K>(x);

      }

};

//// the nico_ densities and sums of NicoSIMD whose every container argument is the call's rows: closed through
//// the copy of nico_reduce_sum_static, each piece calling the function itself on its rows (the types of the
//// call, read without evaluating its arguments)
template <typename... A>
struct types_of_the_call {};
template <typename... A>
types_of_the_call<A...> types_of(const A&...);
template <typename T>
struct closes : std::false_type {};
template <typename... A>
struct closes<types_of_the_call<A...>> : std::integral_constant<bool, values_call_v<A...>> {};

#define NICO_AUTO_CHUNKING_CLOSE(CALL, ...)                                                            \
      if constexpr (::nico::chunked_var::closes<                                                       \
                        decltype(::nico::chunked_var::types_of(__VA_ARGS__))>::value) {                \
            if (::nico::chunked_var::nico_takes_over(__VA_ARGS__)) {                                   \
                  return ::nico::chunked_var::nico_close_rowwise(                                      \
                      [](const auto&... rows_of_the_piece) {                                           \
                            return CALL(rows_of_the_piece..., nullptr);                                \
                      },                                                                               \
                      __VA_ARGS__);                                                                    \
            }                                                                                          \
      }

//// the elementwise nico_ functions of NicoSIMD written without its macro (one operand or more): held, of the
//// first container's shape, each piece calling the function itself on the plain vectors of its rows (some take
//// only a plain vector)
template <typename X>
inline decltype(auto) plain_rows_of_the_piece(const X& x) {

      if constexpr (is_dense_v<X>) {
            return typename std::decay_t<X>::PlainObject(x);
      } else {
            return (x);
      }

}

template <typename F, typename... X>
inline typename plain_of_the_call<X...>::type nico_hold_rowwise(const F& f,
                                                               const X&... x) {

      using Plain = typename plain_of_the_call<X...>::type;
      const std::pair<Eigen::Index, Eigen::Index> shape = shape_of_the_call(x...);
      return nico_defer_rowwise_as<Plain>(shape.first, shape.second, f, x...);

}

#define NICO_AUTO_CHUNKING_HOLD(CALL, ...)                                                             \
      if constexpr (::nico::chunked_var::closes<                                                       \
                        decltype(::nico::chunked_var::types_of(__VA_ARGS__))>::value) {                \
            if (::nico::chunked_var::nico_takes_over(__VA_ARGS__)) {                                   \
                  return ::nico::chunked_var::nico_hold_rowwise(                                       \
                      [](const auto&... rows_of_the_piece) {                                           \
                            return CALL(::nico::chunked_var::plain_rows_of_the_piece(                  \
                                            rows_of_the_piece)..., nullptr);                           \
                      },                                                                               \
                      __VA_ARGS__);                                                                    \
            }                                                                                          \
      }

////
//// ---- The functions that sum values: closed through the copy of nico_reduce_sum_static ----------------------
////
template <typename T>
inline constexpr bool sums_a_var_container_v = is_var_container_v<T> || is_var_array_v<T>;

struct op_dot_self {

      template <typename A>
      auto operator()(const A& a) const { return dot_self(a); }

};
struct op_squared_distance {

      template <typename A, typename B>
      auto operator()(const A& a, const B& b) const { return squared_distance(a, b); }

};
struct op_sum {

      template <typename A>
      auto operator()(const A& a) const { return sum(a); }

};
//// the sum of the squares of a piece's values less the mean (the mean shared, a var of every piece)
struct op_sum_of_squares_about {

      template <typename A, typename M>
      auto operator()(const A& a, const M& m) const { return dot_self(subtract(a, m)); }

};

template <typename A>
struct hook<tag_dot_self, A> {

      static constexpr bool takes_over = sums_a_var_container_v<A>;

      template <typename X>
      static bool takes_over_now(const X& x) { return nico_takes_over(x); }
      template <typename X>
      static auto apply(const X& x) { return nico_close_rowwise(op_dot_self{}, x); }

};

template <typename A, typename B>
struct hook<tag_squared_distance, A, B> {

      static constexpr bool takes_over = values_call_v<A, B> && is_container_v<A> && is_container_v<B>;

      template <typename X, typename Y>
      static bool takes_over_now(const X& x,
                                 const Y& y) { return nico_takes_over(x, y); }
      template <typename X, typename Y>
      static auto apply(const X& x,
                        const Y& y) { return nico_close_rowwise(op_squared_distance{}, x, y); }

};

template <typename A>
struct hook<tag_mean, A> {

      static constexpr bool takes_over = sums_a_var_container_v<A>;

      template <typename X>
      static bool takes_over_now(const X& x) { return nico_takes_over(x); }
      template <typename X>
      static auto apply(const X& x) {

            return nico_close_rowwise(op_sum{}, x) / static_cast<double>(x.size());

      }

};

//// the sample variance: the sum of the squares about the mean, over the number of values less one
template <typename A>
struct hook<tag_variance, A> {

      static constexpr bool takes_over = sums_a_var_container_v<A>;

      template <typename X>
      static bool takes_over_now(const X& x) { return nico_takes_over(x); }
      template <typename X>
      static auto apply(const X& x) {

            const auto m = nico_close_rowwise(op_sum{}, x) / static_cast<double>(x.size());
            return nico_close_rowwise(op_sum_of_squares_about{}, x, m) / static_cast<double>(x.size() - 1);

      }

};

template <typename A>
struct hook<tag_sd, A> {

      static constexpr bool takes_over = sums_a_var_container_v<A>;

      template <typename X>
      static bool takes_over_now(const X& x) { return nico_takes_over(x); }
      template <typename X>
      static auto apply(const X& x) { return sqrt(hook<tag_variance, A>::apply(x)); }

};

////
//// ---- The densities: each piece's density on its own rows, Stan's own function on the piece's tape ----------
////
//// Which arguments are the rows is set by the density's signature, never by the model: every argument that is a
//// container is the call's rows (every density that works row by row takes them so), except an ordered density's
//// cut-points vector, given whole to every piece.
enum form_t : int {

      form_elementwise = 0,
      form_ordered = 1,
      form_glm = 2,
      form_ordered_glm = 3,
      form_normal_glm = 4

};

template <typename K, int P>
struct tag_density {};

template <int form>
struct operands_of_the_form {

      template <typename... X>
      static auto of(const X&... x) {

            return std::tuple<const X&...>(x...);

      }

};
template <>
struct operands_of_the_form<form_ordered> {

      template <typename Y, typename L, typename C>
      static auto of(const Y& y,
                     const L& lambda,
                     const C& c) {

            if constexpr (is_dense_v<C>) {
                  return std::tuple<const Y&, const L&, as_whole<C>>(y, lambda, as_whole<C>{c});
            } else {
                  return std::tuple<const Y&, const L&, const C&>(y, lambda, c);
            }

      }

};

//// a GLM: y and alpha by rows (or one value), x by its rows, beta whole
template <>
struct operands_of_the_form<form_glm> {

      template <typename Y, typename X, typename A, typename B>
      static auto of(const Y& y,
                     const X& x,
                     const A& alpha,
                     const B& beta) {

            return std::tuple<const Y&, as_rows<X>, const A&, as_whole<B>>(y, as_rows<X>{x}, alpha,
                                                                         as_whole<B>{beta});

      }

};
//// an ordered GLM: y by rows, x by its rows, beta and the cut-points whole
template <>
struct operands_of_the_form<form_ordered_glm> {

      template <typename Y, typename X, typename B, typename C>
      static auto of(const Y& y,
                     const X& x,
                     const B& beta,
                     const C& cuts) {

            return std::tuple<const Y&, as_rows<X>, as_whole<B>, as_whole<C>>(y, as_rows<X>{x}, as_whole<B>{beta},
                                                                             as_whole<C>{cuts});

      }

};

//// a normal GLM: y, alpha and sigma by rows (or one value), x by its rows, beta whole
template <>
struct operands_of_the_form<form_normal_glm> {

      template <typename Y, typename X, typename A, typename B, typename S>
      static auto of(const Y& y,
                     const X& x,
                     const A& alpha,
                     const B& beta,
                     const S& sigma) {

            return std::tuple<const Y&, as_rows<X>, const A&, as_whole<B>, const S&>(y, as_rows<X>{x}, alpha,
                                                                                    as_whole<B>{beta}, sigma);

      }

};

//// an array of vectors (one per row of the call, each piece its own vectors whole), and whether they hold vars
template <typename T>
inline constexpr bool is_array_of_vectors_v = is_dense_v<typename element_of_an_array<std::decay_t<T>>::type>;
template <typename T>
inline constexpr bool has_vars_in_its_vectors_v
    = is_var_v<typename dense_scalar<typename element_of_an_array<std::decay_t<T>>::type>::type>;

//// the operands of an ordered density: the cut-points a vector (whole), or an array of them, one per row
template <int form, typename... Ts>
struct density_takes_over {

      static constexpr bool value = values_call_v<Ts...>;

};
template <typename Y, typename L, typename C>
struct density_takes_over<form_ordered, Y, L, C> {

      //// (y and the locations of the call's rows, one of them a container; a var in them or in the cut points)
      static constexpr bool rows = (is_scalar_v<Y> || is_container_v<Y>) && (is_scalar_v<L> || is_container_v<L>)
                                   && (is_container_v<Y> || is_container_v<L>);
      static constexpr bool cut_points = is_dense_v<C> || is_scalar_v<C> || is_array_of_vectors_v<C>;
      static constexpr bool vars = has_vars_v<Y> || has_vars_v<L> || is_var_v<C>
                                   || is_var_v<typename dense_scalar<C>::type> || has_vars_in_its_vectors_v<C>;
      static constexpr bool value = rows && cut_points && vars;

};

//// a GLM: x a matrix of the call's rows, beta (and the cut-points) a vector, one of them var
template <typename Y, typename X, typename A, typename B>
struct density_takes_over<form_glm, Y, X, A, B> {

      static constexpr bool value = is_dense_v<X> && is_dense_v<B> && (is_scalar_v<Y> || is_container_v<Y>)
                                    && (is_scalar_v<A> || is_container_v<A>)
                                    && (has_vars_v<X> || has_vars_v<A>
                                        || is_var_v<typename dense_scalar<B>::type>);

};
template <typename Y, typename X, typename A, typename B, typename S>
struct density_takes_over<form_normal_glm, Y, X, A, B, S> {

      static constexpr bool value = is_dense_v<X> && is_dense_v<B> && (is_scalar_v<Y> || is_container_v<Y>)
                                    && (is_scalar_v<A> || is_container_v<A>)
                                    && (is_scalar_v<S> || is_container_v<S>)
                                    && (has_vars_v<Y> || has_vars_v<X> || has_vars_v<A> || has_vars_v<S>
                                        || is_var_v<typename dense_scalar<B>::type>);

};
template <typename Y, typename X, typename B, typename C>
struct density_takes_over<form_ordered_glm, Y, X, B, C> {

      static constexpr bool value = is_dense_v<X> && is_dense_v<B> && is_dense_v<C> && is_container_v<Y>
                                    && (has_vars_v<X> || is_var_v<typename dense_scalar<B>::type>
                                        || is_var_v<typename dense_scalar<C>::type>);

};

template <typename K, int P, typename... Ts>
struct hook<tag_density<K, P>, Ts...> {

      static constexpr bool takes_over = (P == 0 || P == 1) && density_takes_over<K::form, Ts...>::value;

      template <typename... X>
      static bool takes_over_now(const X&... x) {

            return std::apply([](const auto&... o) { return nico_takes_over(o...); },
                              operands_of_the_form<K::form>::of(x...));

      }
      template <typename... X>
      static auto apply(const X&... x) {

            auto density_of_the_piece = [](const auto&... a) { return K::template run<P>(a...); };
            return std::apply([&](const auto&... o) { return nico_close_rowwise(density_of_the_piece, o...); },
                              operands_of_the_form<K::form>::of(x...));

      }

};

//// each density: Stan's own definition without the hook (its nico_unhooked_ copy, found in stan::math from the
//// arguments' namespace), its form and its tag
struct never_a_call {};

#define NICO_AUTO_CHUNKING_DENSITY(name, its_form)                                                               \
      template <bool P, typename... A>                                                                           \
      void nico_unhooked_##name(never_a_call, const A&...);                                                      \
      struct kernel_##name {                                                                                     \
            static constexpr int form = its_form;                                                                \
            template <int P, typename... A>                                                                      \
            static inline auto run(const A&... a) {                                                              \
                  return nico_unhooked_##name<P == 1>(a...);                                                     \
            }                                                                                                    \
      };                                                                                                         \
      template <int P>                                                                                           \
      using tag_##name = tag_density<kernel_##name, P>;

NICO_AUTO_CHUNKING_DENSITY(bernoulli_logit_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(beta_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(exponential_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(inv_gamma_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(lognormal_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(normal_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(std_normal_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(student_t_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(uniform_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(weibull_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(ordered_logistic_lpmf, form_ordered)

NICO_AUTO_CHUNKING_DENSITY(bernoulli_logit_glm_lpmf, form_glm)
NICO_AUTO_CHUNKING_DENSITY(poisson_log_glm_lpmf, form_glm)
NICO_AUTO_CHUNKING_DENSITY(ordered_logistic_glm_lpmf, form_ordered_glm)
NICO_AUTO_CHUNKING_DENSITY(normal_id_glm_lpdf, form_normal_glm)

//// a log CDF or log CCDF: a sum over the call's rows, with no propto
#define NICO_AUTO_CHUNKING_LOG_CDF(name)                                                                         \
      template <typename... A>                                                                                   \
      void nico_unhooked_##name(never_a_call, const A&...);                                                      \
      struct kernel_##name {                                                                                     \
            static constexpr int form = form_elementwise;                                                        \
            template <int P, typename... A>                                                                      \
            static inline auto run(const A&... a) {                                                              \
                  return nico_unhooked_##name(a...);                                                             \
            }                                                                                                    \
      };                                                                                                         \
      template <int P>                                                                                           \
      using tag_##name = tag_density<kernel_##name, P>;

NICO_AUTO_CHUNKING_DENSITY(bernoulli_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(beta_binomial_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(beta_neg_binomial_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(beta_proportion_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(binomial_logit_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(binomial_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(cauchy_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(chi_square_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(double_exponential_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(exp_mod_normal_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(frechet_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(gamma_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(gumbel_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(inv_chi_square_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(logistic_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(loglogistic_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(neg_binomial_2_log_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(neg_binomial_2_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(neg_binomial_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(normal_sufficient_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(pareto_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(pareto_type_2_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(poisson_log_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(poisson_lpmf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(rayleigh_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(scaled_inv_chi_square_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(skew_double_exponential_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_DENSITY(skew_normal_lpdf, form_elementwise)
NICO_AUTO_CHUNKING_LOG_CDF(bernoulli_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(bernoulli_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_binomial_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_binomial_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_neg_binomial_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_neg_binomial_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_proportion_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(beta_proportion_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(binomial_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(binomial_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(cauchy_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(cauchy_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(chi_square_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(chi_square_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(double_exponential_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(double_exponential_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(exp_mod_normal_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(exp_mod_normal_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(exponential_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(exponential_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(frechet_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(frechet_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(gamma_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(gamma_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(gumbel_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(gumbel_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(inv_chi_square_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(inv_chi_square_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(inv_gamma_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(inv_gamma_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(logistic_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(logistic_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(lognormal_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(lognormal_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(neg_binomial_2_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(neg_binomial_2_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(neg_binomial_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(neg_binomial_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(normal_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(normal_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(pareto_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(pareto_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(pareto_type_2_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(pareto_type_2_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(poisson_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(poisson_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(rayleigh_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(rayleigh_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(scaled_inv_chi_square_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(scaled_inv_chi_square_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(skew_double_exponential_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(skew_double_exponential_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(skew_normal_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(skew_normal_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(std_normal_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(std_normal_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(student_t_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(student_t_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(uniform_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(uniform_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(von_mises_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(von_mises_lcdf)
NICO_AUTO_CHUNKING_LOG_CDF(weibull_lccdf)
NICO_AUTO_CHUNKING_LOG_CDF(weibull_lcdf)

#undef NICO_AUTO_CHUNKING_LOG_CDF

#undef NICO_AUTO_CHUNKING_DENSITY


}  // namespace chunked_var
}  // namespace nico
