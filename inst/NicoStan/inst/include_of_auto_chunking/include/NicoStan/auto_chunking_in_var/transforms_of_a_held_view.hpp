#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_TRANSFORMS_OF_A_HELD_VIEW_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_TRANSFORMS_OF_A_HELD_VIEW_HPP

//// The deserializer's constrained reads of a held container (lower, upper, lower and upper, offset and
//// multiplier): the values a held call, Stan's own transform on each piece's values; the log-Jacobian a closing,
//// the copy of nico_reduce_sum_static over the same values, Stan's own transform and its log-Jacobian in each
//// piece. A read that is not of a held container is Stan's own, unchanged.

#include <NicoStan/auto_chunking_in_var/connection.hpp>
#include <stan/math/rev.hpp>

#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_var {

enum class transform_kind { lower, upper, lower_and_upper, offset_and_multiplier };

////
//// ---- Stan's own transform of one piece's values, of their vars or of their numbers --------------------------
////
template <transform_kind Kind,
          typename X,
          typename... B>
inline auto stans_own_transform(const X& x,
                                const B&... bounds) {

      if constexpr (Kind == transform_kind::lower) {
            return stan::math::eval(stan::math::lb_constrain(x, bounds...));
      } else if constexpr (Kind == transform_kind::upper) {
            return stan::math::eval(stan::math::ub_constrain(x, bounds...));
      } else if constexpr (Kind == transform_kind::lower_and_upper) {
            return stan::math::eval(stan::math::lub_constrain(x, bounds...));
      } else {
            return stan::math::eval(stan::math::offset_multiplier_constrain(x, bounds...));
      }

}

//// (the held call: the same function of the piece's vars and of its numbers)
template <transform_kind Kind>
struct transform_of_the_piece {

      template <typename X,
                typename... B>
      auto operator()(const X& x,
                      const B&... bounds) const {

            return stans_own_transform<Kind>(x, bounds...);

      }
      template <typename X,
                typename... B>
      auto numbers(const X& x,
                   const B&... bounds) const {

            return stans_own_transform<Kind>(x, bounds...);

      }

};

////
//// ---- The log-Jacobian of one piece's values: what Stan's own transform adds to lp for them ------------------
////
template <transform_kind Kind>
struct log_jacobian_of_the_piece {

      template <typename X,
                typename... B>
      auto operator()(const X& x,
                      const B&... bounds) const {

            stan::return_type_t<X, B...> lp = 0;
            if constexpr (Kind == transform_kind::lower) {
                  stan::math::lb_constrain(x, bounds..., lp);
            } else if constexpr (Kind == transform_kind::upper) {
                  stan::math::ub_constrain(x, bounds..., lp);
            } else if constexpr (Kind == transform_kind::lower_and_upper) {
                  stan::math::lub_constrain(x, bounds..., lp);
            } else {
                  stan::math::offset_multiplier_constrain(x, bounds..., lp);
            }
            return lp;

      }

};

////
//// ---- Stan's own read, and its checks of the bounds' sizes ---------------------------------------------------
////
template <transform_kind Kind,
          bool Jacobian,
          typename X,
          typename LP,
          typename... B>
inline auto stans_own_constrained_read(const X& x,
                                       LP& lp,
                                       const B&... bounds) {

      if constexpr (Kind == transform_kind::lower) {
            return stan::math::lb_constrain<Jacobian>(x, bounds..., lp);
      } else if constexpr (Kind == transform_kind::upper) {
            return stan::math::ub_constrain<Jacobian>(x, bounds..., lp);
      } else if constexpr (Kind == transform_kind::lower_and_upper) {
            return stan::math::lub_constrain<Jacobian>(x, bounds..., lp);
      } else {
            return stan::math::offset_multiplier_constrain<Jacobian>(x, bounds..., lp);
      }

}

template <transform_kind Kind>
inline const char* name_of_the_transform() {

      if constexpr (Kind == transform_kind::lower) {
            return "lb_constrain";
      } else if constexpr (Kind == transform_kind::upper) {
            return "ub_constrain";
      } else if constexpr (Kind == transform_kind::lower_and_upper) {
            return "lub_constrain";
      } else {
            return "offset_multiplier_constrain";
      }

}

//// (a container bound has the operand's size, as Stan's own transform checks it before any value; of an array,
//// only a bound given per element: any other is checked with each element)
template <transform_kind Kind,
          bool Array,
          typename X,
          typename B>
inline void check_the_bound(const X& x,
                            const B& bound,
                            const char* name) {

      if constexpr (Array ? stan::is_std_vector<B>::value : !stan::is_stan_scalar<B>::value) {
            stan::math::check_matching_dims(name_of_the_transform<Kind>(), "x", x, name, bound);
      }

}

template <transform_kind Kind,
          bool Array,
          typename X,
          typename... B>
inline void check_the_bounds(const X& x,
                             const B&... bounds) {

      const char* names[] = {Kind == transform_kind::offset_and_multiplier ? "mu"
                             : Kind == transform_kind::upper              ? "ub"
                                                                          : "lb",
                             Kind == transform_kind::offset_and_multiplier ? "sigma" : "ub"};
      int k = 0;
      (check_the_bound<Kind, Array>(x, bounds, names[k++]), ...);

}

//// the element i of a bound given per element of an array, else the bound itself
template <typename B>
inline const auto& element_of_the_bound(const B& bound,
                                        std::size_t i) {

      if constexpr (stan::is_std_vector<B>::value) {
            return bound[i];
      } else {
            return bound;
      }

}

////
//// ---- The deserializer's constrained read --------------------------------------------------------------------
////
//// (an array: element by element, a bound given per element read at the element's index, as Stan's own; an
//// Eigen container of vars held by a state: its values a held call, its log-Jacobian a closing; anything else:
//// Stan's own read)
template <transform_kind Kind,
          bool Jacobian,
          typename T,
          typename LP,
          typename... B>
inline auto constrained_read(T&& x,
                             LP& lp,
                             const B&... bounds) {

      using X = std::decay_t<T>;
      if constexpr (stan::is_std_vector<X>::value) {
            check_the_bounds<Kind, true>(x, bounds...);
            using element = std::decay_t<decltype(constrained_read<Kind, Jacobian>(
                x[0], lp, element_of_the_bound(bounds, 0)...))>;
            std::vector<element> result;
            result.reserve(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) {
                  result.emplace_back(
                      constrained_read<Kind, Jacobian>(x[i], lp, element_of_the_bound(bounds, i)...));
            }
            return result;
      } else if constexpr (stan::is_eigen<X>::value && stan::is_var<stan::scalar_type_t<X>>::value
                           && std::is_same<X, stan::plain_type_t<X>>::value) {
            if (held_state_of(x) == nullptr) {
                  return X(stans_own_constrained_read<Kind, Jacobian>(x, lp, bounds...));
            }
            check_the_bounds<Kind, false>(x, bounds...);
            X held = nico_defer_rowwise_as<X>(x.rows(), x.cols(), transform_of_the_piece<Kind>{}, x, bounds...);
            if constexpr (Jacobian) {
                  lp += nico_close_rowwise(log_jacobian_of_the_piece<Kind>{}, x, bounds...);
            }
            return held;
      } else {
            return stans_own_constrained_read<Kind, Jacobian>(x, lp, bounds...);
      }

}

}  // namespace chunked_var
}  // namespace nico

#endif
