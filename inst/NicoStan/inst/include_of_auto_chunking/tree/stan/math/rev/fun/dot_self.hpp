#ifndef STAN_MATH_REV_FUN_DOT_SELF_HPP
#define STAN_MATH_REV_FUN_DOT_SELF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/square.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_4_of_autochunking_2.hpp>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the dot product of a vector of var with itself.
 *
 * @tparam T type of the vector (must have one compile time dimension equal to
 * 1)
 * @param[in] v Vector.
 * @return Dot product of the vector with itself.
 */
template <typename T, require_eigen_vector_vt<is_var, T>* = nullptr>
inline var dot_self(const T& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/dot_self.hpp: a column of vars of more than min(50, chunk_size) rows)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::dot_self_by_chunks(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("dot_self", ::nico::chunked_functions::elements_of_an_operand(v));
#endif

  const auto& v_ref = to_ref(v);
  arena_t<T> arena_v(v_ref.size());
  double res_val = 0;
  for (size_t i = 0; i < arena_v.size(); ++i) {
    arena_v.coeffRef(i) = v_ref.coeffRef(i);
    res_val += arena_v.coeffRef(i).val() * arena_v.coeffRef(i).val();
  }
  var res(res_val);
  reverse_pass_callback([res, arena_v]() mutable {
    arena_v.adj() += 2.0 * res.adj() * arena_v.val();
  });

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_self>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_self, false>(
          [](const auto&... nico_a) { return dot_self(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dot_self(nico_a...); }(v));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
        const auto& nico_st = reinterpret_cast<const col_st_t&>(v);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance() || nico_st.nico_waits();
        if (v.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(v.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))) {
          return stan::math::sum(stan::math::square(v));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
        const auto& nico_st = reinterpret_cast<const row_st_t&>(v);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance_row() || nico_st.nico_waits();
        if (v.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(v.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))) {
          return stan::math::sum(stan::math::square(stan::math::to_vector(v)));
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
 * Returns the dot product of a `var_value<Vector>` with itself.
 *
 * @tparam A `var_value<>` whose inner type has one compile time row or column.
 * @param[in] v Vector.
 * @return Dot product of the vector with itself.
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline var dot_self(const T& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut VV1: a var_value of a column or a row, at the overload's top before Stan's body and its named stop:
  ////  functions/dot_self.hpp, its values and adjoints read in place by the helper's operand_of)
  if constexpr (std::is_same<std::decay_t<T>, var_value<Eigen::Matrix<double, -1, 1>>>::value
                || std::is_same<std::decay_t<T>, var_value<Eigen::Matrix<double, 1, -1>>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))) {
      return ::nico::chunked_functions::dot_self_by_chunks(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route takes a var_value: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("dot_self", ::nico::chunked_functions::elements_of_an_operand(v));
#endif

  var res = v.val().dot(v.val());
  reverse_pass_callback(
      [res, v]() mutable { v.adj() += (2.0 * res.adj()) * v.val(); });

  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_self>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_self, false>(
          [](const auto&... nico_a) { return dot_self(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dot_self(nico_a...); }(v));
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
