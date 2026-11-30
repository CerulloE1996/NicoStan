#ifndef STAN_MATH_PRIM_FUN_RANK_HPP
#define STAN_MATH_PRIM_FUN_RANK_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <type_traits>
#include <vector>
#endif

namespace stan {
namespace math {

/**
 * Return the number of components of v less than v[s].
 *
 * @tparam C container type
 * @param[in] v input vector
 * @param[in] s position in vector
 * @return number of components of v less than v[s].
 * @throw std::out_of_range if s is out of range.
 */
template <typename C, require_container_t<C>* = nullptr>
inline int rank(const C& v, int s) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> int {
#endif
  check_range("rank", "v", v.size(), s);
  --s;  // adjust for indexing by one
//// (cut WB7: the count loop of our own writing, not Stan's own body (A1); kept, never compiled)
#if 0
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()) {
    scalar_seq_view<C> v_seq(v);
    const size_t N = static_cast<size_t>(v.size());
    const auto pivot = value_of(v_seq[static_cast<size_t>(s)]);
    int count = 0;
    for (size_t i = 0; i < N; i++) {
      if (value_of(v_seq[i]) < pivot) {
        ++count;
      }
    }
    return count;
  }
#endif
  return apply_vector_unary<C>::reduce(v, [s](const auto& vec) {
    const auto& vec_ref = to_ref(vec);

    return (vec_ref.array() < vec_ref.coeff(s)).template cast<int>().sum();
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v), decltype(s)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rank>(v, s)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rank, false>(
          [](const auto&... nico_a) { return rank(nico_a...); }, v, s);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v), decltype(s)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rank(nico_a...); }(v, s));
    } else {
      using d_t = std::decay_t<C>;
      using v_t = value_type_t<d_t>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, 1, -1>>::value) {
        const bool v_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(v).nico_holds_an_operation();
        if (v.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (v_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) && ::nico::auto_chunking::buffer_can_wait(v.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))))) {
          return rank(to_vector(v), s);
        }
      } else if constexpr (std::is_same<d_t, std::vector<v_t>>::value) {
        if (v.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(v)
                || ::nico::auto_chunking::is_a_nuisance_array(v))) {
          return rank(to_vector(v), s);
        }
      }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(v)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rank", ::nico::chunked_functions::elements_of_an_operand(v));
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
