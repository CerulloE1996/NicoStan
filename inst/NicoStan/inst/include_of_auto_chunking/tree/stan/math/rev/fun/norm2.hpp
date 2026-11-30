#ifndef STAN_MATH_REV_FUN_NORM2_HPP
#define STAN_MATH_REV_FUN_NORM2_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/norm2_declared.hpp>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/norm2.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#endif

namespace stan {
namespace math {

/**
 * Returns the L2 norm of a vector of var.
 *
 * @tparam T type of the vector (must have one compile-time dimension equal to
 * 1)
 * @param[in] v Vector.
 * @return L2 norm of v.
 */
template <typename T, require_eigen_vector_vt<is_var, T>* = nullptr>
inline var norm2(const T& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/norm2.hpp (agent 055, 25 Nov): a column of vars the engine lets a
  ////  function read by chunks, or a row of vars the engine does not hold, of more than min(50, chunk_size) rows; a
  ////  vector the engine holds for another operation goes on to the engine's route below)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::norm2_by_chunks(v);
    }
  } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    //// (cut RW1: since OP1 a held row is read where it is held, so the row takes the column's test; the test before
    ////  took a plain row only, none of nico_holds_an_operation, nico_is_a_nuisance_row and nico_waits of its storage)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::norm2_by_chunks(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

  //// (NicoStan: a vector of vars bigger than min(50, chunk_size) runs as sqrt(dot_self(v)) below, each chunked in its
  ////  own file; the old fixed 32-element block with its whole arena copy of v is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov; one bigger than
  ////  that which no route takes stops naming the call, never Stan's whole-size body during sampling, rules B03 / G04)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 055, 25 Nov: the recipe's stop replaces the throw that was here, kept as a comment)
  //// if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))) {
  ////   throw std::domain_error(
  ////       "auto-chunking: norm2 of a vector of vars bigger than min(50, chunk_size) that no route takes cannot run by "
  ////       "chunks yet");
  //// }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("norm2", static_cast<long>(v.size()));
#endif
  arena_t<T> arena_v = v;
  var res = norm2(arena_v.val());
  reverse_pass_callback([res, arena_v]() mutable {
    arena_v.adj().array() += res.adj() * (arena_v.val().array() / res.val());
  });
  return res;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_norm2>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_norm2, false>(
          [](const auto&... nico_a) { return norm2(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return norm2(nico_a...); }(v));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        bool nico_held = false;
        if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
          using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
          const auto& st = reinterpret_cast<const row_st_t&>(v);
          nico_held = st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
        } else {
          using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
          const auto& st = reinterpret_cast<const col_st_t&>(v);
          nico_held = st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
        }
        if (v.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(v.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))) {
          if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            return stan::math::sqrt(stan::math::dot_self(stan::math::to_vector(v)));
          } else {
            return stan::math::sqrt(stan::math::dot_self(v));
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

/**
 * Returns the L2 norm of a `var_value<Vector>`.
 *
 * @tparam A `var_value<>` whose inner type has one compile-time row or column.
 * @param[in] v Vector.
 * @return L2 norm of v.
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline var norm2(const T& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> stan::math::var {
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value vector bigger than min(50, chunk_size): Stan's own norm2, its squares summed and its adjoints added
  ////  chunk by chunk at the calculator's chunk size (for_each_chunk, chunk_size_of), in place in the var_value's own
  ////  values and adjoints, nothing made; the old fixed width of 32 elements is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size()))) {
    const long n = static_cast<long>(v.size());
    const double* vp = v.val().data();
    double sum_of_squares = 0.0;
    ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
      sum_of_squares += Eigen::Map<const Eigen::Array<double, -1, 1>>(vp + b, len).square().sum();
    });
    return make_callback_vari(std::sqrt(sum_of_squares), [v, n](const auto& res) mutable {
      const double scale = res.adj() / res.val();
      const double* xv = v.val().data();
      double* xa = v.adj().data();
      ::nico::auto_chunking::for_each_chunk(n, [&](const long b, const long len) {
        Eigen::Map<Eigen::Array<double, -1, 1>>(xa + b, len)
            += scale * Eigen::Map<const Eigen::Array<double, -1, 1>>(xv + b, len);
      });
    });
  }
#endif
  return make_callback_vari(norm2(v.val()), [v](const auto& res) mutable {
    v.adj().array() += res.adj() * (v.val().array() / res.val());
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_norm2>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_norm2, false>(
          [](const auto&... nico_a) { return norm2(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return norm2(nico_a...); }(v));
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
