#ifndef STAN_MATH_REV_FUN_SUM_HPP
#define STAN_MATH_REV_FUN_SUM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/sum_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <stan/math/rev/fun/to_arena.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/sum.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the sum of the entries of the specified vector.
 *
 * @param m Vector.
 * @return Sum of vector entries.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline stan::math::var sum(T&& x);
#endif
template <typename Alloc>
inline var sum(const std::vector<var, Alloc>& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (withdrawn 25 Nov: sum is owned by Autochunking #3, which writes its chunked route; this chat's route
  ////  functions/sum.hpp is kept, not included, and its call kept only as a comment)
  // if constexpr (std::is_same<std::decay_t<Alloc>, std::allocator<stan::math::var>>::value) {
  //   if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
  //       && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
  //     return ::nico::chunked_functions::sum_by_chunks(m);
  //   }
  // }
  //// (restored by agent 088, 25 Nov, for #3's row rev/fun/sum: a std::vector of vars of more than min(50, chunk_size)
  ////  rows, read by chunks: Stan's own sum chunk by chunk, functions/sum.hpp)
  if constexpr (std::is_same<std::decay_t<Alloc>, std::allocator<stan::math::var>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::sum_by_chunks(m);
    }
  } else {
    //// (a std::vector of vars in any other storage, e.g. Stan's accumulator's buffer of 128 vars in the workspace
    ////  made once (accumulator::check_size, storage_from_the_workspace): vars already on the tape, never held by the
    ////  engine, so read by the chunks as any plain column of vars: the same chunked sum)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      return ::nico::chunked_functions::sum_by_chunks(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sum", static_cast<long>(m.size()));
#endif

  if (unlikely(m.empty())) {
    return 0.0;
  } else {
    //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov; the file
    ////  before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov. No fallback, his rules
    ////  B03 / G04: a vector that reaches Stan's own body bigger than min(50, chunk_size) stops with the error naming
    ////  it, until the chunked route of its owner, Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
    ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
        "auto-chunking: sum of a std::vector of vars no route takes, bigger than min(50, chunk_size), cannot run by "
        "chunks yet", static_cast<long>(m.size()));
#endif
    auto arena_m = to_arena(as_array_or_scalar(m));
    return make_callback_var(arena_m.val().sum(), [arena_m](auto& vi) mutable {
      arena_m.adj() += vi.adj();
    });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (std::is_same<std::decay_t<Alloc>, std::allocator<stan::math::var>>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sum>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sum, false>(
          [](const auto&... nico_a) { return sum(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sum(nico_a...); }(m));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the sum of the coefficients of the specified
 * matrix.
 *
 * @tparam T type of the matrix of vector. Can be either a var matrix or
 *  matrix of vars.
 * @param x Specified var_value containing a matrix or vector.
 * @return Sum of coefficients of matrix.
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline var sum(T&& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (inside a chunk, a Map of vars of more than min(48, chunk_size - 1) elements: Stan's own sum, the engine's
  ////  sum_by_chunks (functions/sum.hpp), its value the sum of the values and its reverse each element's adjoint +=
  ////  the result's; the vars' nodes kept in the store of the evaluation, never the arena copy arena_t x_arena below)
  if constexpr (stan::is_eigen_col_vector<std::decay_t<T>>::value
                && is_var<value_type_t<std::decay_t<T>>>::value
                && std::is_base_of<Eigen::MapBase<std::decay_t<T>, Eigen::ReadOnlyAccessors>, std::decay_t<T>>::value) {
    if (::nico::auto_chunking::inside_a_chunk()
        && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size()))) {
      return ::nico::chunked_functions::sum_by_chunks(x);
    }
  }
  //// (withdrawn 25 Nov: sum is owned by Autochunking #3, which writes its chunked route; this chat's route
  ////  functions/sum.hpp is kept, not included, and its call kept only as a comment)
  // if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
  //   if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
  //       && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
  //     return ::nico::chunked_functions::sum_by_chunks(x);
  //   }
  // }
  //// (restored by agent 088, 25 Nov, for #3's row rev/fun/sum: a plain column of vars of more than min(50, chunk_size)
  ////  rows, read by chunks: Stan's own sum chunk by chunk, functions/sum.hpp)
  //// (cut RS1: a row of vars too, read through OP1's held-row tests)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::sum_by_chunks(x);
    }
  }
  //// (agent 088, 25 Nov: a var_value of a plain matrix or vector: its own values and adjoints chunk by chunk,
  ////  functions/sum.hpp)
  if constexpr (is_var_matrix<std::decay_t<T>>::value) {
    if constexpr (std::is_same<std::decay_t<T>, var_value<plain_type_t<value_type_t<std::decay_t<T>>>>>::value) {
      if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
        return ::nico::chunked_functions::sum_of_a_var_matrix_by_chunks(x);
      }
    }
  }
  //// (a matrix of vars the engine holds in columns or rows (a gp covariance's result, ...): read through the held reader
  ////  and summed chunk by chunk, functions/sum.hpp, never made whole by every_call below)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    stan::math::var nico_sum_of_a_held_matrix;
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
      if (::nico::chunked_functions::sum_of_a_held_matrix_by_chunks(x, nico_sum_of_a_held_matrix)) {
        return nico_sum_of_a_held_matrix;
      }
      const auto& storage_of_x = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
      if (!storage_of_x.nico_in_columns() && !storage_of_x.nico_in_rows()) {
        return ::nico::chunked_functions::sum_by_chunks(Eigen::Map<const Eigen::Matrix<stan::math::var, -1, 1>>(x.data(), x.size()));
      }
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sum", static_cast<long>(x.size()));
#endif

  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov; the file
  ////  before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov. No fallback, his rules
  ////  B03 / G04: what reaches Stan's own body bigger than min(50, chunk_size) stops with the error naming it, until
  ////  the chunked route of its owner, Autochunking #3, takes it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: sum of a matrix of vars or var_value matrix no route takes, bigger than min(50, chunk_size), "
      "cannot run by chunks yet", static_cast<long>(x.size()));
#endif
  arena_t<T> x_arena(std::forward<T>(x));
  return make_callback_var(sum(x_arena.val()), [x_arena](auto& vi) mutable {
    x_arena.adj().array() += vi.adj();
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sum>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sum, false>(
          [](const auto&... nico_a) { return sum(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sum(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
        const auto& nico_st = reinterpret_cast<const row_st_t&>(x);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance_row() || nico_st.nico_waits();
        if (x.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return stan::math::sum(stan::math::to_vector(x));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(x);
        if (x.rows() > 0 && x.cols() > 0 && st.nico_in_columns()
            && ::nico::auto_chunking::buffer_can_wait(x.rows())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.rows()))) {
          stan::math::var total(0.0);
          for (Eigen::Index j = 0; j < x.cols(); j++) {
            total += stan::math::sum(stan::math::col(x, static_cast<int>(j + 1)));
          }
          return total;
        } else if (x.rows() > 0 && x.cols() > 0 && st.nico_in_rows()
                   && ::nico::auto_chunking::buffer_can_wait(x.cols())
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.cols()))) {
          stan::math::var total(0.0);
          for (Eigen::Index i = 0; i < x.rows(); i++) {
            total += stan::math::sum(stan::math::to_vector(stan::math::row(x, static_cast<int>(i + 1))));
          }
          return total;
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
