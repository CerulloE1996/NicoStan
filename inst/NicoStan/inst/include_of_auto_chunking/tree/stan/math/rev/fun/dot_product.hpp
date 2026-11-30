#ifndef STAN_MATH_REV_FUN_DOT_PRODUCT_HPP
#define STAN_MATH_REV_FUN_DOT_PRODUCT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <stan/math/rev/fun/to_arena.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_4_of_autochunking_2.hpp>
#endif
#include <type_traits>
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the dot product.
 *
 * @tparam T1 type of elements in the first vector
 * @tparam T2 type of elements in the second vector
 *
 * @param[in] v1 First vector.
 * @param[in] v2 Second vector.
 * @return Dot product of the vectors.
 * @throw std::domain_error if sizes of v1 and v2 do not match.
 */
template <typename T1, typename T2, require_all_vector_t<T1, T2>* = nullptr,
          require_not_complex_t<return_type_t<T1, T2>>* = nullptr,
          require_all_not_std_vector_t<T1, T2>* = nullptr,
          require_any_st_var<T1, T2>* = nullptr>
inline var dot_product(const T1& v1, const T2& v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/dot_product.hpp: two columns, of numbers or of vars, at least one of
  ////  vars, of more than min(50, chunk_size) rows)
  //// (cut DP1: stanc's data column, Eigen::Map<Eigen::Matrix<double, -1, 1>>, read in place as a plain one)
  if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, 1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                 //// (cut PT1b: the const column Map a numbers matrix's column is read as, columns_dot_product)
                 || std::is_same<std::decay_t<T1>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
                 //// (cut RW4: a row of vars or of numbers too, read through OP1's held-row tests)
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, 1, -1>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, 1, -1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v1.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v1)
        && ::nico::chunked_functions::rows_are_read_by_chunks(v2)) {
      return ::nico::chunked_functions::dot_product_by_chunks(v1, v2);
    }
  }
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("dot_product", ::nico::chunked_functions::elements_of_an_operand(v1));
#endif

  check_matching_sizes("dot_product", "v1", v1, "v2", v2);

  if (v1.size() == 0) {
    return 0.0;
  }

  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> v1_arena = v1;
    arena_t<promote_scalar_t<var, T2>> v2_arena = v2;
    return make_callback_var(
        v1_arena.val().dot(v2_arena.val()),
        [v1_arena, v2_arena](const auto& vi) mutable {
          const auto res_adj = vi.adj();
          for (Eigen::Index i = 0; i < v1_arena.size(); ++i) {
            v1_arena.adj().coeffRef(i) += res_adj * v2_arena.val().coeff(i);
            v2_arena.adj().coeffRef(i) += res_adj * v1_arena.val().coeff(i);
          }
        });
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T2>> v2_arena = v2;
    arena_t<promote_scalar_t<double, T1>> v1_val_arena = value_of(v1);
    return make_callback_var(v1_val_arena.dot(v2_arena.val()),
                             [v1_val_arena, v2_arena](const auto& vi) mutable {
                               v2_arena.adj().array()
                                   += vi.adj() * v1_val_arena.array();
                             });
  } else {
    arena_t<promote_scalar_t<var, T1>> v1_arena = v1;
    arena_t<promote_scalar_t<double, T2>> v2_val_arena = value_of(v2);
    return make_callback_var(v1_arena.val().dot(v2_val_arena),
                             [v1_arena, v2_val_arena](const auto& vi) mutable {
                               v1_arena.adj().array()
                                   += vi.adj() * v2_val_arena.array();
                             });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product, false>(
          [](const auto&... nico_a) { return dot_product(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dot_product(nico_a...); }(v1, v2));
    } else {
      constexpr bool t1_vcol = std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value;
      constexpr bool t1_vrow = std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
      //// (cut DP1: stanc's data vectors, Eigen::Map of the plain double types, as the plain ones)
      constexpr bool t1_dvec = std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, 1>>::value
                               || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, 1, -1>>::value
                               || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                               || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                               || std::is_same<std::decay_t<T1>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value;
      constexpr bool t2_vcol = std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value;
      constexpr bool t2_vrow = std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value;
      constexpr bool t2_dvec = std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                               || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, 1, -1>>::value
                               || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                               || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                               || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value;
      if constexpr ((t1_vcol || t1_vrow || t1_dvec) && (t2_vcol || t2_vrow || t2_dvec)) {
        auto is_vec_held = [](const auto& vec) -> bool {
          using V = std::decay_t<decltype(vec)>;
          if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const col_st_t&>(vec);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const row_st_t&>(vec);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else {
            return false;
          }
        };
        if (v1.size() == v2.size() && v1.size() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v1.size())) || is_vec_held(v1) || is_vec_held(v2))
            && ::nico::auto_chunking::buffer_can_wait(v1.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v1.size()))) {
          //// (cut DP1: a column by reference, never a copy of its R elements made during sampling; a row of numbers, or
          ////  stanc's data Map of one, as a column Map of its .data(), contiguous)
          auto as_col = [](const auto& vec) -> decltype(auto) {
            using V = std::decay_t<decltype(vec)>;
            if constexpr (std::is_same<V, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
              return stan::math::to_vector(vec);
            } else if constexpr (std::is_same<V, Eigen::Matrix<double, 1, -1>>::value
                                 || std::is_same<V, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(vec.data(), vec.size());
            } else {
              return (vec);
            }
          };
          return stan::math::sum(stan::math::elt_multiply(as_col(v1), as_col(v2)));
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
