#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// NicoSIMD's nico_ functions of one operand handed to auto-chunking (NicoSIMD's NICO_AUTO_CHUNKING_FIRST): a column
//// of vars whose rows are cut becomes the operation of the function's name, run chunk by chunk on NicoSIMD's own
//// kernels; any other column runs the function whole on the same kernels, as its var overload does (its values,
//// result vars with no chain of their own, one reverse pass of its derivative).
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/every_call.hpp>

namespace nico {
namespace chunked_var {

//// (a fused NicoSIMD function whose Stan function auto-chunking takes: the rows cut in chunks and operands that
//// auto-chunking takes for that Stan function, so the call goes through it; otherwise NicoSIMD's own kernels)
template <typename R, call name, typename... P>
inline bool fused_call_is_handed_over(const P&... p) {
      if constexpr (every_call_may_be_taken<R, const P&...>::value) {
            return every_call_runs_in_chunks() && every_call_is_taken<plain_result_of_every_call_t<R>, name>(p...);
      } else {
            return false;
      }
}

template <typename K>
struct call_of_the_kernel;
#define NICO_CALL_OF_THE_KERNEL(name)                                                                             \
      template <>                                                                                               \
      struct call_of_the_kernel<kernel_##name> {                                                                \
            static constexpr call value = call::of_##name;                                                      \
      };
NICO_FUNCTIONS_OF_NICOSIMD_OF_ONE_OPERAND(NICO_CALL_OF_THE_KERNEL)
#undef NICO_CALL_OF_THE_KERNEL

//// (the function whole on kernel K: x's values, then K's values; dy of the results and dx = dy f'(x) in the reverse
//// pass, the four in one block of the arena)
template <typename K, typename X>
inline Eigen::Matrix<stan::math::var, -1, 1> whole_on_the_kernel(const X& x) {

      const int n = static_cast<int>(x.size());
      stan::arena_t<Eigen::Matrix<stan::math::var, -1, 1>> operand(x);
      double* numbers = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(4 * static_cast<long>(n));
      for (int i = 0; i < n; i++) numbers[i] = operand.coeff(i).val();
      K::value(numbers, numbers + n, n);
      stan::arena_t<Eigen::Matrix<stan::math::var, -1, 1>> result(n);
      for (int i = 0; i < n; i++) result.coeffRef(i) = stan::math::var(new stan::math::vari(numbers[n + i], false));
      stan::math::reverse_pass_callback([operand, result, numbers, n]() mutable {

            double* dy = numbers + 2 * n;
            double* dx = numbers + 3 * n;
            for (int i = 0; i < n; i++) dy[i] = result.coeff(i).adj();
            K::derivative(numbers, numbers + n, dy, dx, n);
            for (int i = 0; i < n; i++) operand.coeffRef(i).adj() += dx[i];

      });
      return Eigen::Matrix<stan::math::var, -1, 1>(result);

}

template <typename K, typename T>
struct kernel_hook {

      static constexpr bool takes_over
          = every_call_is_a_var_eigen<std::decay_t<T>>::value && std::decay_t<T>::ColsAtCompileTime == 1;
      template <typename X>
      static Eigen::Matrix<stan::math::var, -1, 1> apply(const X& x) {

            using Plain = Eigen::Matrix<stan::math::var, -1, 1>;
            constexpr call name = call_of_the_kernel<K>::value;
            if (every_call_is_taken<Plain, name>(x)) {
                  return every_call_taken<Plain, name, false>(
                      [](const auto& a) { return whole_on_the_kernel<K>(a); }, x);
            }
            return whole_on_the_kernel<K>(x);

      }

};

template <typename M, typename V>
inline bool sum_over_rows_is_taken(const M& rows,
                                   const V& ragged);

template <typename M, typename V>
inline stan::math::var sum_over_rows_taken(const a_sum_over_rows& sum,
                                           const M& rows,
                                           const V& ragged);

template <typename M1, typename M2, typename V>
inline bool sum_over_rows_is_taken(const M1& rows1,
                                   const M2& rows2,
                                   const V& ragged);

template <typename M1, typename M2, typename V>
inline stan::math::var sum_over_rows_taken(const a_sum_over_rows& sum,
                                           const M1& rows1,
                                           const M2& rows2,
                                           const V& ragged);

template <typename M>
inline bool nico_log_sum_exp_2d_is_taken(const M& m);

template <typename M>
inline Eigen::Matrix<stan::math::var, -1, 1> nico_log_sum_exp_2d_taken(const M& m);

inline long evaluation_number();

}  // namespace chunked_var
}  // namespace nico
