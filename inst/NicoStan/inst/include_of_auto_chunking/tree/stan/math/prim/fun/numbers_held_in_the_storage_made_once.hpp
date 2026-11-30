#ifndef STAN_MATH_PRIM_FUN_NUMBERS_HELD_IN_THE_STORAGE_MADE_ONCE_HPP
#define STAN_MATH_PRIM_FUN_NUMBERS_HELD_IN_THE_STORAGE_MADE_ONCE_HPP

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/Eigen.hpp>
#include <cstddef>
#include <type_traits>

//// (the engine's size test and its storage made once, defined with the engine)
namespace nico {
namespace auto_chunking {
inline bool bigger_than_min_of_50_and_chunk_size(const long elements);
inline bool buffers_go_on_the_arena();
inline double* numbers_in_storage_made_once(const long n);
inline int* integers_in_storage_made_once(const std::size_t n,
                                          void*& place_of_the_view);
}  // namespace auto_chunking
}  // namespace nico

namespace stan {
namespace math {
namespace internal {

//// (true when a container of this many elements is held: bigger than min(50, chunk_size) elements, during an
////  evaluation)
inline bool elements_are_held(const Eigen::Index elements) {
  return ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(elements))
         && ::nico::auto_chunking::buffers_go_on_the_arena();
}

//// (the same for numbers of a scalar type: double numbers only)
template <typename Scalar>
inline bool numbers_are_held(const Eigen::Index elements) {
  if constexpr (std::is_same<Scalar, double>::value) {
    return elements_are_held(elements);
  } else {
    return false;
  }
}

//// (the numbers of a container of rows x cols: a block of the storage made once when held, else its own storage)
template <typename M>
inline typename M::Scalar* place_of_held_numbers(M& own,
                                                 const bool held,
                                                 const Eigen::Index rows,
                                                 const Eigen::Index cols) {
  if constexpr (std::is_same<typename M::Scalar, double>::value) {
    if (held) {
      return ::nico::auto_chunking::numbers_in_storage_made_once(static_cast<long>(rows * cols));
    }
  }
  own.resize(rows, cols);
  return own.data();
}

//// (the integers of a vector of n: a block of the storage made once when held, else its own storage)
template <typename M>
inline int* place_of_held_integers(M& own,
                                   const bool held,
                                   const Eigen::Index n) {
  static_assert(std::is_same<typename M::Scalar, int>::value, "a vector of int");
  if (held) {
    void* place_of_the_view = nullptr;
    return ::nico::auto_chunking::integers_in_storage_made_once(static_cast<std::size_t>(n), place_of_the_view);
  }
  own.resize(n);
  return own.data();
}

}  // namespace internal
}  // namespace math
}  // namespace stan
#endif

#endif
