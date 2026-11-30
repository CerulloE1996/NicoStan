#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_RANGE_OF_AN_ARRAY_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_RANGE_OF_AN_ARRAY_HPP

//// A range v[min:max], v[min:] or v[:max] of an array of numbers that the model reads (its own data, or an argument of
//// a function): a view of the array's own numbers, shared by reference, never copied. The view is put on the arena,
//// so it lives as long as anything that reads it, and it is never destroyed, so nothing is freed through it.

#include <stan/math/rev/core/chainablestack.hpp>
#include <stan/math/rev/core/vectors_of_the_chain_workspace.hpp>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

namespace nico {
namespace auto_chunking {

//// (what the engine puts on Stan's arena, on a thread that has no tape yet: a model made on a worker thread
////  reads ranges and indices of integer arrays in its transformed data before the thread's first gradient, and
////  BridgeStan makes the thread's tape at that gradient. Blocks of the thread's own, made once and given back
////  when the thread ends; the engine never makes the tape itself)
struct blocks_of_a_thread_without_a_tape {

      std::vector<char*> blocks;
      std::size_t used = 0;
      std::size_t size = 0;
      ~blocks_of_a_thread_without_a_tape() {

            for (char* block : blocks) ::nico::made_once_per_chain::release(block);

      }

};
inline void* bytes_of_a_thread_without_a_tape(const std::size_t bytes);
//// (Stan's arena while the thread has a tape, else the thread's own blocks above)
inline void* bytes_of_the_arena_or_of_the_thread(const std::size_t bytes) {

      stan::math::ChainableStack::AutodiffStackStorage* const tape = stan::math::ChainableStack::instance_;
      if (__builtin_expect(tape != nullptr, 1)) return tape->memalloc_.alloc(bytes);
      return bytes_of_a_thread_without_a_tape(bytes);

}

//// (operations.hpp: the integers of a multi-index are all within 1, ..., size)
template <typename I>
inline bool integers_are_within(const I& ns,
                                const long size);

template <typename S>
class range_of_an_array : public std::vector<S> {

public:

      range_of_an_array(const S* first,
                        const std::size_t n) noexcept {

            this->_M_impl._M_start = const_cast<S*>(first);
            this->_M_impl._M_finish = const_cast<S*>(first) + n;
            this->_M_impl._M_end_of_storage = const_cast<S*>(first) + n;

      }

};

template <typename S>
inline const std::vector<S>& view_of_a_range_of_an_array(const std::vector<S>& v,
                                                         const std::size_t first,
                                                         const std::size_t n) {

      void* view = bytes_of_the_arena_or_of_the_thread(sizeof(range_of_an_array<S>));
      return *new (view) range_of_an_array<S>(v.data() + first, n);

}

//// (n integers and the view of them, in storage made once: the numbers of the evaluation while one runs, taken
////  from their start again by each evaluation, else Stan's arena; defined in operations.hpp)
inline int* integers_in_storage_made_once(const std::size_t n,
                                          void*& place_of_the_view);

//// An array of integers the model reads at a range or at an index when the array is not its own data (a local
//// array, a temporary): Stan makes a new array of the integers read. Here they are filled into storage made
//// once and a view of them is given by reference, so no array is made; fill(i) gives the integer at place i,
//// with Stan's own checks, in Stan's order.
template <typename Fill>
inline const std::vector<int>& view_of_integers_filled_in(const std::size_t n,
                                                          const Fill& fill) {

      void* view = nullptr;
      int* const integers = integers_in_storage_made_once(n, view);
      for (std::size_t i = 0; i < n; i++) integers[i] = fill(i);
      return *new (view) range_of_an_array<int>(integers, n);

}

//// (doubles of storage made once: the numbers of the evaluation while one runs, else Stan's arena; defined in
////  operations.hpp)
inline double* numbers_in_storage_made_once(const long n);

//// An array of arrays of integers that the model reads at an index (v[idx], v the model's own or an argument,
//// not written while the result is read): Stan makes a new array and copies every array chosen into it. Here
//// n views of the chosen arrays' own integers are placed side by side in storage made once, and a view of those
//// is given by reference: no array is made and no integer is copied; chosen(i) gives the array at place i,
//// with Stan's own check, in Stan's order.
template <typename Chosen>
inline const std::vector<std::vector<int>>& view_of_arrays_of_integers_chosen(const std::size_t n,
                                                                              const Chosen& chosen) {

      static_assert(sizeof(range_of_an_array<int>) == 3 * sizeof(double)
                        && sizeof(range_of_an_array<int>) == sizeof(std::vector<int>),
                    "a view of an array is the three pointers of an array");
      double* const numbers = numbers_in_storage_made_once(4 + 3 * static_cast<long>(n));
      range_of_an_array<int>* const views = reinterpret_cast<range_of_an_array<int>*>(numbers + 4);
      for (std::size_t i = 0; i < n; i++) {
            const std::vector<int>& array = chosen(i);
            new (views + i) range_of_an_array<int>(array.data(), array.size());
      }
      return *new (numbers) range_of_an_array<std::vector<int>>(
          reinterpret_cast<const std::vector<int>*>(views), n);

}

}  // namespace auto_chunking
}  // namespace nico

#endif
