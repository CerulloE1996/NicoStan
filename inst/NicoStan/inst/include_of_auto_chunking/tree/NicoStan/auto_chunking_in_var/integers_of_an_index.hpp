#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_INTEGERS_OF_AN_INDEX_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_INTEGERS_OF_AN_INDEX_HPP

//// The integers of Stan's index_multi (v[idx]) when auto-chunking is on: a view of the model's own index (data, shared
//// by reference, never copied), or the integers of the vector Stan makes in the call, filled into storage made
//// once. An index that is a
//// local of a function (on the stack of the thread, gone when it returns) is read where it is for the call; whatever
//// holds it past the call copies it into its own storage, made once.

#include <pthread.h>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace nico {
namespace auto_chunking {

////
//// ---- The stack of the thread, found once --------------------------------------------------------------------------
////
struct stack_of_the_thread {

      const char* low = nullptr;
      const char* high = nullptr;
      stack_of_the_thread() {

            pthread_attr_t attributes;
            if (pthread_getattr_np(pthread_self(), &attributes) != 0) return;
            void* address = nullptr;
            std::size_t size = 0;
            if (pthread_attr_getstack(&attributes, &address, &size) == 0) {
                  low = static_cast<const char*>(address);
                  high = low + size;
            }
            pthread_attr_destroy(&attributes);

      }

};
//// (a stack not found: every index is kept as a copy)
inline bool is_on_the_stack(const void* p);

////
//// ---- The integers -------------------------------------------------------------------------------------------------
////
//// (n integers in storage made once, and the place of a view of them: defined in operations.hpp)
inline int* integers_in_storage_made_once(const std::size_t n,
                                          void*& place_of_the_view);

class integers_of_an_index {

      const int* data_ = nullptr;
      std::size_t size_ = 0;
      bool views_ = false;
      bool keeps_ = false;
      //// (the integers of a vector that does not outlive the call, filled into storage made once: no array is
      ////  made or kept here, and a copy of the index reads the same integers)
      template <typename V>
      static const int* filled_in(const V& ns) {

            void* unused = nullptr;
            int* const integers = integers_in_storage_made_once(ns.size(), unused);
            for (std::size_t i = 0; i < ns.size(); i++) integers[i] = static_cast<int>(ns[i]);
            return integers;

      }

public:

      explicit integers_of_an_index(const std::vector<int>& ns)
          : data_(ns.data()), size_(ns.size()), views_(!is_on_the_stack(&ns)) {}
      explicit integers_of_an_index(std::vector<int>&& ns)
          : data_(filled_in(ns)), size_(ns.size()), keeps_(true) {}
      template <typename T,
                typename = std::enable_if_t<std::is_integral<T>::value && !std::is_same<T, int>::value>>
      explicit integers_of_an_index(const std::vector<T>& ns)
          : data_(filled_in(ns)), size_(ns.size()), keeps_(true) {}
      std::size_t size() const noexcept {

            return size_;

      }
      const int& operator[](const std::size_t i) const noexcept {

            return data_[i];

      }
      const int* data() const noexcept {

            return data_;

      }
      const int* begin() const noexcept {

            return data_;

      }
      const int* end() const noexcept {

            return data_ + size_;

      }
      //// (a view of the model's own index: its integers outlive the evaluation)
      bool views() const noexcept {

            return views_;

      }
      //// (the integers of the vector Stan handed over, in storage made once)
      bool keeps() const noexcept {

            return keeps_;

      }
};

}  // namespace auto_chunking
}  // namespace nico

#endif
