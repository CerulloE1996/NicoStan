#pragma once

#include <cstddef>

#ifdef NICOSTAN_AUTO_CHUNKING
namespace nico {
namespace auto_chunking {
inline bool more_than_one_chunk();
}  // namespace auto_chunking
}  // namespace nico
#endif

namespace nico {
namespace chunked_var {

struct nuisance_deserializer_input {

      const void* main_data;
      std::size_t main_size;
      std::size_t nuisance_size;
      nuisance_deserializer_input* previous;
      const void* main_object;
      bool claimed;

};

//// (the chain's current nuisance input, kept in the chain's workspace made once; defined in
////  stan/math/rev/core/chainablestack.hpp)
inline nuisance_deserializer_input*& current_nuisance_input_of_this_chain();

struct nuisance_deserializer_scope final : nuisance_deserializer_input {

      nuisance_deserializer_scope(const void* data,
                                  std::size_t size,
                                  std::size_t prefix,
                                  const void* object) noexcept
          : nuisance_deserializer_input{data, size, prefix, current_nuisance_input_of_this_chain(), object, false} {

            current_nuisance_input_of_this_chain() = this;

      }

      nuisance_deserializer_scope(const void* data,
                                  std::size_t size,
                                  std::size_t prefix) noexcept
          : nuisance_deserializer_scope(data, size, prefix, nullptr) {

      }

      ~nuisance_deserializer_scope() noexcept {

            current_nuisance_input_of_this_chain() = previous;

      }

      nuisance_deserializer_scope(const nuisance_deserializer_scope&) = delete;
      nuisance_deserializer_scope& operator=(const nuisance_deserializer_scope&) = delete;
      nuisance_deserializer_scope(nuisance_deserializer_scope&&) = delete;
      nuisance_deserializer_scope& operator=(nuisance_deserializer_scope&&) = delete;

};

struct nuisance_gradient_input {

      const double* values;
      double* gradient;
      int nuisance_size;
      nuisance_gradient_input* previous;
      bool consumed;

};

//// (the chain's current nuisance gradient input, kept in the chain's workspace made once; defined in
////  stan/math/rev/core/chainablestack.hpp)
inline nuisance_gradient_input*& current_nuisance_gradient_input_of_this_chain();

struct nuisance_gradient_scope final : nuisance_gradient_input {

      nuisance_gradient_scope(const double* values,
                              double* gradient,
                              int prefix) noexcept
          : nuisance_gradient_input{values, gradient, prefix, current_nuisance_gradient_input_of_this_chain(), false} {

#ifdef NICOSTAN_AUTO_CHUNKING
            if (!::nico::auto_chunking::more_than_one_chunk()) {
                  nuisance_size = 0;
                  consumed = true;
            }
#endif
            current_nuisance_gradient_input_of_this_chain() = this;

      }

      ~nuisance_gradient_scope() noexcept {

            current_nuisance_gradient_input_of_this_chain() = previous;

      }

      nuisance_gradient_scope(const nuisance_gradient_scope&) = delete;
      nuisance_gradient_scope& operator=(const nuisance_gradient_scope&) = delete;
      nuisance_gradient_scope(nuisance_gradient_scope&&) = delete;
      nuisance_gradient_scope& operator=(nuisance_gradient_scope&&) = delete;

};

}  // namespace chunked_var
}  // namespace nico
