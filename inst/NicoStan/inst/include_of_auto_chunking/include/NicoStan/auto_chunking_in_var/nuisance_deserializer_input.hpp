#pragma once

#include <cstddef>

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

inline thread_local nuisance_deserializer_input* current_nuisance_input = nullptr;

struct nuisance_deserializer_scope final : nuisance_deserializer_input {

      nuisance_deserializer_scope(const void* data,
                                  std::size_t size,
                                  std::size_t prefix,
                                  const void* object) noexcept
          : nuisance_deserializer_input{data, size, prefix, current_nuisance_input, object, false} {

            current_nuisance_input = this;

      }

      nuisance_deserializer_scope(const void* data,
                                  std::size_t size,
                                  std::size_t prefix) noexcept
          : nuisance_deserializer_scope(data, size, prefix, nullptr) {

      }

      ~nuisance_deserializer_scope() noexcept {

            current_nuisance_input = previous;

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

inline thread_local nuisance_gradient_input* current_nuisance_gradient_input = nullptr;

struct nuisance_gradient_scope final : nuisance_gradient_input {

      nuisance_gradient_scope(const double* values,
                              double* gradient,
                              int prefix) noexcept
          : nuisance_gradient_input{values, gradient, prefix, current_nuisance_gradient_input, false} {

            current_nuisance_gradient_input = this;

      }

      ~nuisance_gradient_scope() noexcept {

            current_nuisance_gradient_input = previous;

      }

      nuisance_gradient_scope(const nuisance_gradient_scope&) = delete;
      nuisance_gradient_scope& operator=(const nuisance_gradient_scope&) = delete;
      nuisance_gradient_scope(nuisance_gradient_scope&&) = delete;
      nuisance_gradient_scope& operator=(nuisance_gradient_scope&&) = delete;

};

}  // namespace chunked_var
}  // namespace nico
