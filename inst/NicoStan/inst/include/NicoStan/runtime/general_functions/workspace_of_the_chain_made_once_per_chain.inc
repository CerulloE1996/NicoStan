#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_MADE_ONCE_PER_CHAIN_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_MADE_ONCE_PER_CHAIN_HPP

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

//// -------------------------------------------------------------------------------------
//// The state the engine and its kernels keep for one chain: one workspace, made once with the chain's own autodiff
//// storage (stan::math's AutodiffStackStorage, one for each chain, made before the chain's sampling starts), reused
//// by every gradient of the chain and freed with that storage. Its flags and pointers are kept by name; every object
//// kept from one gradient to the next is made the first time the chain asks for it and kept in one of its places.
//// The engine and its kernels declare no per-thread variable of their own.

namespace nico {
namespace auto_chunking {
struct fast_kept_read_slot;
struct state_of_the_thread;
}  // namespace auto_chunking
namespace chunked_var {
struct nuisance_deserializer_input;
struct nuisance_gradient_input;
}  // namespace chunked_var
}  // namespace nico

namespace stan {
namespace math {
namespace internal {
struct nicostan_nuisance_block_t;
}  // namespace internal
}  // namespace math
}  // namespace stan

namespace nico {
namespace made_once_per_chain {

//// -------------------------------------------------------------------------------------
//// The places for the objects one chain keeps: each place is given to one object kind (one declaration in the
//// code) the first time any chain asks for it, so a chain holds at most this many objects
constexpr std::size_t most_objects_of_a_chain = 1024;

struct state_of_a_chain {

      //// (the engine's flags and pointers, read on its hottest paths, by name)
      const ::nico::auto_chunking::fast_kept_read_slot* fast_kept_reads = nullptr;
      std::uint8_t c09_chunk_active = 0;
      std::uint8_t c09_chunk_escaped = 0;
      std::uintptr_t c09_stack_anchor = 0;
      std::uint8_t scalar_vec_loop_armed = 0;
      bool closing_has_adjoints_now = false;
      ::nico::auto_chunking::state_of_the_thread* state_of_the_engine = nullptr;
      void (*free_the_state_of_the_engine)(void*) = nullptr;
      void* block_of_the_state_of_the_engine = nullptr;
      ::nico::chunked_var::nuisance_deserializer_input* current_nuisance_input = nullptr;
      ::nico::chunked_var::nuisance_gradient_input* current_nuisance_gradient_input = nullptr;
      ::stan::math::internal::nicostan_nuisance_block_t* nicostan_nuisance_block = nullptr;
      std::vector<std::pair<int, double>>* nicostan_nuisance_derivatives_of_the_chunk = nullptr;

      //// (every object kept from one gradient to the next: its place, and how it is freed)
      void* objects[most_objects_of_a_chain] = {};
      void (*free_an_object[most_objects_of_a_chain])(void*) = {};

      state_of_a_chain() = default;
      state_of_a_chain(const state_of_a_chain&) = delete;
      state_of_a_chain& operator=(const state_of_a_chain&) = delete;

      ~state_of_a_chain() {
            for (std::size_t place = most_objects_of_a_chain; place > 0; place--) {
                  if (objects[place - 1] != nullptr && free_an_object[place - 1] != nullptr) {
                        free_an_object[place - 1](objects[place - 1]);
                  }
                  objects[place - 1] = nullptr;
            }
            if (block_of_the_state_of_the_engine != nullptr && free_the_state_of_the_engine != nullptr) {
                  free_the_state_of_the_engine(block_of_the_state_of_the_engine);
            }
            block_of_the_state_of_the_engine = nullptr;
            state_of_the_engine = nullptr;
      }

};

}  // namespace made_once_per_chain
}  // namespace nico

#endif
