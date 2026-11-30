}  // namespace math
}  // namespace stan

namespace nico {
namespace made_once_per_chain {

//// -------------------------------------------------------------------------------------
//// Whether this thread has Stan's autodiff storage, and so a chain's workspace (a thread that has only written or
//// read draws, with no autodiff yet, has none, and nothing of a chain was set on it)
inline bool this_thread_has_a_chain() {

      return ::stan::math::ChainableStack::instance_ != nullptr;

}

//// -------------------------------------------------------------------------------------
//// The workspace of the chain that runs this code: the one its autodiff storage holds
inline state_of_a_chain& state_of_this_chain() {

      return ::stan::math::ChainableStack::instance_->nico_state_of_the_chain_;

}

//// -------------------------------------------------------------------------------------
//// The place of an object kind (one per Tag, a type declared where the object is used), given once for the whole
//// program the first time any chain asks for it
inline std::size_t take_the_next_place() {

      static std::atomic<std::size_t> next_place(0);
      const std::size_t place = next_place.fetch_add(1);
      if (place >= most_objects_of_a_chain) {
            throw std::length_error("nico::made_once_per_chain: more object kinds than places in a chain's workspace");
      }
      return place;

}
template <typename T,
          typename Tag>
inline std::size_t place_of_the_object() {

      static const std::size_t place = take_the_next_place();
      return place;

}
template <typename T>
inline void free_an_object_of_its_type(void* object) {

      delete static_cast<T*>(object);

}

//// -------------------------------------------------------------------------------------
//// The object of kind (T, Tag) kept by this chain: made the first time the chain asks for it, then the same object
//// at every later gradient of the chain, freed with the chain's workspace
template <typename T,
          typename Tag>
inline T& object_made_once() {

      state_of_a_chain& state = state_of_this_chain();
      const std::size_t place = place_of_the_object<T, Tag>();
      void* object = state.objects[place];
      if (__builtin_expect(object == nullptr, 0)) {
            object = static_cast<void*>(new T());
            state.objects[place] = object;
            state.free_an_object[place] = &free_an_object_of_its_type<T>;
      }
      return *static_cast<T*>(object);

}

}  // namespace made_once_per_chain

namespace chunked_var {

//// -------------------------------------------------------------------------------------
//// The chain's current nuisance inputs (declared in NicoStan/auto_chunking_in_var/nuisance_deserializer_input.hpp),
//// kept in the chain's workspace made once
inline nuisance_deserializer_input*& current_nuisance_input_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().current_nuisance_input;

}
inline nuisance_gradient_input*& current_nuisance_gradient_input_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().current_nuisance_gradient_input;

}
//// (the reads of a code path that also runs on threads with no chain: none there)
inline nuisance_deserializer_input* current_nuisance_input_of_this_chain_if_any() {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
            return nullptr;
      }
      return current_nuisance_input_of_this_chain();

}
inline nuisance_gradient_input* current_nuisance_gradient_input_of_this_chain_if_any() {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
            return nullptr;
      }
      return current_nuisance_gradient_input_of_this_chain();

}

}  // namespace chunked_var
}  // namespace nico

namespace stan {
namespace math {
namespace internal {

//// -------------------------------------------------------------------------------------
//// The chain's nuisance block (declared in stan/math/rev/functor/reduce_sum.hpp), read by a code path that also runs
//// on threads with no chain, e.g. writing draws: none there
inline nicostan_nuisance_block_t* nicostan_nuisance_block_of_this_chain_if_any() {

      if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
            return nullptr;
      }
      return ::nico::made_once_per_chain::state_of_this_chain().nicostan_nuisance_block;

}

//// -------------------------------------------------------------------------------------
//// The chain's nuisance block, set by NicoStan's gradient call for its duration, on the chain's thread, and for
//// each chunk on the thread that runs it
inline nicostan_nuisance_block_t*& nicostan_nuisance_block_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().nicostan_nuisance_block;

}

//// -------------------------------------------------------------------------------------
//// The name read and set by the code that calls the gradient: it holds nothing itself, every read and every set
//// is of the block kept in the chain's workspace made once (a read on a thread with no chain finds no block)
struct the_nuisance_block_of_this_chain {

      operator nicostan_nuisance_block_t*() const {

            return nicostan_nuisance_block_of_this_chain_if_any();

      }
      the_nuisance_block_of_this_chain& operator=(nicostan_nuisance_block_t* block) {

            nicostan_nuisance_block_of_this_chain() = block;
            return *this;

      }
      nicostan_nuisance_block_t* operator->() const {

            return nicostan_nuisance_block_of_this_chain_if_any();

      }

};
inline the_nuisance_block_of_this_chain nicostan_nuisance_block;

//// -------------------------------------------------------------------------------------
//// The list into which the chunks of one reduce_sum call write the derivatives of the nuisance values they read,
//// kept in the chain's workspace made once
inline std::vector<std::pair<int, double>>*& nicostan_nuisance_derivatives_of_the_chunk_of_this_chain() {

      return ::nico::made_once_per_chain::state_of_this_chain().nicostan_nuisance_derivatives_of_the_chunk;

}

//// -------------------------------------------------------------------------------------
//// The kind of the chain's record of the chunk of the nuisance block that runs on its thread (the record is
//// declared in stan/math/rev/functor/reduce_sum.hpp)
struct the_chunk_of_the_nuisance_block_of_the_chain {};

//// -------------------------------------------------------------------------------------
//// The chunk-local leapfrog step of the gradient call (declared in stan/math/rev/functor/reduce_sum.hpp), set by
//// the exported gradient call of a leapfrog step for its duration, on the chain's thread, and for each chunk on
//// the thread that runs it: kept in the chain's workspace made once (a read on a thread with no chain finds
//// none)
struct nicostan_chunk_local_leapfrog_step_in_the_model_t;
struct the_chunk_local_leapfrog_step_of_this_chain {

      operator nicostan_chunk_local_leapfrog_step_in_the_model_t*() const {

            if (!::nico::made_once_per_chain::this_thread_has_a_chain()) {
                  return nullptr;
            }
            return ::nico::made_once_per_chain::object_made_once<
                  nicostan_chunk_local_leapfrog_step_in_the_model_t*,
                  the_chunk_local_leapfrog_step_of_this_chain>();

      }
      the_chunk_local_leapfrog_step_of_this_chain& operator=(
            nicostan_chunk_local_leapfrog_step_in_the_model_t* step) {

            ::nico::made_once_per_chain::object_made_once<nicostan_chunk_local_leapfrog_step_in_the_model_t*,
                                                          the_chunk_local_leapfrog_step_of_this_chain>() = step;
            return *this;

      }

};
inline the_chunk_local_leapfrog_step_of_this_chain nicostan_chunk_local_leapfrog_step;

}  // namespace internal
