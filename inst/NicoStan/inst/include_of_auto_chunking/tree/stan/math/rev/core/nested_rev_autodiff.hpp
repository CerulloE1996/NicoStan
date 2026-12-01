#ifndef STAN_MATH_REV_CORE_nested_rev_autodiff_HPP
#define STAN_MATH_REV_CORE_nested_rev_autodiff_HPP

#include <stan/math/rev/core/chainablestack.hpp>
#include <stan/math/rev/core/recover_memory_nested.hpp>
#include <stan/math/rev/core/set_zero_all_adjoints_nested.hpp>
#include <stan/math/rev/core/start_nested.hpp>
#include <cstddef>

namespace stan {
namespace math {

/**
 * A class following the RAII idiom to start and recover nested autodiff scopes
 * (Stan Math 5.0.0's own; NicoStan records the bytes of its nested tape before the seal, cut NT1).
 */
class nested_rev_autodiff {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut NT1: the calculator's open slot when this scope opened, its chunk's length, and the tape's place then, so
  ////  the scope's own nested bytes are taken against them before the seal, and the open slot put back when it closes,
  ////  whatever calculator calls its body made)
  bool nt1_captured_ = false;
  std::uintptr_t nt1_site_ = 0;
  long nt1_call_ = -1;
  long nt1_length_ = 0;
  std::size_t nt1_var_stack_ = 0;
  std::size_t nt1_var_nochain_stack_ = 0;
  stack_alloc::c09_checkpoint nt1_place_{};
#endif

 public:
  nested_rev_autodiff() {
#ifdef NICOSTAN_AUTO_CHUNKING
    ChainableStack::AutodiffStackStorage* const tape = ChainableStack::instance_;
    if (tape != nullptr) {
      const ::nico::made_once_per_chain::state_of_a_chain& chain = tape->nico_state_of_the_chain_;
      //// (cut NT1 b: only a scope opened inside a chunk (inside_the_engine, as every function file opens its own) is
      ////  a chunk's tape; an ODE right-hand side, a solver or integrate_1d outside one charges no site)
      if (!chain.is_sealed && chain.nt1_inside > 0) {
        nt1_captured_ = true;
        nt1_site_ = (chain.nt1_table != nullptr && chain.nt1_open_call >= 0 && chain.nt1_open_call < chain.nt1_capacity)
                        ? chain.nt1_table[3 * chain.nt1_open_call]
                        : 0;
        nt1_call_ = chain.nt1_open_call;
        nt1_length_ = chain.nt1_open_length;
        nt1_var_stack_ = tape->var_stack_.size();
        nt1_var_nochain_stack_ = tape->var_nochain_stack_.size();
        nt1_place_ = tape->memalloc_.c09_save();
      }
    }
#endif
    start_nested();
  }

  ~nested_rev_autodiff() {
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (cut NT1: before the seal, the largest nested bytes an element of one chunk of call k took: the arena and the
    ////  numbers since the scope opened, and a pointer for each node pushed on Stan's two stacks; after the seal nothing)
    if (nt1_captured_) {
      ChainableStack::AutodiffStackStorage* const tape = ChainableStack::instance_;
      if (tape != nullptr) {
        ::nico::made_once_per_chain::state_of_a_chain& chain = tape->nico_state_of_the_chain_;
        //// (the slot found again by its site: a calculator call inside this scope may have grown the table and moved it)
        long slot = -1;
        if (!chain.is_sealed && chain.nt1_table != nullptr && nt1_site_ != 0) {
          const long mask = chain.nt1_capacity - 1;
          long place = static_cast<long>(((nt1_site_ >> 2) * 0x9E3779B97F4A7C15ULL) & static_cast<std::uintptr_t>(mask));
          while (chain.nt1_table[3 * place] != 0 && chain.nt1_table[3 * place] != nt1_site_) place = (place + 1) & mask;
          if (chain.nt1_table[3 * place] == nt1_site_) slot = place;
        }
        nt1_call_ = slot;
        if (slot >= 0 && nt1_length_ > 0) {
          const std::size_t vs = tape->var_stack_.size();
          const std::size_t vn = tape->var_nochain_stack_.size();
          const std::size_t pushed = (vs > nt1_var_stack_ ? vs - nt1_var_stack_ : 0)
                                     + (vn > nt1_var_nochain_stack_ ? vn - nt1_var_nochain_stack_ : 0);
          const std::size_t bytes = tape->memalloc_.c09_bytes_since(nt1_place_) + sizeof(void*) * pushed;
          const std::uintptr_t length = static_cast<std::uintptr_t>(nt1_length_);
          const std::uintptr_t of_an_element = (static_cast<std::uintptr_t>(bytes) + length - 1) / length;
          std::uintptr_t& kept = chain.nt1_table[3 * nt1_call_ + 2];
          if (of_an_element > kept) kept = of_an_element;
        }
        //// (the outer scope's open slot back, whatever calculator calls this scope's body made)
        if (!chain.is_sealed) {
          chain.nt1_open_call = nt1_call_;
          chain.nt1_open_length = nt1_length_;
        }
      }
    }
#endif
    recover_memory_nested();
  }

  // Prevent undesirable operations
  nested_rev_autodiff(const nested_rev_autodiff&) = delete;
  nested_rev_autodiff& operator=(const nested_rev_autodiff&) = delete;
  void* operator new(std::size_t) = delete;

  /**
   * Reset all adjoint values in this nested stack
   * to zero.
   **/
  inline void set_zero_all_adjoints() { set_zero_all_adjoints_nested(); }
};

}  // namespace math
}  // namespace stan
#endif
