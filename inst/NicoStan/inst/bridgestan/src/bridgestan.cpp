#define NICOSTAN_BUNDLED_BRIDGESTAN_ABI 1
#define NICOSTAN_BUNDLED_BRIDGESTAN_ABI_VERSION 2
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/version.hpp>
#ifndef NICOSTAN_BUNDLED_MATH_ABI
#error "NicoStan auto-chunking build included stock Stan Math headers instead of bundled NicoStan Stan Math headers."
#endif
#endif
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
#include <NicoStan/auto_chunking_in_var/nuisance_deserializer_input.hpp>
#endif
#include "bridgestan.h"
#include "model_rng.cpp"
#include "bridgestanR.cpp"
#include "version.hpp"
#include "callback_stream.hpp"
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/model/model_header.hpp>
#endif
#include <atomic>
#include <limits>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>
#include <type_traits>

//// (cut NT1: the nuisance block's node table is sized by its first single reader, before the seal, in a build on
////  NicoStan's tree (operations_piece_02.hpp); the bundled page-release Stan Math holds a std::vector, sized where it is
////  read; so nothing is sized here)

const int bs_major_version = BRIDGESTAN_MAJOR;
const int bs_minor_version = BRIDGESTAN_MINOR;
const int bs_patch_version = BRIDGESTAN_PATCH;

bs_model* bs_model_construct(const char* data, unsigned int seed,
                             char** error_msg) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (model_construct_keeps_asked_bytes_bs: JSON loading and transformed data run once when building the
  ////  model, never during sampling; save and restore bytes_asked_before_it_was_allocated around construction
  ////  on both normal return and exception so they never inflate the chain's first workspace allocation)
  const std::size_t saved_bytes_asked
      = ::nico::made_once_per_chain::this_thread_has_a_chain()
            ? ::nico::made_once_per_chain::state_of_this_chain().bytes_asked_before_it_was_allocated
            : static_cast<std::size_t>(0);
  struct restore_bytes_asked_on_exit {
    std::size_t saved;
    ~restore_bytes_asked_on_exit() noexcept {
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
        ::nico::made_once_per_chain::state_of_a_chain& ch
            = ::nico::made_once_per_chain::state_of_this_chain();
        if (!ch.is_allocated && !ch.is_sealed) {
          ch.bytes_asked_before_it_was_allocated = saved;
        }
      }
    }
  } restore_asked_guard{saved_bytes_asked};
#endif
  try {
    return new bs_model(data, seed);
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "construct(" << (data == nullptr ? "NULL" : data) << ", " << seed
            << ")"
            << " failed with exception: " << e.what() << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;

      error << "construct(" << (data == nullptr ? "NULL" : data) << ", " << seed
            << ")"
            << " failed with unknown exception" << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return nullptr;
}

void bs_model_destruct(bs_model* m) { delete (m); }

void bs_free_error_msg(char* error_msg) { free(error_msg); }

const char* bs_name(const bs_model* m) { return m->name(); }

const char* bs_model_info(const bs_model* m) { return m->model_info(); }

const char* bs_param_names(const bs_model* m, bool include_tp,
                           bool include_gq) {
  return m->param_names(include_tp, include_gq);
}

const char* bs_param_unc_names(const bs_model* m) {
  return m->param_unc_names();
}

int bs_param_num(const bs_model* m, bool include_tp, bool include_gq) {
  return m->param_num(include_tp, include_gq);
}

int bs_param_unc_num(const bs_model* m) { return m->param_unc_num(); }

int bs_param_constrain(const bs_model* m, bool include_tp, bool include_gq,
                       const double* theta_unc, double* theta, bs_rng* rng,
                       char** error_msg) {
  try {
    if (rng == nullptr) {
      // If RNG is not provided (e.g., we are not using include_gq), use a dummy
      // RNG.
      // SAFETY: this can be static because we know the rng is never advanced.
      static stan::rng_t dummy_rng(0);

      if (include_gq)
        throw std::invalid_argument("include_gq=true but rng=nullptr");

      m->param_constrain(include_tp, include_gq, theta_unc, theta, dummy_rng);
    } else
      m->param_constrain(include_tp, include_gq, theta_unc, theta, rng->rng_);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "param_constrain() failed with exception: " << e.what()
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "param_constrain() failed with unknown exception" << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return 1;
}

int bs_param_unconstrain(const bs_model* m, const double* theta,
                         double* theta_unc, char** error_msg) {
  try {
    m->param_unconstrain(theta, theta_unc);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "param_unconstrain() failed with exception: " << e.what()
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "param_unconstrain() failed with unknown exception" << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

int bs_param_unconstrain_json(const bs_model* m, const char* json,
                              double* theta_unc, char** error_msg) {
  try {
    m->param_unconstrain_json(json, theta_unc);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "param_unconstrain_json() failed with exception: " << e.what()
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "param_unconstrain_json() failed with unknown exception"
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

int bs_log_density(const bs_model* m, bool propto, bool jacobian,
                   const double* theta_unc, double* val, char** error_msg) {
  try {
    m->log_density(propto, jacobian, theta_unc, val);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density() failed with exception: " << e.what() << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density() failed with unknown exception" << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

int bs_log_density_gradient(const bs_model* m, bool propto, bool jacobian,
                            const double* theta_unc, double* val, double* grad,
                            char** error_msg) {
  try {
    m->log_density_gradient(propto, jacobian, theta_unc, val, grad);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density_gradient() failed with exception: " << e.what()
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density_gradient() failed with unknown exception"
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

int bs_log_density_hessian(const bs_model* m, bool propto, bool jacobian,
                           const double* theta_unc, double* val, double* grad,
                           double* hessian, char** error_msg) {
  try {
    m->log_density_hessian(propto, jacobian, theta_unc, val, grad, hessian);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density_hessian() failed with exception: " << e.what()
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density_hessian() failed with unknown exception"
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

int bs_log_density_hessian_vector_product(const bs_model* m, bool propto,
                                          bool jacobian,
                                          const double* theta_unc,
                                          const double* v, double* val,
                                          double* Hvp, char** error_msg) {
  try {
    m->log_density_hessian_vector_product(propto, jacobian, theta_unc, v, val,
                                          Hvp);
    return 0;
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density_hessian_vector_product() failed with exception: "
            << e.what() << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "log_density_hessian_vector_product() failed with unknown "
               "exception"
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

bs_rng* bs_rng_construct(unsigned int seed, char** error_msg) {
  try {
    return new bs_rng(seed);
  } catch (const std::exception& e) {
    if (error_msg) {
      std::stringstream error;
      error << "construct_rng() failed with exception: " << e.what()
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "construct_rng() failed with unknown exception" << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }

  return nullptr;
}

void bs_rng_destruct(bs_rng* rng) { delete (rng); }

int bs_set_print_callback(STREAM_CALLBACK callback, char** error_msg) {
  try {
    if (buf != nullptr) {  // nullptr only when `outstream` is &std::cout
      delete buf;
      delete outstream;
    }
    if (callback == nullptr) {
      outstream = &std::cout;
      buf = nullptr;
    } else {
      buf = new callback_ostreambuf(callback);
      outstream = new std::ostream(buf);
    }
    return 0;
  } catch (...) {
    if (error_msg) {
      std::stringstream error;
      error << "set_print_callback() failed with unknown exception"
            << std::endl;
      *error_msg = strdup(error.str().c_str());
    }
  }
  return -1;
}

//// -------------------------------------------------------------------------------------
//// Bundled NicoStan BridgeStan ABI and nuisance-block gradient exports
//// (the nuisance block, its place in the chain's workspace and the values used outside NicoStan: declared once, in
////  Stan's reduce_sum)
#include <stan/math/rev/functor/reduce_sum.hpp>
//// (cut BB1: the chunk-local step's struct is complete where reduce_sum brings its header (the tree's reduce_sum
////  includes it, and the page-release patch inserts its text with the step option on); elsewhere it is only
////  named, for the exported signatures, and nothing reads it)
#ifndef NICOSTAN_CHUNK_LOCAL_LEAPFROG_STEP_OF_THE_NUISANCE_BLOCK_HPP
struct nicostan_chunk_local_leapfrog_step_t;
#endif

extern "C" BS_PUBLIC int nicostan_bundled_bridgestan_abi_version() {

      return NICOSTAN_BUNDLED_BRIDGESTAN_ABI_VERSION;

}

extern "C" BS_PUBLIC void nicostan_bundled_bridgestan_abi_version_R(
    int* abi_version_out) {

      if (abi_version_out != nullptr) {
            *abi_version_out = NICOSTAN_BUNDLED_BRIDGESTAN_ABI_VERSION;
      }

}

#ifdef NICOSTAN_AUTO_CHUNKING
//// -------------------------------------------------------------------------------------
//// The one workspace of the calling chain (stan/math/rev/core/vectors_of_the_chain_workspace.hpp), each call made on
//// the chain's own thread: allocated after the sizing evaluations, sealed before the first iteration of sampling,
//// its memory recovered when the sampling call ends; 0 when done, -1 with the reason on stderr otherwise
extern "C" BS_PUBLIC int nicostan_bs_allocate_the_workspace_of_the_chain() {

      try {
            BRIDGESTAN_PREPARE_AD_FOR_THREADING();
            //// (a second call, after gradients have run through the workspace and before the seal, makes it again at
            ////  twice what they carved from it: the first sizing gradients ask for far more than an allocated gradient
            ////  carves, so the first size is mostly unused. The same two steps as at the end and the start of a
            ////  sampling call: everything the engine kept is given back with the workspace (recover_memory), and the
            ////  next gradients carve every store again from the new one (allocate); a store that finds it too small
            ////  stops with take()'s named error, never silently)
            ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (chain.is_allocated && !chain.is_sealed
                && (chain.used_bytes > 0 || chain.bytes_freed_by_reset > 0
                    || chain.bytes_asked_before_it_was_allocated > 0)) {
                  const std::size_t used_since_it_was_allocated = chain.used_bytes;
                  //// (wsgrowth_ram, copy B, 7 Dec: the big-block records are NOT carried across this rebuild any more
                  ////  (cut BH1 kept them). They hold the whole-N requests of the setup gradients that run before the
                  ////  loops' chunk plans exist; carried over, every later gradient took those whole-N blocks again and
                  ////  the sealed workspace kept them (r30_04 at N5: 290 bytes per element against stock's 64).
                  ////  recover_memory() now clears them at every rebuild (vectors_of_the_chain_workspace.hpp), so the
                  ////  gradients after this one size each store from their own chunked requests.)
                  stan::math::recover_memory();
                  ::nico::made_once_per_chain::recover_memory();
                  ::nico::made_once_per_chain::state_of_a_chain& rebuilt_chain
                      = ::nico::made_once_per_chain::state_of_this_chain();
                  rebuilt_chain.bytes_asked_before_it_was_allocated = used_since_it_was_allocated;
            } else {
                  stan::math::recover_memory();
            }
            ::nico::made_once_per_chain::allocate();
            return 0;
      } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "auto-chunking: the workspace of the chain was not allocated: %s\n",
                         e.what());
            return -1;
      }

}

//// (not a copy of recover_memory: BridgeStan C ABI entry point that checks pre-seal overflow and seals the chain
////  workspace without tearing down or releasing chain.workspace)
extern "C" BS_PUBLIC int nicostan_bs_seal_the_workspace_of_the_chain() {

      BRIDGESTAN_PREPARE_AD_FOR_THREADING();
      ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
      if (chain.is_allocated && !chain.is_sealed && chain.bytes_asked_before_it_was_allocated > 0) {
            return 1;
      }
      ::nico::made_once_per_chain::seal();
      //// (the sizing gradients before the workspace is allocated put their pieces on Stan's arena, whose blocks Stan
      ////  only rewinds, so they stayed resident for the whole run: given back here, once per chain, between gradients,
      ////  before any timed iteration; after the seal the arena grows only to what a sealed gradient needs. Nothing kept
      ////  across gradients lives on the arena: the kept indices are cleared at the start of every evaluation and the
      ////  holders made once are made with new)
      stan::math::recover_memory();
      //// (the arena's blocks grown by the sizing gradients before the seal are kept: they are the workspace the
      ////  sealed gradients reuse (storage_of_a_vector_of_var.hpp, the container rule), so a sealed gradient's
      ////  parameters and nodes fit in them and no new block of the arena is asked for during sampling)
      // stan::math::ChainableStack::instance_->memalloc_.free_all();
      return 0;

}

//// (the bytes of the chain's memory, read after any gradient: bytes[0] the workspace allocated once, bytes[1] the
////  part of it the stores carved, bytes[2] what the stores asked of the heap before it was allocated, bytes[3] the
////  blocks of Stan's arena; the caller's array of 4)
extern "C" BS_PUBLIC int nicostan_bs_bytes_of_the_workspace_and_the_arena_of_the_chain(double* bytes) {

      BRIDGESTAN_PREPARE_AD_FOR_THREADING();
      const auto& state = ::nico::made_once_per_chain::state_of_this_chain();
      bytes[0] = static_cast<double>(state.allocated_bytes);
      bytes[1] = static_cast<double>(state.used_bytes);
      bytes[2] = static_cast<double>(state.bytes_asked_before_it_was_allocated);
      bytes[3] = static_cast<double>(stan::math::ChainableStack::instance_->memalloc_.bytes_allocated());
      //// (the blocks of the library's operator new carved from the workspace, and those given back: while carved is
      ////  more than given back, a workspace given up stays resident until they come back; the caller's array of 6)
      bytes[4] = static_cast<double>(state.blocks_of_the_classes_carved);
      bytes[5] = static_cast<double>(state.blocks_of_the_classes_dropped);
      return 0;

}

extern "C" BS_PUBLIC int nicostan_bs_the_workspace_of_the_chain_is_sealed() {

      BRIDGESTAN_PREPARE_AD_FOR_THREADING();
      return ::nico::made_once_per_chain::state_of_this_chain().is_sealed ? 1 : 0;

}

extern "C" BS_PUBLIC int nicostan_bs_recover_the_memory_of_the_chain() {

      BRIDGESTAN_PREPARE_AD_FOR_THREADING();
      stan::math::recover_memory();
      ::nico::made_once_per_chain::recover_memory();
      return 0;

}
#endif

//// -------------------------------------------------------------------------------------
//// Log density and gradient with external nuisance block values and gradients
//// (cut CL1-FWP1: the body under the name the sampler's helper looks up for the chunk-local leapfrog step of the
////  nuisance values (Stan_model_helper_fns.hpp, its type exactly); the call with no step is the one below, which
////  passes nullptr, so there is one body)
extern "C" BS_PUBLIC int nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step(bs_model* model,
                                                                                                                  bool propto,
                                                                                                                  bool jacobian,
                                                                                                                  const double* theta_unc,
                                                                                                                  const double* nuisance_values,
                                                                                                                  double* nuisance_gradient,
                                                                                                                  int n_nuisance,
                                                                                                                  double* val,
                                                                                                                  double* grad,
                                                                                                                  nicostan_chunk_local_leapfrog_step_t* chunk_local_leapfrog_step,
                                                                                                                  char** error_msg) {

      BRIDGESTAN_PREPARE_AD_FOR_THREADING();
      stan::math::internal::nicostan_nuisance_block_t& block
          = ::nico::made_once_per_chain::object_made_once<stan::math::internal::nicostan_nuisance_block_t,
                                                          ::nico::made_once_per_chain::the_nuisance_block_of_the_gradient_call_of_the_chain>();
      block.values = nuisance_values;
      block.gradient = nuisance_gradient;
      block.size = n_nuisance;
      //// (cut NT1: the block's node table is sized by its first single reader, before the seal
      ////  (operations_piece_02.hpp), never here: a model with no single read of the block never makes it)
      block.adjoints_from_other_chunks.clear();
      block.read_inside_a_reduce_sum.store(
          false,
          std::memory_order_relaxed);
      //// (cut CL1-FWP1, as CLM1 for the call with the held values first: the struct's report cleared; the record's run
      ////  and written-again flag cleared, its fail field of the previous call kept for the engine's gate. The block's
      ////  gradient here is nuisance_gradient itself, which the sampler's step reads, so no input guard is needed)
#ifdef NICOSTAN_CHUNK_LOCAL_LEAPFROG_STEP_OF_THE_NUISANCE_BLOCK_HPP
      if (chunk_local_leapfrog_step != nullptr) {
            chunk_local_leapfrog_step->step_made_inside_the_chunks = 0;
            chunk_local_leapfrog_step->n_runs_of_values_stepped_inside_the_chunks = 0;
            chunk_local_leapfrog_step->n_values_read_outside_their_own_chunk = 0;
      }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (cut BB1: these fields are the auto-chunking block's only)
      block.chunk_local_leapfrog_step = chunk_local_leapfrog_step;
      block.first_value_stepped_inside_the_chunks = 0;
      block.end_of_the_values_stepped_inside_the_chunks = 0;
      block.a_stepped_row_was_written_again = false;
      block.zeroed_lazily = true;
      block.zeroed_everything = false;
      block.zeroed_count = 0;
      block.pending_count = 0;
#else
      //// (without auto-chunking: NicoStan's nuisance gradient zeroed here, before the call)
      std::fill(nuisance_gradient, nuisance_gradient + n_nuisance, 0.0);
#endif
      stan::math::internal::nicostan_nuisance_block_t* previous_block
          = stan::math::internal::nicostan_nuisance_block;
      stan::math::internal::nicostan_nuisance_block = &block;
      const int result = bs_log_density_gradient(
          model,
          propto,
          jacobian,
          theta_unc,
          val,
          grad,
          error_msg);
      stan::math::internal::nicostan_nuisance_block = previous_block;
      //// (cut CL1-FWP1: no step is made after the model's gradient, so the step is taken off the record)
#ifdef NICOSTAN_AUTO_CHUNKING
      block.chunk_local_leapfrog_step = nullptr;
#endif
      //// (every place of the block's gradient that no chunk wrote is zeroed before the other chunks' adjoints
      ////  are added)
#ifdef NICOSTAN_AUTO_CHUNKING
      stan::math::internal::nicostan_zero_the_rest_of_the_nuisance_gradient(&block);
#endif
      for (const std::pair<int, double>& unit_and_adjoint : block.adjoints_from_other_chunks) {
            nuisance_gradient[unit_and_adjoint.first] += unit_and_adjoint.second;
      }
      //// (cut CL1-FWP1, as CLM1: the run reported only when the gradient call succeeded, no writer touched a stepped
      ////  value after its step and no other chunk's adjoint was added after the chunks; the fail field set from this
      ////  call's tests alone, for the next call's gate; the one run is the record's two ints, first then end)
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (cut BB1: the report of a step made inside the chunks, which only an auto-chunking build makes)
      if (chunk_local_leapfrog_step != nullptr && result == 0) {
            const bool the_run_is_given_back = block.a_stepped_row_was_written_again
                                               || !block.adjoints_from_other_chunks.empty();
            block.the_step_failed_in_the_previous_call = the_run_is_given_back;
            chunk_local_leapfrog_step->step_made_inside_the_chunks = 1;
            if (!the_run_is_given_back
                && block.end_of_the_values_stepped_inside_the_chunks > block.first_value_stepped_inside_the_chunks) {
                  chunk_local_leapfrog_step->first_and_end_of_the_runs_of_values_stepped_inside_the_chunks
                        = &block.first_value_stepped_inside_the_chunks;
                  chunk_local_leapfrog_step->n_runs_of_values_stepped_inside_the_chunks = 1;
            }
      }
#endif
      return result;

}

extern "C" BS_PUBLIC int nicostan_bs_log_density_gradient_with_the_nuisance_block(const bs_model* model,
                                                                                bool propto,
                                                                                bool jacobian,
                                                                                const double* theta_unc,
                                                                                const double* nuisance_values,
                                                                                double* nuisance_gradient,
                                                                                int n_nuisance,
                                                                                double* val,
                                                                                double* grad,
                                                                                char** error_msg) {

      return nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step(const_cast<bs_model*>(model),
                                                                                                         propto,
                                                                                                         jacobian,
                                                                                                         theta_unc,
                                                                                                         nuisance_values,
                                                                                                         nuisance_gradient,
                                                                                                         n_nuisance,
                                                                                                         val,
                                                                                                         grad,
                                                                                                         nullptr,
                                                                                                         error_msg);

}

extern "C" BS_PUBLIC void nicostan_bs_log_density_gradient_with_the_nuisance_block_R(
    bs_model** model,
    int* propto,
    int* jacobian,
    const double* theta_unc,
    const double* nuisance_values,
    double* nuisance_gradient,
    int* n_nuisance,
    double* val,
    double* grad,
    int* return_code,
    char** err_msg,
    void** err_ptr) {

      *return_code = nicostan_bs_log_density_gradient_with_the_nuisance_block(
          *model,
          (*propto != 0),
          (*jacobian != 0),
          theta_unc,
          nuisance_values,
          nuisance_gradient,
          *n_nuisance,
          val,
          grad,
          err_msg);
      *err_ptr = static_cast<void*>(*err_msg);

}

//// -------------------------------------------------------------------------------------
//// Log density and gradient for a model whose nuisance block is placed first in theta_unc
extern "C" BS_PUBLIC int nicostan_bs_log_density_gradient_with_the_nuisance_block_first(
    const bs_model* model,
    bool propto,
    bool jacobian,
    const double* theta_unc,
    int n_nuisance,
    double* val,
    double* grad,
    nicostan_chunk_local_leapfrog_step_t* chunk_local_leapfrog_step,
    char** error_msg) {

      BRIDGESTAN_PREPARE_AD_FOR_THREADING();
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
      ::nico::chunked_var::nuisance_gradient_scope nicostan_input(
          theta_unc,
          grad,
          n_nuisance);
      //// (the block's gradient is grad's first n_nuisance values)
      double* const gradient_of_the_nuisance_block = grad;
#else
      //// (the block's gradient is the chain's own vector, made once in the chain's workspace and added into grad
      ////  after the call; auto& takes the reference type vector_of_the_chain returns, matrix_of_the_workspace or
      ////  Eigen::Matrix, one reference into the workspace either way)
      auto& nuisance_gradient
          = ::nico::made_once_per_chain::vector_of_the_chain<double,
                ::nico::made_once_per_chain::the_nuisance_block_of_the_gradient_call_of_the_chain>(n_nuisance);
      double* const gradient_of_the_nuisance_block = nuisance_gradient.data();
#endif
      //// (the chain's block made once; its gradient zeroed where first written)
      stan::math::internal::nicostan_nuisance_block_t& block
          = ::nico::made_once_per_chain::object_made_once<stan::math::internal::nicostan_nuisance_block_t,
                                                          ::nico::made_once_per_chain::the_nuisance_block_of_the_gradient_call_of_the_chain>();
      block.values = theta_unc;
      block.gradient = gradient_of_the_nuisance_block;
      block.size = n_nuisance;
      //// (cut NT1: the block's node table is sized by its first single reader, before the seal
      ////  (operations_piece_02.hpp), never here: a model with no single read of the block never makes it)
      block.adjoints_from_other_chunks.clear();
      block.read_inside_a_reduce_sum.store(
          false,
          std::memory_order_relaxed);
      //// (cut CLM1: the sampler's chunk-local leapfrog step of this call, nullptr when there is none: the struct's
      ////  report cleared; the record's run and written-again flag cleared, its fail field of the previous call kept
      ////  for the engine's gate; the step only with the input on, where the block's gradient is grad itself, which
      ////  the sampler's step reads)
#ifdef NICOSTAN_CHUNK_LOCAL_LEAPFROG_STEP_OF_THE_NUISANCE_BLOCK_HPP
      if (chunk_local_leapfrog_step != nullptr) {
            chunk_local_leapfrog_step->step_made_inside_the_chunks = 0;
            chunk_local_leapfrog_step->n_runs_of_values_stepped_inside_the_chunks = 0;
            chunk_local_leapfrog_step->n_values_read_outside_their_own_chunk = 0;
      }
#endif
#ifndef NICOSTAN_NUISANCE_INPUT_ENABLED
      chunk_local_leapfrog_step = nullptr;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (cut BB1: these fields are the auto-chunking block's only)
      block.chunk_local_leapfrog_step = chunk_local_leapfrog_step;
      block.first_value_stepped_inside_the_chunks = 0;
      block.end_of_the_values_stepped_inside_the_chunks = 0;
      block.a_stepped_row_was_written_again = false;
      block.zeroed_lazily = true;
      block.zeroed_everything = false;
      block.zeroed_count = 0;
      block.pending_count = 0;
#else
      //// (without auto-chunking: the block's gradient zeroed here, before the call)
      std::fill(gradient_of_the_nuisance_block, gradient_of_the_nuisance_block + n_nuisance, 0.0);
#endif
      stan::math::internal::nicostan_nuisance_block_t* previous_block
          = stan::math::internal::nicostan_nuisance_block;
      stan::math::internal::nicostan_nuisance_block = &block;
      const int result = bs_log_density_gradient(
          model,
          propto,
          jacobian,
          theta_unc,
          val,
          grad,
          error_msg);
      stan::math::internal::nicostan_nuisance_block = previous_block;
      //// (cut CLM1: no step is made after the model's gradient, so the step is taken off the record)
#ifdef NICOSTAN_AUTO_CHUNKING
      block.chunk_local_leapfrog_step = nullptr;
#endif
      //// (every place of the block's gradient that no chunk wrote is zeroed before the other chunks' adjoints
      ////  and the block's gradient are added)
#ifdef NICOSTAN_AUTO_CHUNKING
      stan::math::internal::nicostan_zero_the_rest_of_the_nuisance_gradient(&block);
#endif
      if (result != 0) {
            return result;
      }
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
      if (!nicostan_input.consumed) {
            if (error_msg != nullptr) {
                  *error_msg = strdup("nuisance gradient input was not connected");
            }
            return -1;
      }
#endif
      for (const std::pair<int, double>& unit_and_adjoint : block.adjoints_from_other_chunks) {
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
            grad[unit_and_adjoint.first] += unit_and_adjoint.second;
#else
            nuisance_gradient[unit_and_adjoint.first] += unit_and_adjoint.second;
#endif
      }
#ifndef NICOSTAN_NUISANCE_INPUT_ENABLED
      for (int index = 0; index < n_nuisance; index++) {
            grad[index] += nuisance_gradient[index];
      }
#endif
      //// (cut CLM1: the run is reported only when no writer touched a stepped row after its step (the span test and
      ////  the whole-zeroing paths in the chunks, the node-table walk's overlap in zero_the_rest) and no other chunk's
      ////  adjoint was added after the chunks; the fail field is set from this call's tests alone, for the next call's
      ////  gate. The one run is the record's two ints, first then end, read by the sampler as one pair)
#ifdef NICOSTAN_AUTO_CHUNKING
      //// (cut BB1: the report of a step made inside the chunks, which only an auto-chunking build makes)
      if (chunk_local_leapfrog_step != nullptr && result == 0) {
            static_assert(offsetof(stan::math::internal::nicostan_nuisance_block_t,
                                   end_of_the_values_stepped_inside_the_chunks)
                              == offsetof(stan::math::internal::nicostan_nuisance_block_t,
                                          first_value_stepped_inside_the_chunks) + sizeof(int),
                          "the run's first and end must be one pair of ints");
            const bool the_run_is_given_back = block.a_stepped_row_was_written_again
                                               || !block.adjoints_from_other_chunks.empty();
            block.the_step_failed_in_the_previous_call = the_run_is_given_back;
            chunk_local_leapfrog_step->step_made_inside_the_chunks = 1;
            if (!the_run_is_given_back
                && block.end_of_the_values_stepped_inside_the_chunks > block.first_value_stepped_inside_the_chunks) {
                  chunk_local_leapfrog_step->first_and_end_of_the_runs_of_values_stepped_inside_the_chunks
                        = &block.first_value_stepped_inside_the_chunks;
                  chunk_local_leapfrog_step->n_runs_of_values_stepped_inside_the_chunks = 1;
            }
      }
#endif
      return result;

}

extern "C" BS_PUBLIC void nicostan_bs_log_density_gradient_with_the_nuisance_block_first_R(
    bs_model** model,
    int* propto,
    int* jacobian,
    const double* theta_unc,
    int* n_nuisance,
    double* val,
    double* grad,
    int* return_code,
    char** err_msg,
    void** err_ptr) {

      *return_code = nicostan_bs_log_density_gradient_with_the_nuisance_block_first(
          *model,
          (*propto != 0),
          (*jacobian != 0),
          theta_unc,
          *n_nuisance,
          val,
          grad,
          nullptr,
          err_msg);
      *err_ptr = static_cast<void*>(*err_msg);

}

extern "C" BS_PUBLIC void nicostan_set_the_nuisance_values_used_outside_NicoStan_R(
    const double* nuisance_values,
    int* n_nuisance) {

      stan::math::internal::nicostan_nuisance_values_used_outside_NicoStan.assign(
          nuisance_values,
          nuisance_values + *n_nuisance);

}
