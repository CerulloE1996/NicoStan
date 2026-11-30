
#pragma once

#include <NicoStan/runtime/general_functions/chunk_local_leapfrog_step_of_the_nuisance_block.hpp>

 

#include <sstream>
#include <stdexcept>  
#include <complex>

#include <map>
#include <vector>  
#include <string> 
#include <stdexcept>
#include <stdio.h>
#include <iostream>
 
#include <stan/model/model_base.hpp>  
 
#include <stan/io/array_var_context.hpp>
#include <stan/io/var_context.hpp>
#include <stan/io/dump.hpp> 

 
#include <stan/io/json/json_data.hpp>
#include <stan/io/json/json_data_handler.hpp>
#include <stan/io/json/json_error.hpp>
#include <stan/io/json/rapidjson_parser.hpp>   
 
 




#include <Eigen/Dense>
//// #include <RcppParallel.h>
 

 
 
 
#ifdef _WIN32
#include <windows.h>
#define RTLD_LAZY 0  // Windows doesn't need this flag but define for compatibility
#define dlopen(x,y) LoadLibrary(x) //#define dlopen(x,y) LoadLibraryA(x)
#define dlclose(x) FreeLibrary((HMODULE)x)
#define dlsym(x,y) GetProcAddress((HMODULE)x,y)
#else
#include <dlfcn.h>
#endif

#ifdef _WIN32
inline std::string windows_error_str() {
   
   char error_msg[256];
   DWORD error = GetLastError();
   DWORD flags = FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
   
   FormatMessageA(   flags,
                     NULL,
                     error,
                     MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
                     error_msg,
                     sizeof(error_msg),
                     NULL);
   
   return std::string(error_msg);
   
 }
 
#define dlerror() windows_error_str()
#endif



 
 
 
 
 
 
 
std::string normalize_windows_path(const std::string &path) {
   
   std::string normalized = path;
   
   //// Remove any leading forward slashes
   while (normalized.size() >= 2 && normalized[0] == '/' && normalized[1] == '/') {
     normalized = normalized.substr(1);
   }
   while (normalized.size() >= 1 && normalized[0] == '/') {
     normalized = normalized.substr(1);
   }
   
   //// Replace forward slashes with double backslashes
   std::string result;
   for (char c : normalized) {
     if (c == '/') {
       result += "\\\\";  // Will become \\ in the string
     } else {
       result += c;
     }
   }
   
   //// std::cout << "Original path: " << path << std::endl;
   //// std::cout << "Normalized path: " << result << std::endl;
   
   return result;
   
}
 
 
 
 
 
////  Struct to hold the model handle and function pointers
struct ModelHandle_struct {

   void* bs_handle = nullptr;
   bs_model* (*bs_model_construct)(const char*, unsigned int, char**) = nullptr;
   int (*bs_log_density_gradient)(bs_model*, bool, bool, const double*, double*, double*, char**) = nullptr;
   int (*bs_param_constrain)(bs_model*, bool, bool, const double*, double*, bs_rng*, char**) = nullptr;
   int (*bs_param_unc_num)(const bs_model*) = nullptr;
   bs_rng* (*bs_rng_construct)(unsigned int, char**) = nullptr;
   void (*bs_model_destruct)(bs_model*) = nullptr;
   void (*bs_rng_destruct)(bs_rng*) = nullptr;
   int (*bs_release_thread_memory)() = nullptr;
   
};
 
 
 
 
 
struct Stan_model_struct {
   
   void* bs_handle = nullptr; // has no arguments
   bs_model* bs_model_ptr = nullptr; // has no arguments
   bs_model* (*bs_model_construct)(const char*, unsigned int, char**) = nullptr;
   int (*bs_log_density_gradient)(bs_model*, bool, bool, const double*, double*, double*, char**) = nullptr;
   int (*bs_param_constrain)(bs_model*, bool, bool, const double*, double*, bs_rng*, char**) = nullptr;
   int (*bs_param_unc_num)(const bs_model*) = nullptr;
   bs_rng* (*bs_rng_construct)(unsigned int, char**) = nullptr;
   void (*bs_model_destruct)(bs_model*) = nullptr;
   void (*bs_rng_destruct)(bs_rng*) = nullptr;
   int (*bs_release_thread_memory)() = nullptr;
   //// (optional: a model in NicoStan's nuisance-block form, built against the private runtime with
   ////  options(NicoStan.reduce_sum_nuisance_block = TRUE): its gradient with the nuisance values read straight
   ////  from NicoStan's array and their gradient written straight into NicoStan's array; null otherwise)
   int (*nicostan_bs_log_density_gradient_with_the_nuisance_block)(bs_model*, bool, bool, const double*,
                                                                  const double*, double*, int, double*,
                                                                  double*, char**) = nullptr;
   //// (optional: a model in NicoStan's nuisance-block form built with
   ////  options(NicoStan.reduce_sum_chunk_local_leapfrog_step = TRUE): the same gradient, which in the gradient
   ////  call of a leapfrog step also makes the step of the nuisance values inside the chunks
   ////  (chunk_local_leapfrog_step_of_the_nuisance_block.hpp); null otherwise)
   int (*nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step)(
         bs_model*, bool, bool, const double*, const double*, double*, int, double*, double*,
         nicostan_chunk_local_leapfrog_step_t*, char**) = nullptr;
   //// (optional: an auto-chunked library with NicoStan's nuisance block: its gradient takes the FULL theta,
   ////  the nuisance coordinates first, and adds the nuisance block's gradient into grad's first n_nuisance
   ////  positions after the call; null otherwise)
   int (*nicostan_bs_log_density_gradient_with_the_nuisance_block_first)(const bs_model*, bool, bool,
                                                                         const double*, int, double*, double*,
                                                                         nicostan_chunk_local_leapfrog_step_t*,
                                                                         char**) = nullptr;
   //// (the nuisance-block form an auto-chunked library states it was built in: 1 = NicoStan's nuisance-block
   ////  form, 0 = no block held, 2 = the blocks first in the whole theta; -1 = not stated)
   int nicostan_form_of_the_nuisance_block = -1;
   //// (optional: an auto-chunked library's one workspace of the chain, each call made on the chain's own thread:
   ////  allocated after the sizing gradients, sealed before the first iteration, its memory recovered when the
   ////  chain's sampling call ends; null for every other library)
   int (*nicostan_bs_allocate_the_workspace_of_the_chain)() = nullptr;
   int (*nicostan_bs_seal_the_workspace_of_the_chain)() = nullptr;
   int (*nicostan_bs_recover_the_memory_of_the_chain)() = nullptr;
   int (*nicostan_bs_the_workspace_of_the_chain_is_sealed)() = nullptr;

};
 
 
 
  
 
 


//// fn to handle JSON via file input and compute the log-prob and gradient
bs_model* fn_convert_JSON_data_to_BridgeStan(ModelHandle_struct &model_handle,
                                             const std::string  &json_file, 
                                             unsigned int seed) {
  
         //// std::cout << "Converting JSON data from: " << json_file << std::endl;
     
         //// Load the Stan model from the .so or .dll file using BridgeStan
         char* error_msg = nullptr;
         //  unsigned int seed = seed;
         
         //// Use the user-provided JSON file path and construct the bs_model_ptr
         #ifdef _WIN32
             const std::string json_file_normalised = normalize_windows_path(json_file);
             bs_model* bs_model_ptr = model_handle.bs_model_construct(json_file_normalised.c_str(),
                                                                      seed,
                                                                      &error_msg);
         #else
             bs_model* bs_model_ptr = model_handle.bs_model_construct(json_file.c_str(), seed, &error_msg);
         #endif
         
         
         if (bs_model_ptr) {
            //// std::cout << "Model constructed successfully. Pointer: " << bs_model_ptr << std::endl;
           //// Add any model info/dimension queries that bridgestan provides
         } else {
            std::cout << "Model construction failed: " << (error_msg ? error_msg : "Unknown error") << std::endl;
         }
         
         if (!bs_model_ptr) {
           throw std::runtime_error("Error constructing the model: " + std::string(error_msg ? error_msg : "Unknown error"));
         } 
         
         
         
         if (!bs_model_ptr) {
           std::cout << "Failed to construct model. Error: " << 
             (error_msg ? error_msg : "Unknown error") << std::endl;
         } else {
            //// std::cout << "Successfully constructed model" << std::endl;
         }
         
         if (!bs_model_ptr) {
           throw std::runtime_error("Error constructing the model: " + std::string(error_msg ? error_msg : "Unknown error"));
         } 
         
         return bs_model_ptr; 
 
}



 
 
//// fn to dynamically load the user-provided .so file and resolve symbols
Stan_model_struct fn_load_Stan_model_and_data( const std::string &model_so_file, 
                                               const std::string &json_file,
                                               unsigned int seed) {
  
           //// std::cout << "Loading model from: " << model_so_file << std::endl;
   
           //// Load the .so or .dll file
           #ifdef _WIN32
               std::string normalized_path = normalize_windows_path(model_so_file);
               //// std::cout << "Attempting to load from normalized path: " << normalized_path << std::endl;
               
               // // Add the DLL's directory to the search path
               // std::string dll_dir = normalized_path.substr(0, normalized_path.find_last_of('\\'));
               // SetDllDirectoryA(dll_dir.c_str());
               // std::cout << "Adding DLL directory to search path: " << dll_dir << std::endl;
               
               void* bs_handle = LoadLibraryA(normalized_path.c_str());
               
               if (!bs_handle) {
                 DWORD error = GetLastError();
                 std::cout << "LoadLibrary failed with error " << error << ": " << windows_error_str() << std::endl;
                 
                 // // Try to load with full path
                 // std::string full_path = std::filesystem::absolute(normalized_path).string();
                 // std::cout << "Trying full path: " << full_path << std::endl;
                 // bs_handle = LoadLibraryA(full_path.c_str());
               } else {
                  //// std::cout << "Successfully loaded library" << std::endl;
               }
           #else
               void* bs_handle = dlopen(model_so_file.c_str(), RTLD_LAZY);
               if (!bs_handle) {
                 throw std::runtime_error("Error loading .so file: " + std::string(dlerror()));
               } 
           #endif
           
           
           //// Resolve the bs_model_construct symbol
           typedef bs_model* (*bs_model_construct_func)(const char*, unsigned int, char**);
           bs_model_construct_func bs_model_construct = (bs_model_construct_func)dlsym(bs_handle,
                                                         "bs_model_construct");
           if (!bs_model_construct) {
             dlclose(bs_handle); 
             throw std::runtime_error("Error loading symbol 'bs_model_construct': " + std::string(dlerror()));
           }  
           
           //// Resolve the bs_log_density_gradient symbol 
           typedef int (*bs_log_density_gradient_func)(bs_model*,
                        bool,
                        bool,
                        const double*,
                        double*,
                        double*,
                        char**);
           bs_log_density_gradient_func bs_log_density_gradient = (bs_log_density_gradient_func)dlsym(bs_handle,
                                                                   "bs_log_density_gradient");
           if (!bs_log_density_gradient) { 
             dlclose(bs_handle);
             throw std::runtime_error("Error loading symbol 'bs_log_density_gradient': " + std::string(dlerror()));
           }  
           
           //// Resolve the bs_param_constrain symbol 
           typedef int (*bs_param_constrain_func)(bs_model*, bool, bool, const double*, double*, bs_rng*, char**);
           bs_param_constrain_func bs_param_constrain = (bs_param_constrain_func)dlsym(bs_handle,
                                                         "bs_param_constrain");
           if (!bs_param_constrain) { 
             dlclose(bs_handle);
             throw std::runtime_error("Error loading symbol 'bs_param_constrain': " + std::string(dlerror()));
           } 
           
           //// Resolve the bs_param_unc_num symbol (number of UNCONSTRAINED parameters -
           //// used to validate that the nuisance + main blocks cover every declared
           //// coordinate before constraining draws or evaluating gradients).
           typedef int (*bs_param_unc_num_func)(const bs_model*);
           bs_param_unc_num_func bs_param_unc_num = (bs_param_unc_num_func)dlsym(bs_handle, "bs_param_unc_num");
           if (!bs_param_unc_num) { 
             dlclose(bs_handle);
             throw std::runtime_error("Error loading symbol 'bs_param_unc_num': " + std::string(dlerror()));
           } 
           
           //// Resolve the bs_rng_construct symbol
           typedef bs_rng* (*bs_rng_construct_func)(unsigned int, char**);
           bs_rng_construct_func bs_rng_construct = (bs_rng_construct_func)dlsym(bs_handle, "bs_rng_construct"); 
           if (!bs_rng_construct) {
             dlclose(bs_handle); 
             throw std::runtime_error("Error loading symbol 'bs_rng_construct': " + std::string(dlerror()));
           }   
           
           //// Resolve the bs_model_destruct symbol
           typedef void (*bs_model_destruct_func)(bs_model*);
           bs_model_destruct_func bs_model_destruct = (bs_model_destruct_func)dlsym(bs_handle,
                                                       "bs_model_destruct");
           if (!bs_model_destruct) {
             dlclose(bs_handle); 
             throw std::runtime_error("Error loading symbol 'bs_model_destruct': " + std::string(dlerror()));
           }    
           
           //// Resolve the bs_rng_destruct symbol
           typedef void (*bs_rng_destruct_func)(bs_rng*);
           bs_rng_destruct_func bs_rng_destruct = (bs_rng_destruct_func)dlsym(bs_handle, "bs_rng_destruct"); 
           if (!bs_rng_destruct) {
             dlclose(bs_handle); 
             throw std::runtime_error("Error loading symbol 'bs_rng_destruct': " + std::string(dlerror()));
           }     
           
           //// Optional extension: a model in NicoStan's nuisance-block form (null for every other model).
           using gradient_with_the_nuisance_block_func = int (*)(bs_model*, bool, bool, const double*,
                                                                const double*, double*, int, double*, double*,
                                                                char**);
           auto nicostan_bs_log_density_gradient_with_the_nuisance_block =
                 reinterpret_cast<gradient_with_the_nuisance_block_func>(
                       dlsym(bs_handle, "nicostan_bs_log_density_gradient_with_the_nuisance_block"));
           #ifndef _WIN32
               if (!nicostan_bs_log_density_gradient_with_the_nuisance_block) dlerror();
           #endif
           
           //// Optional extension: the gradient call of a leapfrog step with the chunk-local leapfrog step (null
           // for every model library built without it).
           using gradient_with_the_chunk_local_leapfrog_step_func = int (*)(bs_model*, bool, bool, const double*,
                                                                           const double*, double*, int, double*,
                                                                           double*,
                                                                           nicostan_chunk_local_leapfrog_step_t*,
                                                                           char**);
           auto nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step =
                 reinterpret_cast<gradient_with_the_chunk_local_leapfrog_step_func>(
                       dlsym(bs_handle, "nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_"
                                        "chunk_local_leapfrog_step"));
           #ifndef _WIN32
               if (!nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step) {
                     dlerror();
               }
           #endif

           //// Optional extension: an auto-chunked library with NicoStan's nuisance block (null otherwise): the
           //// whole-theta gradient whose nuisance coordinates come first.
           using gradient_with_the_nuisance_block_first_func = int (*)(const bs_model*, bool, bool, const double*,
                                                                       int, double*, double*,
                                                                       nicostan_chunk_local_leapfrog_step_t*, char**);
           auto nicostan_bs_log_density_gradient_with_the_nuisance_block_first =
                 reinterpret_cast<gradient_with_the_nuisance_block_first_func>(
                       dlsym(bs_handle, "nicostan_bs_log_density_gradient_with_the_nuisance_block_first"));
           #ifndef _WIN32
               if (!nicostan_bs_log_density_gradient_with_the_nuisance_block_first) {
                     dlerror();
               }
           #endif
           //// (a library that holds no nuisance block has its nuisance values as ordinary nodes: it is never
           ////  given the call with the nuisance block first, and gets the gradient call of the whole theta)
           const bool library_holds_no_nuisance_block =
                 (dlsym(bs_handle, "nicostan_the_library_holds_no_nuisance_block") != nullptr);
           #ifndef _WIN32
               if (!library_holds_no_nuisance_block) dlerror();
           #endif
           if (library_holds_no_nuisance_block) {
                 nicostan_bs_log_density_gradient_with_the_nuisance_block_first = nullptr;
           }
           //// (the nuisance-block form the library states it was built in, -1 when it states none)
           using form_of_the_nuisance_block_func = int (*)();
           auto form_of_the_nuisance_block_of_the_library = reinterpret_cast<form_of_the_nuisance_block_func>(
                 dlsym(bs_handle, "nicostan_form_of_the_nuisance_block"));
           #ifndef _WIN32
               if (!form_of_the_nuisance_block_of_the_library) dlerror();
           #endif
           const int nicostan_form_of_the_nuisance_block =
                 (form_of_the_nuisance_block_of_the_library != nullptr) ?
                       form_of_the_nuisance_block_of_the_library() : -1;

           //// Optional extension: the one workspace of the chain of an auto-chunked library (null otherwise).
           int (*nicostan_bs_allocate_the_workspace_of_the_chain)() = reinterpret_cast<int (*)()>(dlsym(bs_handle,
                                                                                                         "nicostan_bs_allocate_the_workspace_of_the_chain"));
           int (*nicostan_bs_seal_the_workspace_of_the_chain)() = reinterpret_cast<int (*)()>(dlsym(bs_handle,
                                                                                                     "nicostan_bs_seal_the_workspace_of_the_chain"));
           int (*nicostan_bs_recover_the_memory_of_the_chain)() = reinterpret_cast<int (*)()>(dlsym(bs_handle,
                                                                                                     "nicostan_bs_recover_the_memory_of_the_chain"));
           int (*nicostan_bs_the_workspace_of_the_chain_is_sealed)() = reinterpret_cast<int (*)()>(dlsym(bs_handle,
                                                                                                          "nicostan_bs_the_workspace_of_the_chain_is_sealed"));
           #ifndef _WIN32
               if (!nicostan_bs_allocate_the_workspace_of_the_chain
                   || !nicostan_bs_seal_the_workspace_of_the_chain
                   || !nicostan_bs_recover_the_memory_of_the_chain
                   || !nicostan_bs_the_workspace_of_the_chain_is_sealed) {
                     dlerror();
               }
           #endif
           //// (the workspace is used only when the library has all four of its calls)
           if (!nicostan_bs_seal_the_workspace_of_the_chain
               || !nicostan_bs_recover_the_memory_of_the_chain
               || !nicostan_bs_the_workspace_of_the_chain_is_sealed) {
                 nicostan_bs_allocate_the_workspace_of_the_chain = nullptr;
           }

           //// Optional extension: old model libraries remain ABI-compatible.
           using release_thread_memory_func = int (*)();
           auto bs_release_thread_memory = reinterpret_cast<release_thread_memory_func>(
               dlsym(bs_handle, "nicostan_bs_release_thread_memory_v1"));
           #ifndef _WIN32
               //// Missing optional symbols must not leave a stale loader error.
               if (!bs_release_thread_memory) dlerror();
           #endif

           ModelHandle_struct model_handle = {bs_handle,
                                              bs_model_construct,
                                              bs_log_density_gradient, 
                                              bs_param_constrain, 
                                              bs_param_unc_num,
                                              bs_rng_construct,
                                              bs_model_destruct,
                                              bs_rng_destruct,
                                              bs_release_thread_memory};
           
           bs_model* bs_model_ptr = fn_convert_JSON_data_to_BridgeStan(model_handle, 
                                                                       json_file,
                                                                       seed);
   
           
           // return {bs_model_ptr, bs_handle, bs_model_construct, bs_log_density_gradient};  // Return handle and fn pointers 
           
           return {bs_handle,                 
                   bs_model_ptr,              
                   bs_model_construct,        
                   bs_log_density_gradient, 
                   bs_param_constrain, 
                   bs_param_unc_num,
                   bs_rng_construct,
                   bs_model_destruct,
                   bs_rng_destruct,
                   bs_release_thread_memory,
                   nicostan_bs_log_density_gradient_with_the_nuisance_block,
                   nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step,
                   nicostan_bs_log_density_gradient_with_the_nuisance_block_first,
                   nicostan_form_of_the_nuisance_block,
                   nicostan_bs_allocate_the_workspace_of_the_chain,
                   nicostan_bs_seal_the_workspace_of_the_chain,
                   nicostan_bs_recover_the_memory_of_the_chain,
                   nicostan_bs_the_workspace_of_the_chain_is_sealed};
           
   
 }
 
 
 
 
 
 
 
 
//// (writes the log density and its gradient in place, into lp_and_grad_outs; returns nothing, so that no copy
////  of the N + 1 values is made per gradient)
void fn_Stan_compute_log_prob_grad(    const Stan_model_struct &Stan_model_as_cpp_struct,  
                                                               const Eigen::Matrix<double, -1, 1> &params,
                                                               const int n_params_main, 
                                                               const int n_nuisance,
                                                               Eigen::Ref<Eigen::Matrix<double, -1, 1>> lp_and_grad_outs) { 
   
             if (!Stan_model_as_cpp_struct.bs_model_ptr || !Stan_model_as_cpp_struct.bs_log_density_gradient) {
               throw std::runtime_error("Model not properly initialized");
             }
             
             const int n_params = params.size();
             if (lp_and_grad_outs.size() != (n_params + 1)) {
               throw std::runtime_error("Output vector size mismatch");
             } 
             
             //// The COMPLETE unconstrained vector (nuisance block first, then main block)
             //// must be passed to BridgeStan: every declared coordinate participates in the
             //// log-density. Previously n_nuisance <= 10 dropped the nuisance block entirely
             //// (and misplaced the gradient), which silently corrupted lp/grad for small
             //// nuisance blocks. n_nuisance == 0 is handled naturally (empty head).
             if (params.size() != (n_nuisance + n_params_main)) {
               throw std::runtime_error("Parameter vector size does not match n_nuisance + n_params_main");
             }
             
             double log_prob_val = 0.0;
             char* error_msg = nullptr;
             
             int result = Stan_model_as_cpp_struct.bs_log_density_gradient(  Stan_model_as_cpp_struct.bs_model_ptr,
                                                                             true,
                                                                             true,
                                                                             params.data(),
                                                                             &log_prob_val,
                                                                             lp_and_grad_outs.segment(1, n_params).data(),
                                                                             &error_msg);
             
             if (result != 0) {
               throw std::runtime_error("Gradient computation failed: " + 
                                        std::string(error_msg ? error_msg : "Unknown error"));
             } 
             
             lp_and_grad_outs(0) = log_prob_val;
            
 }
 
 
  
 



#ifdef _WIN32
 
void fn_bs_destroy_Stan_model(Stan_model_struct &Stan_model_as_cpp_struct) {
   
         if (Stan_model_as_cpp_struct.bs_model_ptr && Stan_model_as_cpp_struct.bs_model_destruct) {
           Stan_model_as_cpp_struct.bs_model_destruct(Stan_model_as_cpp_struct.bs_model_ptr);
           Stan_model_as_cpp_struct.bs_model_ptr = nullptr; 
         }
         
         if (Stan_model_as_cpp_struct.bs_handle) {
           
           void* handle = Stan_model_as_cpp_struct.bs_handle;  // Keep a copy
           Stan_model_as_cpp_struct.bs_handle = nullptr;  // Clear it first
           if (FreeLibrary((HMODULE)handle) == 0) {  // Use the copy
             throw std::runtime_error("Error closing library: " + std::string(dlerror()));
           }
           
         }
 
   
}

#else

void fn_bs_destroy_Stan_model(Stan_model_struct &Stan_model_as_cpp_struct) {
  
        if (Stan_model_as_cpp_struct.bs_model_ptr && Stan_model_as_cpp_struct.bs_model_destruct) {
          Stan_model_as_cpp_struct.bs_model_destruct(Stan_model_as_cpp_struct.bs_model_ptr);
          Stan_model_as_cpp_struct.bs_model_ptr = nullptr;
        }
        
        if (Stan_model_as_cpp_struct.bs_handle) {
          
            void* handle = Stan_model_as_cpp_struct.bs_handle;  // Keep a copy
            Stan_model_as_cpp_struct.bs_handle = nullptr;  // Clear it first
            if (dlclose(handle) != 0) {  // Use the copy
              throw std::runtime_error("Error closing library: " + std::string(dlerror()));
            }
          
        }
  
}
 
#endif
  
  
  
  
  
  
 
  
 
 
 
 
 

  
 
  
  





//// Call only on the sampling worker after the complete chain has returned.
// Cleanup remains inside the model DSO; NicoStan owns a different hidden stack.
//// The memory of this thread only (its autodiff arena), for a chain whose Stan model is shared by the chains and
//// destroyed by its owner: as fn_bs_destroy_Stan_model_after_sampling(), without destroying the model.
inline void fn_bs_release_this_threads_memory_of_a_shared_Stan_model(const Stan_model_struct &model) {

    const int release_status = model.bs_release_thread_memory
        ? model.bs_release_thread_memory() : 0;
    if (release_status != 0) {
        throw std::runtime_error(release_status == 1
            ? "BridgeStan memory release refused: live autodiff state remains after sampling."
            : "BridgeStan memory release failed after sampling.");
    }

}

inline void fn_bs_destroy_Stan_model_after_sampling(Stan_model_struct &model) {

    const int release_status = model.bs_release_thread_memory
        ? model.bs_release_thread_memory() : 0;
    fn_bs_destroy_Stan_model(model);
    if (release_status != 0) {
        throw std::runtime_error(release_status == 1
            ? "BridgeStan memory release refused: live autodiff state remains after sampling."
            : "BridgeStan memory release failed after sampling.");
    }

}






















