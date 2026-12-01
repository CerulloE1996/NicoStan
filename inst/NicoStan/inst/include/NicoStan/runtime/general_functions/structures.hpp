
#pragma once

#include <NicoStan/runtime/general_functions/chain_runtime_workspace.hpp>

#include "number_of_leapfrog_steps_from_tau_eps_and_max_L.hpp"

 
#include <stan/model/model_base.hpp>  
 
 
 
#include <stan/io/array_var_context.hpp>
#include <stan/io/var_context.hpp>
#include <stan/io/dump.hpp> 
 
 
#include <stan/io/json/json_data.hpp>
#include <stan/io/json/json_data_handler.hpp>
#include <stan/io/json/json_error.hpp>
#include <stan/io/json/rapidjson_parser.hpp>  
 
 
#include <sstream>
#include <stdexcept>  
#include <complex>
  
////#include <dlfcn.h> // For dynamic loading 
 
 
#include <map>
#include <vector>   
#include <string>
 
 
 
 
#include <stdexcept> 
#include <stdio.h>
#include <iostream>
 
 
  
#include <Eigen/Dense>
  
  
  
  
// #if __has_include("bridgestan.h")
//     #define HAS_BRIDGESTAN_H 1
//     #include "bridgestan.h" 
//     #include "version.hpp"
//     #include "model_rng.hpp" 
// #else 
//     #define HAS_BRIDGESTAN_H 0
// #endif
//   
//   
//   
  
  
 
 
 
/// using namespace Eigen;
  






 
 
 
 
//// struct for other function arguments to make function signitures more general  easier to manage
//// the struct name becomes a return type. So can use as a return argument to functions.
struct   Model_fn_args_struct {
    //// Optional, chain-local diagnostic counter; never used by likelihood calculations.
    //// Counts entered integrator steps (both blocks if partitioned), including a partially completed divergent step.
    int *burnin_leapfrog_steps = nullptr;
    //// The number-of-chunks multiplier of every PartialLog (log-scale) evaluation of the built-in LC_MVP / MVP
    //// and LC_MVOP / MVOP models: the sample() argument n_chunks_multiplier_for_PartialLog_log_scale_evaluation
    //// (default 3), read from the list entry of the same name; 1 (no extra chunks) for a list without that entry
    //// (e.g. a direct Rcpp_wrapper_fn_lp_grad() call on a list built outside sample()):
    int PartialLog_n_chunks_multiplier = 1;
    bool PartialLog_n_chunks_multiplier_option_is_set = false;
    //// auto-chunking of the model's own Stan file (NicoStan's auto_chunking option): with it on and nuisance
    //// blocks named, the sampler's gradient call hands the nuisance blocks to NicoStan's array through the
    //// whole-theta gradient call
    bool auto_chunking = false;
    bool auto_chunking_option_is_set = false;
    //// the values of the main parameter blocks of more than 48 values that auto-chunking holds in chunks in the
    //// gradient, as a nuisance block is held, declared right after the nuisance blocks; the sampler still treats them
    //// as main parameters (never a user option; 0 for a list without the entry)
    int n_held_in_chunks_main = 0;
    //// a built-in model whose nuisance blocks are named in nuisance_params (e.g. CLC_MVOP's c("u_raw", "C_unc_vec")): the number
    //// of values of u_raw, the block its C++ holds chunk by chunk at the start of theta_us, and entry k the slot, in the C++'s
    //// own theta_main order, of the k-th value after it in the sampler's order (the later nuisance blocks, then the main
    //// parameters), read from BridgeStan's names in R (get_model_info); empty: the two orders are the same
    int n_values_of_the_first_nuisance_block = 0;
    Eigen::Matrix<int, -1, 1> slot_in_the_model_main_order_of_each_value_after_the_first_nuisance_block;
    //// (the values after u_raw gathered into the C++'s own theta_main order, and their gradient as the C++ writes it: one
    //// value per slot each, sized in R and read in once before sampling by convert_R_List_to_Model_fn_args_struct; every
    //// chain thread has its own copy of this struct (replicate_Model_fn_args_struct), so each is filled in place by one
    //// chain only)
    mutable Eigen::Matrix<double, -1, 1> values_after_the_first_nuisance_block_in_the_model_order;
    mutable Eigen::Matrix<double, -1, 1> gradient_after_the_first_nuisance_block_in_the_model_order;

               int N;
               int n_nuisance;
               int n_params_main;
               
               //// ---- Ordinal params:
               int n_binary_tests;
               int n_ordinal_tests;
               
               std::string model_so_file;
               std::string json_file_path;
               
               Eigen::Matrix<bool, -1, 1>        Model_args_bools;       
               Eigen::Matrix<int, -1, 1>         Model_args_ints;       
               Eigen::Matrix<double, -1, 1>      Model_args_doubles;    
               Eigen::Matrix<std::string, -1, 1> Model_args_strings;     
               
               std::vector<Eigen::Matrix<double, -1, 1>>  Model_args_col_vecs_double;
               std::vector<Eigen::Matrix<int, -1, 1>>  Model_args_col_vecs_int;
               std::vector<Eigen::Matrix<double, -1, -1>>  Model_args_mats_double;
               std::vector<Eigen::Matrix<int, -1, -1>>  Model_args_mats_int;
               
               std::vector<std::vector<Eigen::Matrix<double, -1, 1>>>      Model_args_vecs_of_col_vecs_double;
               std::vector<std::vector<Eigen::Matrix<int, -1, 1>>>      Model_args_vecs_of_col_vecs_int;
               std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>      Model_args_vecs_of_mats_double; // X goes here for non-LC MVP
               std::vector<std::vector<Eigen::Matrix<int, -1, -1>>>      Model_args_vecs_of_mats_int;
               
               std::vector<std::vector<std::vector<Eigen::Matrix<double, -1, 1>>>>   Model_args_2_layer_vecs_of_col_vecs_double ;
               std::vector<std::vector<std::vector<Eigen::Matrix<int, -1, 1>>>>   Model_args_2_layer_vecs_of_col_vecs_int ;
               std::vector<std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>>   Model_args_2_layer_vecs_of_mats_double ;/// X goees here  for LC-MVP (4D array)
               std::vector<std::vector<std::vector<Eigen::Matrix<int, -1, -1>>>>   Model_args_2_layer_vecs_of_mats_int ;
          
         //// default constructor
         Model_fn_args_struct(int N, int n_nuisance, int n_params_main, 
                              int n_binary_tests, int n_ordinal_tests, //// ordinal-only
                              int n_bools, int n_ints, int n_doubles, int n_strings,
                              int n_col_vecs_dbl,  int n_col_vecs_int,  int n_mats_dbl,  int n_mats_int,
                              int n_vecs_of_col_vecs_dbl,  int n_vecs_of_col_vecs_int,  int n_vecs_of_mats_dbl,  int n_vecs_of_mats_int,
                              int n_2_layer_vecs_of_col_vecs_dbl,  int n_2_layer_vecs_of_col_vecs_int,  int n_2_layer_vecs_of_mats_dbl,  int n_2_layer_vecs_of_mats_int)
           :
           N(N),
           n_nuisance(n_nuisance),
           n_params_main(n_params_main),
           n_binary_tests(n_binary_tests), //// ordinal-only
           n_ordinal_tests(n_ordinal_tests), //// ordinal-only
           model_so_file("none"),
           json_file_path("none") 
         {
             
               //// initialize vectors with default sizes
               Model_args_bools.resize(n_bools);     
               Model_args_ints.resize(n_ints);      
               Model_args_doubles.resize(n_doubles);   
               Model_args_strings.resize(n_strings);  
               
               Model_args_col_vecs_double.resize(n_col_vecs_dbl);
               Model_args_col_vecs_int.resize(n_col_vecs_int);
               Model_args_mats_double.resize(n_mats_dbl);
               Model_args_mats_int.resize(n_mats_int);
               
               Model_args_vecs_of_col_vecs_double.resize(n_vecs_of_col_vecs_dbl);
               Model_args_vecs_of_col_vecs_int.resize(n_vecs_of_col_vecs_int);
               Model_args_vecs_of_mats_double.resize(n_vecs_of_mats_dbl);
               Model_args_vecs_of_mats_int.resize(n_vecs_of_mats_int);
               
               Model_args_2_layer_vecs_of_col_vecs_double.resize(n_2_layer_vecs_of_col_vecs_dbl);
               Model_args_2_layer_vecs_of_col_vecs_int.resize(n_2_layer_vecs_of_col_vecs_int);
               Model_args_2_layer_vecs_of_mats_double.resize(n_2_layer_vecs_of_mats_dbl);
               Model_args_2_layer_vecs_of_mats_int.resize(n_2_layer_vecs_of_mats_int);
          
         }
         
         //// constructor w/ default values to handle optional/empty args
         Model_fn_args_struct(
               const int &N_,
               const int &n_nuisance_,
               const int &n_params_main_,
               const int &n_binary_tests_, //// ordinal-only
               const int &n_ordinal_tests_, //// ordinal-only
               const std::string  &model_so_file_ = "none",
               const std::string  &json_file_path_ = "none",
               const Eigen::Matrix<bool, -1, 1>         &Model_args_bools_ = Eigen::Matrix<bool, -1, 1>(),
               const Eigen::Matrix<int, -1, 1>          &Model_args_ints_ = Eigen::Matrix<int, -1, 1>(),
               const Eigen::Matrix<double, -1, 1>       &Model_args_doubles_ = Eigen::Matrix<double, -1, 1>(),
               const Eigen::Matrix<std::string, -1, 1>  &Model_args_strings_ = Eigen::Matrix<std::string, -1, 1>(),
               const std::vector<Eigen::Matrix<double, -1, 1>> &Model_args_col_vecs_double_ = std::vector<Eigen::Matrix<double, -1, 1>>(),
               const std::vector<Eigen::Matrix<int, -1, 1>> &Model_args_col_vecs_int_ = std::vector<Eigen::Matrix<int, -1, 1>>(),
               const std::vector<Eigen::Matrix<double, -1, -1>> &Model_args_mats_double_ = std::vector<Eigen::Matrix<double, -1, -1>>(),
               const std::vector<Eigen::Matrix<int, -1, -1>> &Model_args_mats_int_ = std::vector<Eigen::Matrix<int, -1, -1>>(),
               const std::vector<std::vector<Eigen::Matrix<double, -1, 1>>> &Model_args_vecs_of_col_vecs_double_ = std::vector<std::vector<Eigen::Matrix<double, -1, 1>>>(),
               const std::vector<std::vector<Eigen::Matrix<int, -1, 1>>> &Model_args_vecs_of_col_vecs_int_ = std::vector<std::vector<Eigen::Matrix<int, -1, 1>>>(),
               const std::vector<std::vector<Eigen::Matrix<double, -1, -1>>> &Model_args_vecs_of_mats_double_ = std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>(),
               const std::vector<std::vector<Eigen::Matrix<int, -1, -1>>> &Model_args_vecs_of_mats_int_ = std::vector<std::vector<Eigen::Matrix<int, -1, -1>>>(),
               const std::vector<std::vector<std::vector<Eigen::Matrix<double, -1, 1>>>> &Model_args_2_layer_vecs_of_col_vecs_double_ = std::vector<std::vector<std::vector<Eigen::Matrix<double, -1, 1>>>>(),
               const std::vector<std::vector<std::vector<Eigen::Matrix<int, -1, 1>>>> &Model_args_2_layer_vecs_of_col_vecs_int_ = std::vector<std::vector<std::vector<Eigen::Matrix<int, -1, 1>>>>(),
               const std::vector<std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>> &Model_args_2_layer_vecs_of_mats_double_ = std::vector<std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>>(),
               const std::vector<std::vector<std::vector<Eigen::Matrix<int, -1, -1>>>> &Model_args_2_layer_vecs_of_mats_int_ = std::vector<std::vector<std::vector<Eigen::Matrix<int, -1, -1>>>>()
         ) : 
           N(N_),
           n_nuisance(n_nuisance_),
           n_params_main(n_params_main_),
           n_binary_tests(n_binary_tests_), //// ordinal-only
           n_ordinal_tests(n_ordinal_tests_), //// ordinal-only
           model_so_file(model_so_file_),
           json_file_path(json_file_path_),
           Model_args_bools(Model_args_bools_),
           Model_args_ints(Model_args_ints_),
           Model_args_doubles(Model_args_doubles_),
           Model_args_strings(Model_args_strings_),
           Model_args_col_vecs_double(Model_args_col_vecs_double_),
           Model_args_col_vecs_int(Model_args_col_vecs_int_),
           Model_args_mats_double(Model_args_mats_double_),
           Model_args_mats_int(Model_args_mats_int_),
           Model_args_vecs_of_col_vecs_double(Model_args_vecs_of_col_vecs_double_),
           Model_args_vecs_of_col_vecs_int(Model_args_vecs_of_col_vecs_int_),
           Model_args_vecs_of_mats_double(Model_args_vecs_of_mats_double_),
           Model_args_vecs_of_mats_int(Model_args_vecs_of_mats_int_),
           Model_args_2_layer_vecs_of_col_vecs_double(Model_args_2_layer_vecs_of_col_vecs_double_),
           Model_args_2_layer_vecs_of_col_vecs_int(Model_args_2_layer_vecs_of_col_vecs_int_),
           Model_args_2_layer_vecs_of_mats_double(Model_args_2_layer_vecs_of_mats_double_),
           Model_args_2_layer_vecs_of_mats_int(Model_args_2_layer_vecs_of_mats_int_)
         {}
         
};
 
 
 
 

   
 
 
 
 
 
 
 
 //// struct for other function arguments to make function signitures more general  easier to manage
 //// the struct name becomes a return type. So can use as a return argument to functions.
 struct EHMC_fn_args_struct {
    
    //// for main params
    double tau_main;
    double tau_main_ii;
    double eps_main;
    //// for nuisance params
    double tau_us;
    double tau_us_ii;
    double eps_us;
    //// No cap is supplied by a direct fixed-L timing call unless its argument list names max_L.
    std::optional<int> max_L;
    
    //// general 
    bool diffusion_HMC;
    //// which diffusion dual integrator ordering to use:
    ////   "kick_flow_kick" (default) or "flow_kick_flow"
    std::string diffusion_HMC_integrator;
    //// BURN-IN ONLY: draw ONE tau_ii per iteration, shared by all chains (set from the R list element
    //// "share_tau_ii_across_chains"; FALSE if absent). Only the trajectory LENGTH is shared - each chain's
    //// momentum still comes from its own RNG stream. See PersistentBurninState::run_chain.
    bool share_tau_ii_across_chains = false;
    //// Set separately for burn-in and sampling by the R driver.
    bool randomize_tau = true;
    //// Optional burn-in KE objective diagnostics; no extra target evaluations or sampling-phase work.
    bool record_kinetic_energy_tau_derivatives = false;
    //// (the rotation of the diffusion step's nuisance values: FALSE = A = M, today's; TRUE = A = I)
    bool diffusion_rotation_A_equals_identity = false;
    //// set per iteration by the burn-in worker when share_tau_ii_across_chains is TRUE: the joint (dual)
    //// samplers then use tau_main_ii as given instead of drawing their own. Never set during sampling.
    bool use_given_tau_main_ii = false;
    //// SAMPLING: keep the N x n_iter log-lik trace per chain (set from the R list element "store_log_lik_trace";
    //// TRUE if absent). FALSE when nothing will read it (create_summary_and_traces(save_log_lik_trace = FALSE)):
    //// at N = 10,000, 180 chains, 50 iterations it is 720 MB zero-filled up front and copied into R for nothing.
    bool store_log_lik_trace = true;
    //// SAMPLING: return the n_params_main x n_iter main trace of every chain to R (the R list element
    //// "return_main_trace_to_R"; TRUE if absent). FALSE when nothing in R reads it (the layout timings read only
    //// the divergences and sampling_call_timing): the trace is then sized in each chain's own thread, filled
    //// exactly as before, and freed in C++ after every chain has finished instead of being copied into R.
    bool return_main_trace_to_R = true;
 //// debug = TRUE (R_fn_sample_model; the R list element "debug", FALSE if absent; ): the sampling
    //// phase records each iteration's own trajectory length and main-parameter proposal (sampling_diagnostics):
    bool debug = false;
    //// timing of a layout in one sampling call (the R list element
    //// "n_untimed_iterations_before_timed_iterations"; 0 if absent): each chain runs this many untimed
    //// iterations first, then records the start of its timed iterations, so that a layout's seconds per
    //// iteration leave out each chain's start-up (its model loaded and its workspace touched):
    int n_untimed_iterations_before_timed_iterations = 0;
    //// whether each sampling chain hands its Stan model's memory pages back to the system when it has finished
    //// (the R list element "release_memory_of_the_Stan_model_after_sampling"; 1 if absent, i.e. ordinary
    //// sampling). The timing of a layout sets it to 0: a finished chain's release interrupts the chains still
    //// being timed, so no chain of a timing call releases anything; the thread's memory is reused by its next
    //// call. Separate from n_untimed_iterations_before_timed_iterations, so that a timing with no untimed
    //// iterations is possible:
    int release_memory_of_the_Stan_model_after_sampling = 1;
    //// the leapfrog steps of each untimed iteration before the timed iterations (the R list element
    //// "L_of_the_untimed_iterations_before_timed_iterations"; 0 if absent: the same trajectory as the timed
    //// iterations). The untimed iteration only starts the threads, builds the tapes and
    //// touches the memory, so 1 leapfrog step is enough; the timed iterations keep their own L:
    int L_of_the_untimed_iterations_before_timed_iterations = 0;
 //// OUTPUT ONLY: the number of leapfrog steps of the current iteration's main-block
    //// trajectory (the joint trajectory when partitioned_HMC = FALSE), L_ii = max(1, ceiling(tau_main_ii /
    //// eps_main)), set by the samplers where they compute it and recorded per iteration with debug = TRUE;
    //// no sampler reads it:
    int L_main_ii = 0;
    
    /////// constructor
    EHMC_fn_args_struct(
      const double &tau_main_,
      const double &tau_main_ii_,
      const double &eps_main_,
      const double &tau_us_,
      const double &tau_us_ii_,
      const double &eps_us_,
      const bool &diffusion_HMC_,
      const std::string &diffusion_HMC_integrator_ = "kick_flow_kick"
    ) : 
      tau_main(tau_main_),
      tau_main_ii(tau_main_ii_),
      eps_main(eps_main_),
      tau_us(tau_us_),
      tau_us_ii(tau_us_ii_),
      eps_us(eps_us_),
      diffusion_HMC(diffusion_HMC_),
      diffusion_HMC_integrator(diffusion_HMC_integrator_)
    {} 

 }; 
 
  


 
 
 
 
 //// struct for other function arguments to make function signitures more general  easier to manage
 //// the struct name becomes a return type. So can use as a return argument to functions.
 struct   EHMC_burnin_struct {  // all params in this struct are shared between all chains
   
   // for main params
   double adapt_delta_main; // shared between all chains
   double LR_main; // shared between all chains
   double eps_m_adam_main; // shared between all chains
   double eps_v_adam_main; // shared between all chains
   double tau_m_adam_main; // shared between all chains
   double tau_v_adam_main; // shared between all chains
   double eigen_max_main;   // shared between all chains
   Eigen::Matrix<int, -1, 1>  index_main; // shared between all chains
   Eigen::Matrix<double, -1, -1> M_dense_sqrt; // shared between all chains
   Eigen::Matrix<double, -1, 1>  snaper_m_vec_main;   // shared between all chains
   Eigen::Matrix<double, -1, 1>  snaper_s_vec_main_empirical;  // shared between all chains
   Eigen::Matrix<double, -1, 1>  snaper_w_vec_main;  // shared between all chains
   Eigen::Matrix<double, -1, 1>  eigen_vector_main;   // shared between all chains
   
   // for nuisance params
   double adapt_delta_us;
   double LR_us;
   double eps_m_adam_us;
   double eps_v_adam_us;
   double tau_m_adam_us;
   double tau_v_adam_us;
   double eigen_max_us;  
   Eigen::Matrix<int, -1, 1> index_us;
   Eigen::Matrix<double, -1, 1>  sqrt_M_us_vec;
   Eigen::Matrix<double, -1, 1>  snaper_m_vec_us; 
   Eigen::Matrix<double, -1, 1>  snaper_s_vec_us_empirical; 
   Eigen::Matrix<double, -1, 1>  snaper_w_vec_us;  
   Eigen::Matrix<double, -1, 1>  eigen_vector_us;   
   
   /////// constructor
   EHMC_burnin_struct(
      ///// main params
      double adapt_delta_main_,
      double LR_main_,
      double eps_m_adam_main_,
      double eps_v_adam_main_,
      double tau_m_adam_main_,
      double tau_v_adam_main_,
      double eigen_max_main_,  
      Eigen::Matrix<int, -1, 1>  index_main_,
      Eigen::Matrix<double, -1, -1> M_dense_sqrt_,
      Eigen::Matrix<double, -1, 1>  snaper_m_vec_main_,
      Eigen::Matrix<double, -1, 1>  snaper_s_vec_main_empirical_,
      Eigen::Matrix<double, -1, 1>  snaper_w_vec_main_,
      Eigen::Matrix<double, -1, 1>  eigen_vector_main_,   
      ///// nuisance
      double adapt_delta_us_,
      double LR_us_,
      double eps_m_adam_us_,
      double eps_v_adam_us_,
      double tau_m_adam_us_,
      double tau_v_adam_us_,
      double eigen_max_us_,  
      Eigen::Matrix<int, -1, 1>  index_us_,
      Eigen::Matrix<double, -1, 1>  sqrt_M_us_vec_,
      Eigen::Matrix<double, -1, 1>  snaper_m_vec_us_, 
      Eigen::Matrix<double, -1, 1>  snaper_s_vec_us_empirical_, 
      Eigen::Matrix<double, -1, 1>  snaper_w_vec_us_,
      Eigen::Matrix<double, -1, 1>  eigen_vector_us_   
   ) :  
     ///// main params
     adapt_delta_main(adapt_delta_main_),
     LR_main(LR_main_),
     eps_m_adam_main(eps_m_adam_main_),
     eps_v_adam_main(eps_v_adam_main_),
     tau_m_adam_main(tau_m_adam_main_),
     tau_v_adam_main(tau_v_adam_main_),
     eigen_max_main(eigen_max_main_),   
     index_main(index_main_),
     M_dense_sqrt(M_dense_sqrt_),
     snaper_m_vec_main(snaper_m_vec_main_),
     snaper_s_vec_main_empirical(snaper_s_vec_main_empirical_),
     snaper_w_vec_main(snaper_w_vec_main_),
     eigen_vector_main(eigen_vector_main_),  
     /////// nuisance
     adapt_delta_us(adapt_delta_us_),
     LR_us(LR_us_),
     eps_m_adam_us(eps_m_adam_us_),
     eps_v_adam_us(eps_v_adam_us_),
     tau_m_adam_us(tau_m_adam_us_),
     tau_v_adam_us(tau_v_adam_us_),
     eigen_max_us(eigen_max_us_),   
     index_us(index_us_),
     sqrt_M_us_vec(sqrt_M_us_vec_),
     snaper_m_vec_us(snaper_m_vec_us_),
     snaper_s_vec_us_empirical(snaper_s_vec_us_empirical_),
     snaper_w_vec_us(snaper_w_vec_us_),
     eigen_vector_us(eigen_vector_us_)   
     {} 
   
 };  
 
 
 
 
 
 
 
 
 //// struct for other function arguments to make function signitures more general  easier to manage
 //// the struct name becomes a return type. So can use as a return argument to functions.
 
//// we dont want to modify any of these so can use const & throughout the struct. 
struct  EHMC_Metric_struct { // all params in this struct are shared between all chains
   
   //// for main params
   Eigen::Matrix<double, -1, -1> M_dense_main; // using & here AND in the constructor (bit below) is very efficient but have to be careful when calling constructor 
   Eigen::Matrix<double, -1, -1> M_inv_dense_main;
   Eigen::Matrix<double, -1, -1> M_inv_dense_main_chol;
   Eigen::Matrix<double, -1, 1>  M_inv_main_vec;
   //// for nuisance params
   Eigen::Matrix<double, -1, 1>  M_inv_us_vec;
   Eigen::Matrix<double, -1, 1>  M_us_vec;
   Eigen::Matrix<double, -1, 1>  theta_hat_us_vec;
   
   std::string metric_shape_main;
   
   /////// constructor w/ eevrything (some can be empty)
   EHMC_Metric_struct(
     Eigen::Matrix<double, -1, -1>  M_dense_main_,
     Eigen::Matrix<double, -1, -1>  M_inv_dense_main_,
     Eigen::Matrix<double, -1, -1>  M_inv_dense_main_chol_,
     Eigen::Matrix<double, -1, 1>   M_inv_main_vec_,
     Eigen::Matrix<double, -1, 1>   M_inv_us_vec_,
     Eigen::Matrix<double, -1, 1>   M_us_vec_,
     Eigen::Matrix<double, -1, 1>   theta_hat_us_vec_,
     std::string  metric_shape_main_
   ) : 
     M_dense_main(M_dense_main_),
     M_inv_dense_main(M_inv_dense_main_),
     M_inv_dense_main_chol(M_inv_dense_main_chol_),
     M_inv_main_vec(M_inv_main_vec_),
     M_inv_us_vec(M_inv_us_vec_),
     M_us_vec(M_us_vec_),
     theta_hat_us_vec(theta_hat_us_vec_),
     metric_shape_main(metric_shape_main_)
   {}
   
}; 
 
 
 
 
 
 
 
 



struct ChunkSizeInfo {
  
        int chunk_size;
        int chunk_size_orig;
        int normal_chunk_size;
        int last_chunk_size;
        int n_total_chunks;
        int n_full_chunks;
        
};


// ChunkSizeInfo calculate_chunk_sizes(const int N,
//                                     const int vec_size,
//                                     const int desired_n_chunks) {
// 
//         ChunkSizeInfo info;
// 
//         if (desired_n_chunks == 1) {
// 
//               info.chunk_size = N;
//               info.chunk_size_orig = N;
//               info.normal_chunk_size = N;
//               info.last_chunk_size = N;
//               info.n_total_chunks = 1;
//               info.n_full_chunks = 1;
// 
//               return info;
// 
//         }
// 
//         const double N_double = static_cast<double>(N);
//         const double vec_size_double = static_cast<double>(vec_size);
//         const double desired_n_chunks_double = static_cast<double>(desired_n_chunks);
// 
//         info.normal_chunk_size = vec_size_double * std::floor(N_double / (vec_size_double * desired_n_chunks_double));
//         info.n_full_chunks = std::floor(N_double / static_cast<double>(info.normal_chunk_size));
//         info.last_chunk_size = N_double - (static_cast<double>(info.n_full_chunks) * static_cast<double>(info.normal_chunk_size));
// 
//         info.n_total_chunks = (info.last_chunk_size == 0) ? info.n_full_chunks : info.n_full_chunks + 1;
// 
//         info.chunk_size = info.normal_chunk_size;
//         info.chunk_size_orig = info.normal_chunk_size;
// 
//         return info;
// 
// }


// ChunkSizeInfo calculate_chunk_sizes(const int N,
//                                     const int vec_size,
//                                     const int desired_n_chunks) {
// 
//   ChunkSizeInfo info;
// 
//   if (desired_n_chunks == 1) {
// 
//     info.normal_chunk_size = (N / vec_size) * vec_size;  // round DOWN to multiple of vec_size
//     info.last_chunk_size = N - info.normal_chunk_size;
// 
//     if (info.last_chunk_size == 0) {
//       info.n_full_chunks = 1;
//       info.n_total_chunks = 1;
//     } else {
//       info.n_full_chunks = 1;
//       info.n_total_chunks = 2;
//     }
// 
//     info.chunk_size = info.normal_chunk_size;
//     info.chunk_size_orig = info.normal_chunk_size;
// 
//     return info;
// 
//   }
// 
//   const double N_double = static_cast<double>(N);
//   const double vec_size_double = static_cast<double>(vec_size);
//   const double desired_n_chunks_double = static_cast<double>(desired_n_chunks);
// 
//   info.normal_chunk_size = vec_size_double * std::floor(N_double / (vec_size_double * desired_n_chunks_double));
//   info.n_full_chunks = std::floor(N_double / static_cast<double>(info.normal_chunk_size));
//   info.last_chunk_size = N_double - (static_cast<double>(info.n_full_chunks) * static_cast<double>(info.normal_chunk_size));
// 
//   info.n_total_chunks = (info.last_chunk_size == 0) ? info.n_full_chunks : info.n_full_chunks + 1;
// 
//   info.chunk_size = info.normal_chunk_size;
//   info.chunk_size_orig = info.normal_chunk_size;
// 
//   return info;
// 
// }

inline ChunkSizeInfo calculate_chunk_sizes(const int N, 
                                           const int vec_size, 
                                           const int desired_n_chunks) {
  
        ChunkSizeInfo info;
        
        const int effective_chunks = std::max(desired_n_chunks, 1);
        
        info.normal_chunk_size = vec_size * ((N / vec_size) / effective_chunks);
        
        if (info.normal_chunk_size == 0) {
          //// Keep the existing SIMD packet size, without clipping the requested number of chunks.
          //// A sub-packet request must never collapse to a whole-data chunk.
          if (N < vec_size) {
            //// N < vec_size, everything goes through scalar
            info.n_full_chunks = 0;
            info.last_chunk_size = N;
            info.n_total_chunks = 1;
            info.chunk_size = N;
            info.chunk_size_orig = N;
            return info;
          }
          info.normal_chunk_size = vec_size;
        }
        
        info.n_full_chunks = N / info.normal_chunk_size;
        info.last_chunk_size = N - (info.n_full_chunks * info.normal_chunk_size);
        info.n_total_chunks = (info.last_chunk_size == 0) ? info.n_full_chunks : info.n_full_chunks + 1;
        
        info.chunk_size = info.normal_chunk_size;
        info.chunk_size_orig = info.normal_chunk_size;
        
        return info;
  
}



// ChunkSizeInfo calculate_chunk_sizes(const int N, 
//                                     const int vec_size, 
//                                     const int desired_n_chunks) {
//   
//       ChunkSizeInfo info;
//       
//       const int effective_chunks = std::max(desired_n_chunks, 1);
//       
//       info.normal_chunk_size = vec_size * (N / (vec_size * effective_chunks));
//       
//       if (info.normal_chunk_size == 0) {
//         // N too small for even one SIMD-aligned chunk
//         info.normal_chunk_size = N;
//         info.n_full_chunks = 0;
//         info.last_chunk_size = N;
//         info.n_total_chunks = 1;
//       } else {
//         info.n_full_chunks = N / info.normal_chunk_size;
//         info.last_chunk_size = N - (info.n_full_chunks * info.normal_chunk_size);
//         info.n_total_chunks = (info.last_chunk_size == 0) ? info.n_full_chunks : info.n_full_chunks + 1;
//       }
//       
//       info.chunk_size = info.normal_chunk_size;
//       info.chunk_size_orig = info.normal_chunk_size;
//       
//       return info;
//       
// }


// 
// 
// 
// 
// struct LC_MVP_workspace_struct {
//   
//   // Constructors
//   LC_MVP_workspace_struct() = default;
//   
//   LC_MVP_workspace_struct(int chunk_size, 
//                           int n_tests, 
//                           int n_class,
//                           int n_covariates_max,
//                           int n_corrs, 
//                           int n_covariates_total) {
//     
//           allocate(chunk_size, 
//                    n_tests, 
//                    n_class, 
//                    n_covariates_max, 
//                    n_corrs, 
//                    n_covariates_total);
//     
//   }
//   
//   void reset() {
//         
//         // // First restore sizes if they were shrunk by last-chunk resize
//         if (is_allocated && y1_log_prob.rows() != allocated_chunk_size) {
//           
//               allocate(allocated_chunk_size, 
//                        stored_n_tests, 
//                        stored_n_class,
//                        stored_n_covariates_max, 
//                        stored_n_corrs, 
//                        stored_n_covariates_total);
//                     
//               return;  // allocate already zeros everything
//           
//         }
//         
//   }
//   
//   void reset_sizes() {
//     if (is_allocated && y1_log_prob.rows() != allocated_chunk_size) {
//       restore_sizes();
//     }
//   }
//   
//   //// Always size 2 — 1-class model just uses [0]
//   ///////////////////////////////////////////////
//   std::array<Eigen::Matrix<double, -1, -1>, 2> Z_std_norm;
//   std::array<Eigen::Matrix<double, -1, -1>, 2> Bound_Z;
//   std::array<Eigen::Matrix<double, -1, -1>, 2> Bound_U_Phi_Bound_Z;
//   std::array<Eigen::Matrix<double, -1, -1>, 2> prob;
//   std::array<Eigen::Matrix<double, -1, -1>, 2> Phi_Z;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> y1_log_prob;
//   Eigen::Matrix<double, -1, -1> phi_Z_recip;
//   Eigen::Matrix<double, -1, -1> phi_Bound_Z;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> u_grad_array_CM_chunk;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> common_grad_term_1;
//   Eigen::Matrix<double, -1, -1> y_sign_chunk_times_phi_Bound_Z_x_L_Omega_diag_recip;
//   Eigen::Matrix<double, -1, -1> y_m_ysign_x_u_array_times_phi_Z_times_phi_Bound_Z_times_L_Omega_diag_recip;
//   Eigen::Matrix<double, -1, -1> prob_rowwise_prod_temp;
//   Eigen::Matrix<double, -1, -1> prob_recip_rowwise_prod_temp;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, 1> prod_container_or_inc_array;
//   Eigen::Matrix<double, -1, 1> derivs_chain_container_vec;
//   Eigen::Matrix<double, -1, 1> prob_rowwise_prod_temp_all;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> grad_prob;
//   Eigen::Matrix<double, -1, -1> z_grad_term;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> y_chunk;
//   Eigen::Matrix<double, -1, -1> u_array;
//   Eigen::Matrix<double, -1, -1> y_sign;
//   Eigen::Matrix<double, -1, -1> y_m_y_sign_x_u;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> u_grad_array_CM_chunk_block;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, 1> u_unc_vec_chunk;
//   Eigen::Matrix<double, -1, 1> u_vec_chunk;
//   Eigen::Matrix<double, -1, 1> du_wrt_duu_chunk;
//   Eigen::Matrix<double, -1, 1> d_J_wrt_duu_chunk;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> lp_array;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, 1> prob_n;
//   Eigen::Matrix<double, -1, 1> prob_n_recip;
//   Eigen::Matrix<double, -1, 1> log_sum_result;
//   Eigen::Matrix<double, -1, 1> container_max_logs;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, 1> rowwise_log_sum;
//   Eigen::Matrix<double, -1, 1> rowwise_prod;
//   Eigen::Matrix<double, -1, 1> rowwise_sum;
//   Eigen::Matrix<double, -1, 1> log_lik_chunk;
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> prob_recip;
//   ///////////////////////////////////////////////
//   std::vector<Eigen::Matrix<double, -1, -1>> Upper_Bound_Z;        // for ordinal (MVOP) - (chunk_size × n_tests)
//   ///////////////////////////////////////////////
//   Eigen::Matrix<double, -1, -1> phi_Upper_Bound_Z;    // for ordinal (MVOP) - (chunk_size × n_tests)
//   Eigen::Matrix<double, -1, -1> dphi_over_L;          // for ordinal (MVOP) - (chunk_size × n_tests)
//   Eigen::Matrix<double, -1, -1> dZ_dmu_neg;           // for ordinal (MVOP) - (chunk_size × n_tests)
//   
//   // ---- tracking ----
//   bool is_allocated = false;
//   int allocated_chunk_size = 0;
//   
//   int stored_n_tests = 0;
//   int stored_n_class = 0;
//   int stored_n_covariates_max = 0;
//   int stored_n_corrs = 0;
//   int stored_n_covariates_total = 0;
//   
//   void allocate(int chunk_size,
//                 int n_tests, 
//                 int n_class, 
//                 int n_covariates_max,
//                 int n_corrs, 
//                 int n_covariates_total) {
//     
//             stored_n_tests = n_tests;
//             stored_n_class = n_class;
//             stored_n_covariates_max = n_covariates_max;
//             stored_n_corrs = n_corrs;
//             stored_n_covariates_total = n_covariates_total;
// 
//             const int dim_choose_2 = n_tests * (n_tests - 1) / 2;
//             
//             ////////////////////////////////////////////////
//             Z_std_norm =          array_of_mats<double, 2>(chunk_size, n_tests);
//             Bound_Z =             array_of_mats<double, 2>(chunk_size, n_tests);
//             Bound_U_Phi_Bound_Z = array_of_mats<double, 2>(chunk_size, n_tests);
//             prob =                array_of_mats<double, 2>(chunk_size, n_tests);
//             Phi_Z =               array_of_mats<double, 2>(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             y1_log_prob =            Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             phi_Z_recip =            Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             phi_Bound_Z =            Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             u_grad_array_CM_chunk =  Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             common_grad_term_1 =     Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             y_sign_chunk_times_phi_Bound_Z_x_L_Omega_diag_recip = Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             y_m_ysign_x_u_array_times_phi_Z_times_phi_Bound_Z_times_L_Omega_diag_recip = Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             prob_rowwise_prod_temp =         Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             prob_recip_rowwise_prod_temp =   Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             prod_container_or_inc_array =  Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             derivs_chain_container_vec =   Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             prob_rowwise_prod_temp_all =   Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             ////////////////////////////////////////////////
//             grad_prob =              Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             z_grad_term =            Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             y_chunk =                Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             u_array =                Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             y_sign =                 Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             y_m_y_sign_x_u =         Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             u_grad_array_CM_chunk_block = Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             u_unc_vec_chunk =    Eigen::Matrix<double, -1, 1>::Zero(chunk_size * n_tests);
//             u_vec_chunk =        Eigen::Matrix<double, -1, 1>::Zero(chunk_size * n_tests);
//             du_wrt_duu_chunk =   Eigen::Matrix<double, -1, 1>::Zero(chunk_size * n_tests);
//             d_J_wrt_duu_chunk =  Eigen::Matrix<double, -1, 1>::Zero(chunk_size * n_tests);
//             ////////////////////////////////////////////////
//             lp_array =               Eigen::Matrix<double, -1, -1>::Zero(chunk_size, 2);
//             ////////////////////////////////////////////////
//             prob_n =                       Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             prob_n_recip =                 Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             log_sum_result =               Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             container_max_logs =           Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             ////////////////////////////////////////////////
//             rowwise_log_sum =              Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             rowwise_prod =                 Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             rowwise_sum =                  Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             log_lik_chunk =                Eigen::Matrix<double, -1, 1>::Zero(chunk_size);
//             ////////////////////////////////////////////////
//             prob_recip =             Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests);
//             ////////////////////////////////////////////////
//             Upper_Bound_Z     = vec_of_mats<double>(chunk_size, n_tests, 2); // ordinal-only
//             ////////////////////////////////////////////////
//             phi_Upper_Bound_Z = Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests); // ordinal-only
//             dphi_over_L       = Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests); // ordinal-only
//             dZ_dmu_neg        = Eigen::Matrix<double, -1, -1>::Zero(chunk_size, n_tests); // ordinal-only
//             ////////////////////////////////////////////////
//         
//             is_allocated = true;
//             allocated_chunk_size = chunk_size;
//     
//   }
//   
//   void restore_sizes() {
//             
//             ////////////////////////////////////////////////
//             for (int c = 0; c < 2; c++) {
//               Z_std_norm[c].resize(allocated_chunk_size, stored_n_tests);
//               Bound_Z[c].resize(allocated_chunk_size, stored_n_tests);
//               Bound_U_Phi_Bound_Z[c].resize(allocated_chunk_size, stored_n_tests);
//               prob[c].resize(allocated_chunk_size, stored_n_tests);
//               Phi_Z[c].resize(allocated_chunk_size, stored_n_tests);
//             }
//             ////////////////////////////////////////////////
//             y1_log_prob.resize(allocated_chunk_size, stored_n_tests);
//             phi_Z_recip.resize(allocated_chunk_size, stored_n_tests);
//             phi_Bound_Z.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             u_grad_array_CM_chunk.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             common_grad_term_1.resize(allocated_chunk_size, stored_n_tests);
//             y_sign_chunk_times_phi_Bound_Z_x_L_Omega_diag_recip.resize(allocated_chunk_size, stored_n_tests);
//             y_m_ysign_x_u_array_times_phi_Z_times_phi_Bound_Z_times_L_Omega_diag_recip.resize(allocated_chunk_size, stored_n_tests);
//             prob_rowwise_prod_temp.resize(allocated_chunk_size, stored_n_tests);
//             prob_recip_rowwise_prod_temp.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             prod_container_or_inc_array.resize(allocated_chunk_size);
//             derivs_chain_container_vec.resize(allocated_chunk_size);
//             prob_rowwise_prod_temp_all.resize(allocated_chunk_size);
//             ////////////////////////////////////////////////
//             grad_prob.resize(allocated_chunk_size, stored_n_tests);
//             z_grad_term.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             y_chunk.resize(allocated_chunk_size, stored_n_tests);
//             u_array.resize(allocated_chunk_size, stored_n_tests);
//             y_sign.resize(allocated_chunk_size, stored_n_tests);
//             y_m_y_sign_x_u.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             u_grad_array_CM_chunk_block.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             u_unc_vec_chunk.resize(allocated_chunk_size * stored_n_tests);
//             u_vec_chunk.resize(allocated_chunk_size * stored_n_tests);
//             du_wrt_duu_chunk.resize(allocated_chunk_size * stored_n_tests);
//             d_J_wrt_duu_chunk.resize(allocated_chunk_size * stored_n_tests);
//             ////////////////////////////////////////////////
//             lp_array.resize(allocated_chunk_size, 2);
//             ////////////////////////////////////////////////
//             prob_n.resize(allocated_chunk_size);
//             prob_n_recip.resize(allocated_chunk_size);
//             log_sum_result.resize(allocated_chunk_size);
//             container_max_logs.resize(allocated_chunk_size);
//             ////////////////////////////////////////////////
//             rowwise_log_sum.resize(allocated_chunk_size);
//             rowwise_prod.resize(allocated_chunk_size);
//             rowwise_sum.resize(allocated_chunk_size);
//             log_lik_chunk.resize(allocated_chunk_size);
//             ////////////////////////////////////////////////
//             prob_recip.resize(allocated_chunk_size, stored_n_tests);
//             ////////////////////////////////////////////////
//             for (int c = 0; c < 2; c++) {
//                Upper_Bound_Z[c].resize(allocated_chunk_size, stored_n_tests);
//             }
//             ////////////////////////////////////////////////
//             phi_Upper_Bound_Z.resize(allocated_chunk_size, stored_n_tests);
//             dphi_over_L.resize(allocated_chunk_size, stored_n_tests);
//             dZ_dmu_neg.resize(allocated_chunk_size, stored_n_tests);
//     
//   } 
//   
// };
// 
// 
// 












#ifdef NICOSTAN_WITH_BUILTINS
#include <BayesMVP/model_workspace.hpp>
#else
//// External Stan models never allocate a built-in likelihood workspace.
//// Preserve the established evaluator signature and worker ownership contract.
struct LC_MVP_workspace_struct {
    chain_runtime_workspace_holder_t chain_runtime_ws;
    bool sealed = false;
    LC_MVP_workspace_struct() = default;
    LC_MVP_workspace_struct(int, int, int, int, int, int) {}
    void allocate(int, int, int, int, int, int) {}
};
#endif

inline chain_runtime_workspace_t& fn_chain_runtime_workspace(
    std::vector<LC_MVP_workspace_struct>& ws_structs) {

      if (__builtin_expect(ws_structs.empty(), 0)) {
            ws_structs.resize(1);
      }
      return ws_structs[0].chain_runtime_ws.get();

}






















