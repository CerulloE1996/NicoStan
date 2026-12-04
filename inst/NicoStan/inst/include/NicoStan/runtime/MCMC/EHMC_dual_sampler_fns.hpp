
#pragma once
 

#include <cstring>
#include <random>
#include <limits>
#include <memory>
#include <Eigen/Dense>
#include <unsupported/Eigen/SpecialFunctions>
#include "EHMC_dual_flow_kick_flow_fns.hpp"
#include <NicoStan/runtime/general_functions/the_TBB_arena_of_each_chain.hpp>
#include <NicoStan/runtime/general_functions/chunk_local_leapfrog_step_of_the_nuisance_block.hpp>
//// (the one scalar sine of the A = I rotation, diffusion_rotation_A_equals_identity = TRUE only)
#include <NicoSIMD/stan_external_sin.hpp>
#include <algorithm>
#include <vector>
 
 
 
 

 
 
 
inline  void leapfrog_integrator_dense_M_standard_HMC_dual_InPlace(           Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                                     Eigen::Matrix<double, -1, 1> &velocity_us_vec_proposed_ref,
                                                                                     Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                                     Eigen::Matrix<double, -1, 1> &theta_us_vec_proposed_ref,
                                                                                     Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                                     const Eigen::Matrix<double, -1, 1> &theta_main_vec_initial_ref,
                                                                                     const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                                     const Eigen::Matrix<double, -1, -1> &M_inv_dense_main,
                                                                                     const Eigen::Matrix<double, -1, 1> &M_inv_us_vec,
                                                                                     const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                                     const int L_ii, // Number of leapfrog steps
                                                                                     const double eps,
                                                                                     const std::string &Model_type,
                                                                                     const bool force_autodiff,
                                                                                     const bool force_PartialLog,
                                                                                     const bool multi_attempts,
                                                                                     const std::string &grad_option,
                                                                                     const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                                     const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                                     std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                                     const int n_threads_WCP,
                                                                                     std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                        const std::string,
                                                                                                        const bool,
                                                                                                        const bool,
                                                                                                        const bool,
                                                                                                        const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                        const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                        const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                        const std::string,
                                                                                                        const Model_fn_args_struct &,
                                                                                                        const Stan_model_struct &,
                                                                                                        std::vector<LC_MVP_workspace_struct> &,
                                                                                                        const int &)> fn_lp_grad_InPlace
                                                                                                 
 ) {
   
               const int N = Model_args_as_cpp_struct.N;
               const int n_nuisance =  Model_args_as_cpp_struct.n_nuisance;
               const int n_params_main = Model_args_as_cpp_struct.n_params_main;
               const int n_params = n_params_main + n_nuisance;
               
               const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place (no copy)
               
               //// opening half kick of the main params, once before the first step (the interior main kicks are fused below:
               //// L+1 dense products a trajectory, not 2L)
               if (L_ii > 0) {
                         Eigen::Matrix<double, -1, 1>& M_inv_times_grad_main = fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector;   //// (the product into the chain runtime workspace's vector, made before sampling)
                         M_inv_times_grad_main.noalias() = M_inv_dense_main * grad_main;
                         velocity_main_vec_proposed_ref += (0.5 * eps) * M_inv_times_grad_main;
               }

               for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }

                         // Update velocity (first half step) - nuisance params
                         velocity_us_vec_proposed_ref.array() += (0.5 * eps * lp_and_grad_outs.segment(1, n_nuisance).array()  * M_inv_us_vec.array());
                         
                         //// update params by full step - main params
                         theta_main_vec_proposed_ref.array()  +=  eps *     velocity_main_vec_proposed_ref.array() ;
                         //// update params by full step - nuisance params
                         theta_us_vec_proposed_ref.array()  +=  eps *     velocity_us_vec_proposed_ref.array() ;
                         
                         //// Update lp and gradients
                         fn_lp_grad_InPlace(lp_and_grad_outs, 
                                            Model_type, force_autodiff, force_PartialLog, multi_attempts,
                                            theta_main_vec_proposed_ref, 
                                            theta_us_vec_proposed_ref,
                                            y_ref,
                                            grad_option, 
                                            Model_args_as_cpp_struct, //MVP_workspace,
                                            Stan_model_as_cpp_struct, 
                                            LC_MVP_ws_structs,
                                            n_threads_WCP);
                         if (!std::isfinite(lp_and_grad_outs(0))) return; 
                         //// grad_main =  ( lp_and_grad_outs.segment(1 + n_nuisance, n_params_main).array()).matrix();   (grad_main is a view now)
                         
                         //// closing half kick of the main params fused with the next step's opening half kick: a full kick, and a half kick after the last step
                         { Eigen::Matrix<double, -1, 1>& M_inv_times_grad_main = fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector; M_inv_times_grad_main.noalias() = M_inv_dense_main * grad_main; velocity_main_vec_proposed_ref += ((l + 1 < L_ii) ? eps : (0.5 * eps)) * M_inv_times_grad_main; }   //// (the product into the chain runtime workspace's vector, made before sampling)
                         // Update velocity (first half step) - nuisance params
                         velocity_us_vec_proposed_ref.array() += (0.5 * eps * lp_and_grad_outs.segment(1, n_nuisance).array()  * M_inv_us_vec.array());
                 
               } // End of leapfrog steps 
                                       
 }
 
 
 
 
 
 
 
 
 
 inline  void leapfrog_integrator_diag_M_standard_HMC_dual_InPlace(     Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                               Eigen::Matrix<double, -1, 1> &velocity_us_vec_proposed_ref,
                                                                               Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                               Eigen::Matrix<double, -1, 1> &theta_us_vec_proposed_ref,
                                                                               Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                               const Eigen::Matrix<double, -1, 1> &theta_main_vec_initial_ref,
                                                                               const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                               const Eigen::Matrix<double, -1, 1> &M_inv_main_vec,
                                                                               const Eigen::Matrix<double, -1, 1> &M_inv_us_vec,
                                                                               const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                               const int L_ii, // Number of leapfrog steps
                                                                               const double eps,
                                                                               const std::string &Model_type,
                                                                               const bool force_autodiff,
                                                                               const bool force_PartialLog,
                                                                               const bool multi_attempts,
                                                                               const std::string &grad_option,
                                                                               const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                               const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                               std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                               const int n_threads_WCP,
                                                                               std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                  const std::string,
                                                                                                  const bool,
                                                                                                  const bool,
                                                                                                  const bool,
                                                                                                  const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                  const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                  const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                  const std::string,
                                                                                                  const Model_fn_args_struct &,
                                                                                                  const Stan_model_struct &,
                                                                                                  std::vector<LC_MVP_workspace_struct> &,
                                                                                                  const int &)> fn_lp_grad_InPlace
                                                                                 
 ) {
   
       const int N = Model_args_as_cpp_struct.N;
       const int n_nuisance =  Model_args_as_cpp_struct.n_nuisance;
       const int n_params_main = Model_args_as_cpp_struct.n_params_main;
       const int n_params = n_params_main + n_nuisance;
       
       const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place (no copy)
       
       for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }
         
             //// Update velocity (first half step) and params by full step - main params, in ONE pass, block by block
             //// (values_per_block_of_the_nuisance_pass_on_the_WCP_threads values, in the L1 between the two
             //// expressions), the first step only: from the second step on they are made in the pass after the
             //// previous step's gradient, below. The same Eigen expressions, value by value, as the two passes; the
             //// nuisance half step between them reads none of the main values.
             // velocity_main_vec_proposed_ref.array() +=  ( 0.5 * eps * M_inv_main_vec.array() *  grad_main.array() ).array() ;
             // theta_main_vec_proposed_ref.array()  +=  eps *     velocity_main_vec_proposed_ref.array() ;
             if (l == 0) {
                   const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
                   for (int first = 0; first < n_params_main; first += block) {
                         const int n = std::min(block, n_params_main - first);
                         velocity_main_vec_proposed_ref.segment(first, n).array() +=
                               ( 0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array() ).array() ;
                         theta_main_vec_proposed_ref.segment(first, n).array()  +=
                               eps *     velocity_main_vec_proposed_ref.segment(first, n).array() ;
                   }
             }
             // Update velocity (first half step) - nuisance params
             velocity_us_vec_proposed_ref.array() += (0.5 * eps * lp_and_grad_outs.segment(1, n_nuisance).array()  * M_inv_us_vec.array());

             //// update params by full step - nuisance params
             theta_us_vec_proposed_ref.array()  +=  eps *     velocity_us_vec_proposed_ref.array() ;
             
             //// Update lp and gradients
             fn_lp_grad_InPlace(lp_and_grad_outs,
                                Model_type, force_autodiff, force_PartialLog, multi_attempts,
                                theta_main_vec_proposed_ref, theta_us_vec_proposed_ref, y_ref, grad_option,
                                Model_args_as_cpp_struct, //MVP_workspace,
                                Stan_model_as_cpp_struct,
                                LC_MVP_ws_structs,
                                n_threads_WCP);
             if (!std::isfinite(lp_and_grad_outs(0))) return;
             //// grad_main =  ( lp_and_grad_outs.segment(1 + n_nuisance, n_params_main).array()).matrix();   (grad_main is a view now)
             
             //// Update velocity (second half step) and, but after the last step, the next step's first half step and
             //// full step - main params, in ONE pass, block by block: the same Eigen expressions, value by value, as
             //// the three passes, so each step reads v, M_inv, g and theta and writes v and theta once (48 bytes per
             //// main parameter, where the passes moved 88). The nuisance half step after it reads none of the main
             //// values.
             // velocity_main_vec_proposed_ref.array() +=  ( 0.5 * eps * M_inv_main_vec.array() *  grad_main.array() ).array() ;
             {
                   const bool next_step_follows = (l + 1 < L_ii);
                   const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
                   for (int first = 0; first < n_params_main; first += block) {
                         const int n = std::min(block, n_params_main - first);
                         velocity_main_vec_proposed_ref.segment(first, n).array() +=
                               ( 0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array() ).array() ;
                         if (next_step_follows) {
                               velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                     ( 0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array() ).array() ;
                               theta_main_vec_proposed_ref.segment(first, n).array()  +=
                                     eps *     velocity_main_vec_proposed_ref.segment(first, n).array() ;
                         }
                   }
             }
             // Update velocity (first half step) - nuisance params
             velocity_us_vec_proposed_ref.array() += (0.5 * eps * lp_and_grad_outs.segment(1, n_nuisance).array()  * M_inv_us_vec.array());
         
       } // End of leapfrog steps 
   
 }


 
 
 
 
 
  
 
template<typename T = RNG_TYPE_dqrng>
inline  void                         fn_standard_HMC_dual_single_iter_InPlace_process(    HMCResult &result_input,
                                                                                                 T &rng_main,
                                                                                                 T &rng_nuisance,
                                                                                                 const std::string &Model_type,
                                                                                                 const bool  force_autodiff,
                                                                                                 const bool  force_PartialLog,
                                                                                                 const bool  multi_attempts,
                                                                                                 const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                                                 const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                                                 EHMC_fn_args_struct  &EHMC_args_as_cpp_struct, /// pass by ref. to modify (???)
                                                                                                 const EHMC_Metric_struct   &EHMC_Metric_struct_as_cpp_struct,
                                                                                                 const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                                                 std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                                                 const int n_threads_WCP,
                                                                                                 const bool swap_the_state
) {


    //// important params
    const int N = Model_args_as_cpp_struct.N;
    const int n_nuisance =  Model_args_as_cpp_struct.n_nuisance;
    const int n_params_main = Model_args_as_cpp_struct.n_params_main;
    const int n_params = n_params_main + n_nuisance;
  
    const std::string grad_option = "all";
     
    const std::string metric_shape_main = EHMC_Metric_struct_as_cpp_struct.metric_shape_main;
    
    double U_x_initial =  0.0 ; 
    double U_x_prop =  0.0 ; 
    double log_posterior_prop =  0.0 ; 
    double log_posterior_0  =   0.0 ;   
    double log_ratio = 0.0;
    double energy_old = 0.0;
    double energy_new = 0.0;
    
    //// result_input.store_current_state(); // sets initial theta and velocity to current theta and velocity
    result_input.main_theta_vec_0() =  result_input.main_theta_vec();
    result_input.us_theta_vec_0() =    result_input.us_theta_vec();

  {

      { /// draw velocity for main:
          //// (the standard normals are drawn into main_velocity_vec_proposed(), which is set to main_velocity_0_vec() below before any read: no new vector)
          generate_random_std_norm_vec_InPlace(result_input.main_velocity_vec_proposed(), rng_main);
          if (metric_shape_main == "dense") result_input.main_velocity_0_vec().noalias()  = EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main_chol * result_input.main_velocity_vec_proposed();
          if (metric_shape_main == "diag")  result_input.main_velocity_0_vec().array() = result_input.main_velocity_vec_proposed().array() *  (EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec).array().sqrt() ;
      }
      { /// draw velocity for nuisance:
          //// (the standard normals are drawn into us_velocity_0_vec() itself, then scaled in place: no new vector)
          generate_random_std_norm_vec_InPlace(result_input.us_velocity_0_vec(), rng_nuisance);
          result_input.us_velocity_0_vec().array() *= (EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec).array().sqrt();
      }

    {
 
      { 
        
      try {
        
        result_input.main_velocity_vec_proposed()  =   result_input.main_velocity_0_vec(); // set to initial velocity
        result_input.main_theta_vec_proposed() =       result_input.main_theta_vec_0();   // set to initial theta   
        result_input.us_velocity_vec_proposed()  =   result_input.us_velocity_0_vec(); // set to initial velocity
        result_input.us_theta_vec_proposed() =       result_input.us_theta_vec_0();   // set to initial theta 

          //// ---------------------------------------------------------------------------------------------------------------///    Perform L leapfrogs   ///-----------------------------------------
          if (EHMC_args_as_cpp_struct.tau_main < EHMC_args_as_cpp_struct.eps_main) { 
            EHMC_args_as_cpp_struct.tau_main = EHMC_args_as_cpp_struct.eps_main; 
          }
          //
          //// burn-in with share_tau_ii_across_chains: tau_main_ii was set (identically for every chain) by the burn-in worker
          if (!EHMC_args_as_cpp_struct.randomize_tau) {
            EHMC_args_as_cpp_struct.tau_main_ii = EHMC_args_as_cpp_struct.tau_main;
          } else if (!EHMC_args_as_cpp_struct.use_given_tau_main_ii) {
            EHMC_args_as_cpp_struct.tau_main_ii = fn_generate_burnin_tau_ii(LC_MVP_ws_structs, EHMC_args_as_cpp_struct.tau_main,
                                                                            rng_main,
                                                                            true);
          }
          if (EHMC_args_as_cpp_struct.tau_main_ii < EHMC_args_as_cpp_struct.eps_main) { 
            EHMC_args_as_cpp_struct.tau_main_ii = EHMC_args_as_cpp_struct.eps_main; 
          }
          //
          const int L_ii = fn_number_of_leapfrog_steps_from_tau_eps_and_max_L(
              EHMC_args_as_cpp_struct.tau_main_ii,
              EHMC_args_as_cpp_struct.eps_main,
              EHMC_args_as_cpp_struct.max_L);
          EHMC_args_as_cpp_struct.L_main_ii = L_ii;  //// recorded per iteration with debug = TRUE
          
          
          //// initial lp  
          fn_lp_grad_InPlace( result_input.lp_and_grad_outs(),
                              Model_type,
                              force_autodiff,
                              force_PartialLog,
                              multi_attempts,
                              result_input.main_theta_vec(),
                              result_input.us_theta_vec(),
                              y_ref,
                              grad_option,
                              Model_args_as_cpp_struct,
                              Stan_model_as_cpp_struct,
                              LC_MVP_ws_structs,
                              n_threads_WCP);
          
          log_posterior_0 =  result_input.lp_and_grad_outs()(0);
          U_x_initial = - log_posterior_0; //// initial energy

          result_input.lp_and_grad_outs_0() = result_input.lp_and_grad_outs(); // ----
          
          /////////  do leapfrogs for ALL parameters
          if (metric_shape_main == "dense") {
                                                                                                 
                 leapfrog_integrator_dense_M_standard_HMC_dual_InPlace(     result_input.main_velocity_vec_proposed(), 
                                                                            result_input.us_velocity_vec_proposed(), 
                                                                            result_input.main_theta_vec_proposed(), 
                                                                            result_input.us_theta_vec_proposed(), 
                                                                            result_input.lp_and_grad_outs(), 
                                                                            result_input.main_theta_vec(),
                                                                            result_input.us_theta_vec(),
                                                                            EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main,
                                                                            EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec,
                                                                            y_ref,
                                                                            L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                            Model_type, 
                                                                            force_autodiff, force_PartialLog, multi_attempts, 
                                                                            grad_option,
                                                                            Model_args_as_cpp_struct, 
                                                                            Stan_model_as_cpp_struct,
                                                                            LC_MVP_ws_structs,
                                                                            n_threads_WCP,
                                                                            fn_lp_grad_InPlace);
            
          } else if (metric_shape_main == "diag") {
            
                leapfrog_integrator_diag_M_standard_HMC_dual_InPlace(      result_input.main_velocity_vec_proposed(),
                                                                           result_input.us_velocity_vec_proposed(),
                                                                           result_input.main_theta_vec_proposed(),
                                                                           result_input.us_theta_vec_proposed(),
                                                                           result_input.lp_and_grad_outs(),
                                                                           result_input.main_theta_vec(),
                                                                           result_input.us_theta_vec(),
                                                                           EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec,
                                                                           EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec,
                                                                           y_ref,
                                                                           L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                           Model_type, 
                                                                           force_autodiff, force_PartialLog, multi_attempts, 
                                                                           grad_option,
                                                                           Model_args_as_cpp_struct, 
                                                                           Stan_model_as_cpp_struct,
                                                                           LC_MVP_ws_structs,
                                                                           n_threads_WCP,
                                                                           fn_lp_grad_InPlace);
            
          }
 
          
          // /// proposed lp  
          log_posterior_prop =  result_input.lp_and_grad_outs()(0);
          if (EHMC_args_as_cpp_struct.record_kinetic_energy_tau_derivatives) result_input.record_kinetic_energy_rate_main();
          U_x_prop = - log_posterior_prop; // initial energy
        
          //////////////////////////////////////////////////////////////////    M-H acceptance step  (i.e, Accept/Reject step)
          if (metric_shape_main == "dense") {
       
                  //// (v' M v below is summed coefficient by coefficient: no 1 x n row vector is made)
                  energy_old = U_x_initial ;
                  energy_old  +=  0.5 * (result_input.main_velocity_0_vec().asDiagonal() * EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_0_vec().asDiagonal()).sum() ; // for main
                  //// for nuisance:
                  energy_old  +=  0.5 * (  result_input.us_velocity_0_vec().array()  *  result_input.us_velocity_0_vec().array() * ( EHMC_Metric_struct_as_cpp_struct.M_us_vec ).array() ).sum() ;  
                
                  //// (v' M v below is summed coefficient by coefficient: no 1 x n row vector is made)
                  energy_new  =  U_x_prop;
                  energy_new  +=  0.5 * (result_input.main_velocity_vec_proposed().asDiagonal() * EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_vec_proposed().asDiagonal()).sum() ; // for main
                  //// for nuisance:
                  energy_new  +=  0.5 * (result_input.us_velocity_vec_proposed().array() * result_input.us_velocity_vec_proposed().array() * (EHMC_Metric_struct_as_cpp_struct.M_us_vec ).array() ).sum();  
        
                  log_ratio = - energy_new + energy_old;
              
          } else if (metric_shape_main == "diag") {
            
                  energy_old = U_x_initial ;
                  //// for main:
                  energy_old  +=  0.5 * (result_input.main_velocity_0_vec().array() * result_input.main_velocity_0_vec().array() * (stan::math::inv(EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec).array()).array()).sum(); 
                  //// for nuisance:
                  energy_old  +=  0.5 * (result_input.us_velocity_0_vec().array() * result_input.us_velocity_0_vec().array() * (EHMC_Metric_struct_as_cpp_struct.M_us_vec).array()).sum() ; 
                  
                  energy_new  =  U_x_prop;  
                  //// for main:
                  energy_new  +=  0.5 * (result_input.main_velocity_vec_proposed().array() * result_input.main_velocity_vec_proposed().array() * (stan::math::inv(EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec).array()).array()).sum(); 
                  //// for nuisance:
                  energy_new  +=  0.5 * (result_input.us_velocity_vec_proposed().array() * result_input.us_velocity_vec_proposed().array() * (EHMC_Metric_struct_as_cpp_struct.M_us_vec).array() ).sum(); 
                  
                  log_ratio = - energy_new + energy_old; 
            
          }
 
        if  (check_divergence(log_ratio, result_input) == true)    { /// if main_div, reject proposal 
            
                    //// if  div, reject proposal 
                    result_input.main_div() = 1;  
                    result_input.main_p_jump() = 0.0;
                    result_input.main_energy_change() = std::numeric_limits<double>::infinity();
                    result_input.us_div() = 1;
                    result_input.us_p_jump() = 0.0;
                    result_input.reject_proposal_main(swap_the_state, true);  // # reject proposal
                    result_input.reject_proposal_us(swap_the_state, false);  // # reject proposal
        
          
        }  else {  // if no main_div, carry on with MH step 
          
                    result_input.main_div() = 0;
                    result_input.main_p_jump() = std::min(1.0, stan::math::exp(log_ratio));
                    result_input.main_energy_change() = - log_ratio;
                    result_input.us_div()   = 0;
                    result_input.us_p_jump() =   std::min(1.0, stan::math::exp(log_ratio));
                    
                    const double rand_unif = generate_random_std_uniform(rng_main);
                    const double log_rand_unif = stan::math::log(rand_unif);

                    if  (log_rand_unif > log_ratio)   {  // # reject proposal
                          result_input.reject_proposal_main(swap_the_state, true);  // # reject proposal
                          result_input.reject_proposal_us(swap_the_state, false);  // # reject proposal
                    } else {   // # accept proposal
                          result_input.accept_proposal_main(swap_the_state, false);  // # accept proposal
                          result_input.accept_proposal_us(swap_the_state);  // # accept proposal
                    }
 
                
        }

      } catch (...) {
            //// (a diagnostic: the message of the first failed gradient of this chain, written to stderr; the
            ////  failure is recorded below as before; message_of_the_first_failed_gradient_of_each_chain.hpp)
            try {
                  throw;
            } catch (const std::exception &failed_gradient) {
                  fn_write_the_message_of_the_first_failed_gradient_of_this_chain(
                        LC_MVP_ws_structs,
                        "main and nuisance parameters, standard HMC",
                        failed_gradient.what());
                  if (failed_gradient.what() != nullptr
                      && std::strstr(
                             failed_gradient.what(),
                             "auto-chunking") != nullptr) {
                        throw;
                  }
            } catch (...) {
                  fn_write_the_message_of_the_first_failed_gradient_of_this_chain(
                        LC_MVP_ws_structs,
                        "main and nuisance parameters, standard HMC",
                        "not a std::exception");
            }
        
              // std::cout << "  Could not evaluate lp_grad function when sampling main + nuisance parameters " << ")\n";
        
                result_input.us_div() = 1; // record as div 
                result_input.us_p_jump() = 0.0; // set p_jump to zero
                result_input.reject_proposal_us(swap_the_state, false); // # reject proposal
                
                result_input.main_div() = 1; // record as div 
                result_input.main_p_jump() = 0.0; // set p_jump to zero
                result_input.main_energy_change() = std::numeric_limits<double>::infinity();
                result_input.reject_proposal_main(swap_the_state, true); // # reject proposal
  
              
      }
      


    }   
      
    }
    

  }
 


}



 
// // ============================================================
// // DIFFUSION-PATHSPACE DUAL LEAPFROG — DENSE M for main
// // ============================================================
// // Main params:  standard HMC (dense M_main)         — UNCHANGED
// // Nuisance:     diffusion-pathspace (A=I, M=I)      — rotation + corrected kick
// //
// // 3-way split:
// //   H₁ = ½θ_us'θ_us + ½‖v_us‖²        (nuisance rotation — exact)
// //   H₂ = ½v_main'M_main v_main        (main kinetic — position update)
// //   H₃ = Φ(θ) = -log_lik - log_prior  (kick for everything)
// //
// // Kick gradients:
// //   -∂Φ/∂θ_main = grad_main_log_post        (same as standard)
// //   -∂Φ/∂θ_us   = grad_us_log_post + θ_us   (corrected)
// // ============================================================
 

// ============================================================
// THE CHUNK-LOCAL LEAPFROG STEP OF THE NUISANCE VALUES (reduce_sum_chunked)
// ============================================================
// For a model library built with options(NicoStan.reduce_sum_chunk_local_leapfrog_step = TRUE) (a model in
//// NicoStan's nuisance-block form: its nuisance values are read inside the chunks of its reduce_sum), the pass
// over all the nuisance values that follows each gradient of a leapfrog step (the closing half kick of the step,
// then the next step's half kick and rotation; after the last step the closing half kick alone) is made inside
//// the gradient call, by each chunk on its own values, right after their gradient, whilst the values, their
//// gradient and their velocities are still in the cache: at large N the N-sized vectors of a chain no longer fit
//// in its share of the L3, and every pass over all N streams them from DRAM
//// (reduce_sum_chunk_local_leapfrog_step.inc). The step is made here, by lambdas with the same arithmetic as the
// pass, through the function the chunks call; every range is made in whole blocks of 64 values (a part of a block
//// in a local copy of the whole block), so that each value is made by the same part of the compiled loop as in the
//// pass over all the values. The next values are written into this chain thread's arrays of the next values (the
// values the chunks read are never written during the gradient call); the values not made inside the chunks
//// (those read outside their own chunk, whose gradient is complete only after all the chunks, and any value no
//// chunk owns) are made here after the gradient call, and so is again any value made inside a chunk whose gradient
// then had adjoints from outside it; the arrays are then swapped with the chain's own (no copy). The same numbers
//// as the pass, in the same order of operations of the kick-flow-kick step: the nuisance pass reads only the
//// nuisance values, their velocities and their gradient, none of which the main parameters' half kicks and
//// position update between them change.
////
//// the arrays of one step of the nuisance values: those it reads, and the next values it writes
struct nuisance_arrays_of_a_leapfrog_step_t {
    const double* theta = nullptr;
    const double* velocity = nullptr;
    const double* gradient = nullptr;
    const double* M_inv = nullptr;
    const double* theta_hat = nullptr;
    double* theta_next = nullptr;      // (null for the closing half kick alone)
    double* velocity_next = nullptr;
};

//// the next values of the nuisance parameters on this chain thread, and the values read outside their own chunk
//// in its last gradient call (made again only when the number of nuisance values changes)
//// (next_nuisance_values_of_this_chain_thread_t is defined in chain_runtime_workspace.hpp)

ALWAYS_INLINE next_nuisance_values_of_this_chain_thread_t& fn_next_nuisance_values_of_this_chain_thread(
                                                                 std::vector<LC_MVP_workspace_struct>& ws_structs,
                                                                 const int n_nuisance) {

        next_nuisance_values_of_this_chain_thread_t& next_values =
              fn_chain_runtime_workspace(ws_structs).next_nuisance_values;
        if ((next_values.theta_next.size() != n_nuisance) || (next_values.velocity_next.size() != n_nuisance)) {
              next_values.theta_next.resize(n_nuisance);
              next_values.velocity_next.resize(n_nuisance);
              next_values.values_read_outside_their_own_chunk_in_the_previous_gradient_call.clear();
        }
        return next_values;

}

//// the step of the values first to end - 1, in whole blocks of 64 values (straight on the arrays), a part of a
//// block in a local copy of the whole block whose other values are 0 (only the part's next values are copied
//// back); the gradient's local copy is one value past a 64-byte boundary, as lp_and_grad_outs.data() + 1 is
template <typename Step_of_the_values_first_to_end>
inline void fn_make_the_step_of_the_nuisance_values_first_to_end_in_blocks_of_64_values(
                   const nuisance_arrays_of_a_leapfrog_step_t &arrays,
                   const int n_nuisance,
                   const int first,
                   const int end,
                   Step_of_the_values_first_to_end &step_of_the_values) {

        const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
        int value = first;
        while (value < end) {
              const int start_of_block = (value / block) * block;
              const int end_of_block = std::min(n_nuisance, start_of_block + block);
              if ((value == start_of_block) && (end >= end_of_block)) {
                    int end_of_whole_blocks = end_of_block;
                    while ((end_of_whole_blocks < n_nuisance) &&
                           (std::min(n_nuisance, end_of_whole_blocks + block) <= end)) {

                          end_of_whole_blocks = std::min(n_nuisance, end_of_whole_blocks + block);

                    }
                    step_of_the_values(arrays, value, end_of_whole_blocks);
                    value = end_of_whole_blocks;
                    continue;
              }
              const int end_of_part = std::min(end, end_of_block);
              const int n_values_of_block = end_of_block - start_of_block;
              alignas(64) double theta[values_per_block_of_the_nuisance_pass_on_the_WCP_threads];
              alignas(64) double velocity[values_per_block_of_the_nuisance_pass_on_the_WCP_threads];
              alignas(64) double gradient_one_value_past_a_64_byte_boundary[
                    values_per_block_of_the_nuisance_pass_on_the_WCP_threads + 1];
              alignas(64) double M_inv[values_per_block_of_the_nuisance_pass_on_the_WCP_threads];
              alignas(64) double theta_hat[values_per_block_of_the_nuisance_pass_on_the_WCP_threads];
              alignas(64) double theta_next[values_per_block_of_the_nuisance_pass_on_the_WCP_threads];
              alignas(64) double velocity_next[values_per_block_of_the_nuisance_pass_on_the_WCP_threads];
              double* gradient = gradient_one_value_past_a_64_byte_boundary + 1;
              const auto fn_local_copy = [&](const double* source, double* local) -> const double* {
                    if (source == nullptr) return nullptr;
                    for (int j = 0; j < n_values_of_block; j++) local[j] = 0.0;
                    for (int j = value; j < end_of_part; j++) local[j - start_of_block] = source[j];
                    return local;
              };
              nuisance_arrays_of_a_leapfrog_step_t local_arrays;
              local_arrays.theta          = fn_local_copy( arrays.theta,
                                                           theta);
              local_arrays.velocity       = fn_local_copy( arrays.velocity,
                                                           velocity);
              local_arrays.gradient       = fn_local_copy( arrays.gradient,
                                                           gradient);
              local_arrays.M_inv          = fn_local_copy( arrays.M_inv,
                                                           M_inv);
              local_arrays.theta_hat      = fn_local_copy( arrays.theta_hat,
                                                           theta_hat);
              local_arrays.theta_next     = (arrays.theta_next == nullptr) ? nullptr : theta_next;
              local_arrays.velocity_next  = velocity_next;
              step_of_the_values(local_arrays, 0, n_values_of_block);
              for (int j = value; j < end_of_part; j++) {
                    if (arrays.theta_next != nullptr) arrays.theta_next[j] = theta_next[j - start_of_block];
                    arrays.velocity_next[j] = velocity_next[j - start_of_block];
              }
              value = end_of_part;
        }

}

//// (what the chunks call, through nicostan_chunk_local_leapfrog_step_t)
template <typename Step_of_the_values_first_to_end>
struct NicoStan_pass_over_the_nuisance_values_t {
    const nuisance_arrays_of_a_leapfrog_step_t* arrays;
    int n_nuisance;
    Step_of_the_values_first_to_end* step_of_the_values;
};

template <typename Step_of_the_values_first_to_end>
inline void fn_make_the_step_of_the_nuisance_values_first_to_end_called_from_the_chunks(
                   void* NicoStan_pass_over_the_values,
                   int first,
                   int end) {

        auto* pass = static_cast<NicoStan_pass_over_the_nuisance_values_t<Step_of_the_values_first_to_end>*>(
                           NicoStan_pass_over_the_values);
        fn_make_the_step_of_the_nuisance_values_first_to_end_in_blocks_of_64_values( *pass->arrays,
                                                                                     pass->n_nuisance,
                                                                                     first,
                                                                                     end,
                                                                                     *pass->step_of_the_values);

}

//// the gradient call of a leapfrog step with the chunk-local leapfrog step: true when the step of every nuisance
//// value was made (into the arrays of the next values: inside the chunks, and here for the rest), false when it
//// was not (the log density is not finite, or the library did not make it) and the sampler makes it itself
template <typename Gradient_call, typename Step_of_the_values_first_to_end>
inline bool fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values(  Gradient_call &&gradient_call,
                   const Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                   const nuisance_arrays_of_a_leapfrog_step_t &arrays,
                   Step_of_the_values_first_to_end &step_of_the_values,
                   const int n_nuisance,
                   std::vector<int> &values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                   nicostan_chunk_local_leapfrog_step_t* &step_of_the_gradient_call_of_the_chain) {

        NicoStan_pass_over_the_nuisance_values_t<Step_of_the_values_first_to_end> pass{ &arrays, n_nuisance,
                                                                                         &step_of_the_values };
        nicostan_chunk_local_leapfrog_step_t step{};
        step.NicoStan_pass_over_the_values = &pass;
        step.fn_make_the_step_of_the_values_first_to_end =
              &fn_make_the_step_of_the_nuisance_values_first_to_end_called_from_the_chunks<
                    Step_of_the_values_first_to_end>;
        step.values_read_outside_their_own_chunk_in_the_previous_gradient_call =
              values_read_outside_their_own_chunk_in_the_previous_gradient_call.data();
        step.n_values_read_outside_their_own_chunk_in_the_previous_gradient_call =
              static_cast<int>(values_read_outside_their_own_chunk_in_the_previous_gradient_call.size());
        {
              nicostan_scope_of_the_chunk_local_leapfrog_step_of_a_gradient_call scope_of_the_step(
                    step_of_the_gradient_call_of_the_chain, &step);
              gradient_call();
        }
        if (!std::isfinite(lp_and_grad_outs(0))) return false;
        if (step.step_made_inside_the_chunks != 1) return false;
        //// ---- the values not made inside the chunks
        const int* runs = step.first_and_end_of_the_runs_of_values_stepped_inside_the_chunks;
        const int n_runs = step.n_runs_of_values_stepped_inside_the_chunks;
        int first_value_not_made = 0;
        for (int run = 0; run < n_runs; run++) {
              if (runs[2 * run] > first_value_not_made) {
                    fn_make_the_step_of_the_nuisance_values_first_to_end_in_blocks_of_64_values( arrays,
                                                                                                 n_nuisance,
                                                                                                 first_value_not_made,
                                                                                                 runs[2 * run],
                                                                                                 step_of_the_values);
              }
              first_value_not_made = std::max(first_value_not_made, runs[2 * run + 1]);
        }
        if (first_value_not_made < n_nuisance) {
              fn_make_the_step_of_the_nuisance_values_first_to_end_in_blocks_of_64_values( arrays,
                                                                                           n_nuisance,
                                                                                           first_value_not_made,
                                                                                           n_nuisance,
                                                                                           step_of_the_values);
        }
        //// ---- the values made inside a chunk whose gradient then had adjoints from outside it: made again
        for (int k = 0; k < step.n_values_read_outside_their_own_chunk; k++) {
              const int value = step.values_read_outside_their_own_chunk[k];
              //// (the first run that starts after the value)
              int low = 0;
              int high = n_runs;
              while (low < high) {
                    const int middle = (low + high) / 2;
                    if (runs[2 * middle] <= value) low = middle + 1;
                    else                           high = middle;
              }
              if ((low > 0) && (value < runs[2 * (low - 1) + 1])) {
                    fn_make_the_step_of_the_nuisance_values_first_to_end_in_blocks_of_64_values( arrays,
                                                                                                 n_nuisance,
                                                                                                 value,
                                                                                                 value + 1,
                                                                                                 step_of_the_values);
              }
        }
        //// ---- the values read outside their own chunk, for the next gradient call
        values_read_outside_their_own_chunk_in_the_previous_gradient_call.assign(
              step.values_read_outside_their_own_chunk,
              step.values_read_outside_their_own_chunk + step.n_values_read_outside_their_own_chunk);
        return true;

}


// ============================================================
//// DIFFUSION-PATHSPACE DUAL LEAPFROG — DENSE M for main
// ============================================================
// General version: supports M_us = A_us (Laplace precision)
// When theta_hat = 0, M_us = I: reduces to probit-specific version
// When theta_hat = posterior mean, M_us = posterior precision:
//   gives preconditioning + uniform rotation for normal-like nuisance
// ============================================================
inline void leapfrog_integrator_dense_M_diffusion_HMC_dual_InPlace(   Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                             Eigen::Matrix<double, -1, 1> &velocity_us_vec_proposed_ref,
                                                                             Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                             Eigen::Matrix<double, -1, 1> &theta_us_vec_proposed_ref,
                                                                             Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                             ////
                                                                             Eigen::Matrix<double, -1, 1> &us_theta_vec_current_segment,
                                                                             Eigen::Matrix<double, -1, 1> &us_velocity_vec_current_segment,
                                                                             ////
                                                                             const Eigen::Matrix<double, -1, 1> &theta_main_vec_initial_ref,
                                                                             const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                             const Eigen::Matrix<double, -1, -1> &M_inv_dense_main,
                                                                             const Eigen::Matrix<double, -1, 1> &M_inv_us_vec,
                                                                             const Eigen::Matrix<double, -1, 1> &M_us_vec,
                                                                             const Eigen::Matrix<double, -1, 1> &theta_hat_us_vec,
                                                                             const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                             const int L_ii,
                                                                             const double eps,
                                                                             const std::string &Model_type,
                                                                             const bool force_autodiff,
                                                                             const bool force_PartialLog,
                                                                             const bool multi_attempts,
                                                                             const std::string &grad_option,
                                                                             const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                             const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                             std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                             const int n_threads_WCP,
                                                                             std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                const std::string,
                                                                                                const bool,
                                                                                                const bool,
                                                                                                const bool,
                                                                                                const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                const std::string,
                                                                                                const Model_fn_args_struct &,
                                                                                                const Stan_model_struct &,
                                                                                                std::vector<LC_MVP_workspace_struct> &,
                                                                                                const int &)> fn_lp_grad_InPlace
) {
  
        const int n_nuisance = Model_args_as_cpp_struct.n_nuisance;
        const int n_params_main = Model_args_as_cpp_struct.n_params_main;
        
        const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place (no copy), as at line 66
        
        const double sin_eps = std::sin(eps);
        const double cos_eps = std::cos(eps);
        
        //// ---- the nuisance part of each step in ONE pass over the nuisance parameters (the same arithmetic, in
        ////      the same order, as the half kick, the rotation around theta_hat and, from the second step on, the
        ////      previous step's closing half kick written as separate passes); no copies of theta or v are made
        ////      (us_theta_vec_current_segment and us_velocity_vec_current_segment are not needed). Independent
        ////      elements: vectorised.
        const double half_eps = 0.5 * eps;
        double* __restrict velocity_us = velocity_us_vec_proposed_ref.data();
        double* __restrict theta_us = theta_us_vec_proposed_ref.data();
        const double* __restrict grad_us = lp_and_grad_outs.data() + 1;
        const double* __restrict M_inv_us = M_inv_us_vec.data();
        const double* __restrict theta_hat = theta_hat_us_vec.data();
        //// (the rotation of the nuisance values: A = M, today's, or A = I when the sampler's
        ////  diffusion_rotation_A_equals_identity is TRUE; set on the chain runtime workspace by the joint iteration)
        const bool rotation_A_equals_identity =
              fn_chain_runtime_workspace(LC_MVP_ws_structs).diffusion_rotation_A_equals_identity;
        //// (over ranges of the values on the chain's own WCP threads when it has several:
        ////  the_TBB_arena_of_each_chain.hpp)
        const auto nuisance_kick_and_rotation = [&](const bool closing_kick_of_the_previous_step) {

          fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                             n_threads_WCP,
                                                                             [&](const int first, const int end) {

            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                //// (A = I: the rotation of angle eps / sqrt(M_i), its factors made per value)
                const double inv_sqrt_M = std::sqrt(M_inv_us[i]);
                const double angle = eps * inv_sqrt_M;
                const double sin_of_angle = nico::math::nico_sin(angle, nullptr);
                const double cos_of_angle = nico::math::nico_sin(angle + 1.5707963267948966, nullptr);
                const double kick = half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us[i] = cos_of_angle * distance + (sin_of_angle / inv_sqrt_M) * velocity + theta_hat[i];
                velocity_us[i] = cos_of_angle * velocity - (inv_sqrt_M * sin_of_angle) * distance;
              }
            } else {
            for (int i = first; i < end; i++) {
                const double kick = half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us[i] = cos_eps * distance + sin_eps * velocity + theta_hat[i];
                velocity_us[i] = cos_eps * velocity - sin_eps * distance;
            }
            }

          });

        };
        
        //// ---- the chunk-local leapfrog step (a model library built with it: see
        ////      fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values()): the step of the
        ////      values first to end - 1 into the next values, with the same arithmetic as the pass above (the
        ////      closing half kick of the previous step, the half kick and the rotation), and the closing half
        ////      kick alone after the last step, as the pass below the steps
        const bool chunk_local_leapfrog_step_of_the_library =
              (Model_type == "Stan") &&
              (Stan_model_as_cpp_struct.
                     nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step !=
               nullptr);
        next_nuisance_values_of_this_chain_thread_t* next_values = chunk_local_leapfrog_step_of_the_library ?
                                                                   &fn_next_nuisance_values_of_this_chain_thread(
                                                                         LC_MVP_ws_structs,
                                                                         n_nuisance) :
                                                                   nullptr;
        const auto closing_kick_kick_and_rotation_into_the_next_values = [half_eps, cos_eps, sin_eps, eps, rotation_A_equals_identity](const nuisance_arrays_of_a_leapfrog_step_t &arrays, const int first, const int end) {

            const bool closing_kick_of_the_previous_step = true;
            const double* __restrict velocity_us = arrays.velocity;
            const double* __restrict theta_us = arrays.theta;
            const double* __restrict grad_us = arrays.gradient;
            const double* __restrict M_inv_us = arrays.M_inv;
            const double* __restrict theta_hat = arrays.theta_hat;
            double* __restrict theta_us_next = arrays.theta_next;
            double* __restrict velocity_us_next = arrays.velocity_next;
            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                //// (A = I: the rotation of angle eps / sqrt(M_i), as the pass above)
                const double inv_sqrt_M = std::sqrt(M_inv_us[i]);
                const double angle = eps * inv_sqrt_M;
                const double sin_of_angle = nico::math::nico_sin(angle, nullptr);
                const double cos_of_angle = nico::math::nico_sin(angle + 1.5707963267948966, nullptr);
                const double kick = half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us_next[i] = cos_of_angle * distance + (sin_of_angle / inv_sqrt_M) * velocity + theta_hat[i];
                velocity_us_next[i] = cos_of_angle * velocity - (inv_sqrt_M * sin_of_angle) * distance;
              }
              return;
            }
            for (int i = first; i < end; i++) {
                const double kick = half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us_next[i] = cos_eps * distance + sin_eps * velocity + theta_hat[i];
                velocity_us_next[i] = cos_eps * velocity - sin_eps * distance;
            }

        };
        const auto closing_kick_into_the_next_values = [half_eps, rotation_A_equals_identity](const nuisance_arrays_of_a_leapfrog_step_t &arrays, const int first, const int end) {

            const double* __restrict velocity_us = arrays.velocity;
            const double* __restrict theta_us = arrays.theta;
            const double* __restrict grad_us = arrays.gradient;
            const double* __restrict M_inv_us = arrays.M_inv;
            const double* __restrict theta_hat = arrays.theta_hat;
            double* __restrict velocity_us_next = arrays.velocity_next;
            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                velocity_us_next[i] = velocity_us[i] +
                                      half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
              }
              return;
            }
            for (int i = first; i < end; i++) {
                velocity_us_next[i] = velocity_us[i] +
                                      half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
            }

        };
        //// (the arrays of a step: the chain's current nuisance values, their velocities and gradient, the
        ////  inverse masses, centres and this chain thread's arrays of the next values)
        const auto fn_nuisance_arrays_of_this_step = [&](const bool rotation_follows) {

            nuisance_arrays_of_a_leapfrog_step_t arrays;
            arrays.theta = theta_us;
            arrays.velocity = velocity_us;
            arrays.gradient = grad_us;
            arrays.M_inv = M_inv_us;
            arrays.theta_hat = theta_hat;
            arrays.theta_next = rotation_follows ? next_values->theta_next.data() : nullptr;
            arrays.velocity_next = next_values->velocity_next.data();
            return arrays;

        };
        //// (true once the gradient call of a step has made the nuisance step that follows it)
        bool nuisance_step_made_with_the_gradient = false;
        
        //// opening half kick of the main params, once before the first step (the interior main kicks are fused below:
        //// L+1 dense products a trajectory, not 2L)
        if (L_ii > 0) {
               Eigen::Matrix<double, -1, 1>& M_inv_times_grad_main = fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector;   //// (the product into the chain runtime workspace's vector, made before sampling)
               M_inv_times_grad_main.noalias() = M_inv_dense_main * grad_main;
               velocity_main_vec_proposed_ref += (0.5 * eps) * M_inv_times_grad_main;
        }

        for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }

               theta_main_vec_proposed_ref.array() += eps * velocity_main_vec_proposed_ref.array();
               
               //// the nuisance (closing half kick of the previous step,) half kick and rotation, in one pass
               // if (l == 0) nuisance_kick_and_rotation(false);
               // else        nuisance_kick_and_rotation(true);
               //// (from the second step on, not when the previous step's gradient call made it inside the
               ////  chunks)
               if (l == 0)                                      nuisance_kick_and_rotation(false);
               else if (!nuisance_step_made_with_the_gradient) nuisance_kick_and_rotation(true);
               
               if (chunk_local_leapfrog_step_of_the_library) {
                     const bool rotation_follows = (l + 1 < L_ii);
                     const nuisance_arrays_of_a_leapfrog_step_t arrays = fn_nuisance_arrays_of_this_step(
                                                                           rotation_follows);
                     const auto gradient_call = [&]() {

                           fn_lp_grad_InPlace( lp_and_grad_outs,
                                               Model_type,
                                               force_autodiff,
                                               force_PartialLog,
                                               multi_attempts,
                                               theta_main_vec_proposed_ref,
                                               theta_us_vec_proposed_ref,
                                               y_ref,
                                               grad_option,
                                               Model_args_as_cpp_struct,
                                               Stan_model_as_cpp_struct,
                                               LC_MVP_ws_structs,
                                               n_threads_WCP);

                     };
                     nuisance_step_made_with_the_gradient = rotation_follows ?
                           fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values( gradient_call,
                                                                                                       lp_and_grad_outs,
                                                                                                       arrays,
                                                                                                       closing_kick_kick_and_rotation_into_the_next_values,
                                                                                                       n_nuisance,
                                                                                                       next_values->values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                                                                                                       fn_chain_runtime_workspace(LC_MVP_ws_structs).
                                                                                                             chunk_local_leapfrog_step_of_this_gradient_call) :
                           fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values( gradient_call,
                                                                                                       lp_and_grad_outs,
                                                                                                       arrays,
                                                                                                       closing_kick_into_the_next_values,
                                                                                                       n_nuisance,
                                                                                                       next_values->values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                                                                                                       fn_chain_runtime_workspace(LC_MVP_ws_structs).
                                                                                                             chunk_local_leapfrog_step_of_this_gradient_call);
                     if (nuisance_step_made_with_the_gradient) {
                           //// (the next values taken over: the storage of the vectors swapped, no copy)
                           if (rotation_follows) theta_us_vec_proposed_ref.swap(next_values->theta_next);
                           velocity_us_vec_proposed_ref.swap(next_values->velocity_next);
                           theta_us = theta_us_vec_proposed_ref.data();
                           velocity_us = velocity_us_vec_proposed_ref.data();
                     }
               } else {
                     fn_lp_grad_InPlace( lp_and_grad_outs,
                                         Model_type,
                                         force_autodiff,
                                         force_PartialLog,
                                         multi_attempts,
                                         theta_main_vec_proposed_ref,
                                         theta_us_vec_proposed_ref,
                                         y_ref,
                                         grad_option,
                                         Model_args_as_cpp_struct,
                                         Stan_model_as_cpp_struct,
                                         LC_MVP_ws_structs,
                                         n_threads_WCP);
               }
               if (!std::isfinite(lp_and_grad_outs(0))) return;
               //// grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   (grad_main is a view now)
               
               //// closing half kick of the main params fused with the next step's opening half kick: a full kick, and a half kick after the last step
               { Eigen::Matrix<double, -1, 1>& M_inv_times_grad_main = fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector; M_inv_times_grad_main.noalias() = M_inv_dense_main * grad_main; velocity_main_vec_proposed_ref += ((l + 1 < L_ii) ? eps : (0.5 * eps)) * M_inv_times_grad_main; }   //// (the product into the chain runtime workspace's vector, made before sampling)

               //// (the nuisance closing half kick: in the next step's pass, or below after the last step)
        }
        
        //// ---- the last step's closing half kick of the nuisance parameters (unless the last step's gradient
        ////      call made it inside the chunks)
        if (!nuisance_step_made_with_the_gradient) {
        fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                           n_threads_WCP,
                                                                           [&](const int first, const int end) {

            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                velocity_us[i] += half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
              }
              return;
            }
            for (int i = first; i < end; i++) {
                velocity_us[i] += half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
            }

        });
        }
  
}


inline void leapfrog_integrator_dense_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_InPlace(   Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                                                   Eigen::Matrix<double, -1, 1> &velocity_us_vec_proposed_ref,
                                                                                                   Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                                                   Eigen::Matrix<double, -1, 1> &theta_us_vec_proposed_ref,
                                                                                                   Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                                                   ////
                                                                                                   Eigen::Matrix<double, -1, 1> &us_theta_vec_current_segment,
                                                                                                   Eigen::Matrix<double, -1, 1> &us_velocity_vec_current_segment,
                                                                                                   ////
                                                                                                   const Eigen::Matrix<double, -1, 1> &theta_main_vec_initial_ref,
                                                                                                   const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                                                   const Eigen::Matrix<double, -1, -1> &M_inv_dense_main,
                                                                                                   const Eigen::Matrix<double, -1, 1> &M_us_vec,
                                                                                                   const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                                                   const int L_ii,
                                                                                                   const double eps,
                                                                                                   const std::string &Model_type,
                                                                                                   const bool force_autodiff,
                                                                                                   const bool force_PartialLog,
                                                                                                   const bool multi_attempts,
                                                                                                   const std::string &grad_option,
                                                                                                   const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                                                   const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                                                   std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                                                   const int n_threads_WCP,
                                                                                                   std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                                      const std::string,
                                                                                                                      const bool,
                                                                                                                      const bool,
                                                                                                                      const bool,
                                                                                                                      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                                      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                                      const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                                      const std::string,
                                                                                                                      const Model_fn_args_struct &,
                                                                                                                      const Stan_model_struct &,
                                                                                                                      std::vector<LC_MVP_workspace_struct> &,
                                                                                                                      const int &)> fn_lp_grad_InPlace
) {
        
        const int n_nuisance = Model_args_as_cpp_struct.n_nuisance;
        const int n_params_main = Model_args_as_cpp_struct.n_params_main;
        
        const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place (no copy), as at line 66
        
        const double cos_eps = std::cos(eps);
        const double sin_eps = std::sin(eps);
        const double half_eps = 0.5 * eps;
        
        //// ---- the nuisance part of each step in ONE pass over the nuisance parameters (the same arithmetic, in
        ////      the same order, as the half kick, the rotation and, from the second step on, the previous step's
        ////      closing half kick written as separate passes): v += (eps/2) (grad + theta) [twice from the second
        ////      step], then (theta, v) <- (cos theta + sin v, cos v - sin theta). No copies of theta or v are made
        ////      (us_theta_vec_current_segment and us_velocity_vec_current_segment are not needed), so each step
        ////      reads velocity, gradient and position and writes velocity and position once (40 bytes per
        ////      nuisance parameter, where the separate passes moved 144). Independent elements: vectorised.
        double* __restrict velocity_us = velocity_us_vec_proposed_ref.data();
        double* __restrict theta_us = theta_us_vec_proposed_ref.data();
        const double* __restrict grad_us = lp_and_grad_outs.data() + 1;
        
        //// ---- the chunk-local leapfrog step (a model library built with it: see
        ////      fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values()): the step of the
        ////      values first to end - 1 into the next values, with the same arithmetic as the passes of the
        ////      steps below (the closing half kick of the previous step, the half kick and the rotation), and
        ////      the closing half kick alone after the last step
        const bool chunk_local_leapfrog_step_of_the_library =
              (Model_type == "Stan") &&
              (Stan_model_as_cpp_struct.
                     nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step !=
               nullptr);
        next_nuisance_values_of_this_chain_thread_t* next_values = chunk_local_leapfrog_step_of_the_library ?
                                                                   &fn_next_nuisance_values_of_this_chain_thread(
                                                                         LC_MVP_ws_structs,
                                                                         n_nuisance) :
                                                                   nullptr;
        const auto closing_kick_kick_and_rotation_into_the_next_values = [half_eps, cos_eps, sin_eps](
                    const nuisance_arrays_of_a_leapfrog_step_t &arrays, const int first, const int end) {

            const double* __restrict velocity_us = arrays.velocity;
            const double* __restrict theta_us = arrays.theta;
            const double* __restrict grad_us = arrays.gradient;
            double* __restrict theta_us_next = arrays.theta_next;
            double* __restrict velocity_us_next = arrays.velocity_next;
            for (int i = first; i < end; i++) {
                const double kick = half_eps * (grad_us[i] + theta_us[i]);
                const double velocity = (velocity_us[i] + kick) + kick;
                const double theta = theta_us[i];
                theta_us_next[i] = cos_eps * theta + sin_eps * velocity;
                velocity_us_next[i] = cos_eps * velocity - sin_eps * theta;
            }

        };
        const auto closing_kick_into_the_next_values = [half_eps](
                    const nuisance_arrays_of_a_leapfrog_step_t &arrays, const int first, const int end) {

            const double* __restrict velocity_us = arrays.velocity;
            const double* __restrict theta_us = arrays.theta;
            const double* __restrict grad_us = arrays.gradient;
            double* __restrict velocity_us_next = arrays.velocity_next;
            for (int i = first; i < end; i++) {
                velocity_us_next[i] = velocity_us[i] + half_eps * (grad_us[i] + theta_us[i]);
            }

        };
        //// (the arrays of a step: the chain's current nuisance values, their velocities and gradient, and this
        ////  chain thread's arrays of the next values)
        const auto fn_nuisance_arrays_of_this_step = [&](const bool rotation_follows) {

            nuisance_arrays_of_a_leapfrog_step_t arrays;
            arrays.theta = theta_us;
            arrays.velocity = velocity_us;
            arrays.gradient = grad_us;
            arrays.theta_next = rotation_follows ? next_values->theta_next.data() : nullptr;
            arrays.velocity_next = next_values->velocity_next.data();
            return arrays;

        };
        //// (true once the gradient call of a step has made the nuisance step that follows it)
        bool nuisance_step_made_with_the_gradient = false;
        
        //// ---- Half kick: main, once before the first step (the interior main kicks are fused below: L+1 dense products
        ////      a trajectory, not 2L) ----
        if (L_ii > 0) {
                Eigen::Matrix<double, -1, 1>& M_inv_times_grad_main = fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector;   //// (the product into the chain runtime workspace's vector, made before sampling)
                M_inv_times_grad_main.noalias() = M_inv_dense_main * grad_main;
                velocity_main_vec_proposed_ref += (0.5 * eps) * M_inv_times_grad_main;
        }

        for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }


                // ---- Position update: main (UNCHANGED) ----
                theta_main_vec_proposed_ref.array() += eps * velocity_main_vec_proposed_ref.array();
                
                // ---- Nuisance: (closing half kick of the previous step,) half kick and rotation, in one pass ----
                //// (over ranges of the values on the chain's own WCP threads when it has several:
                ////  the_TBB_arena_of_each_chain.hpp)
                if (l == 0) {
                  fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                                     n_threads_WCP,
                                                                                     [&](const int first,
                                                                                        const int end) {

                    for (int i = first; i < end; i++) {
                        const double kick = half_eps * (grad_us[i] + theta_us[i]);
                        const double velocity = velocity_us[i] + kick;
                        const double theta = theta_us[i];
                        theta_us[i] = cos_eps * theta + sin_eps * velocity;
                        velocity_us[i] = cos_eps * velocity - sin_eps * theta;
                    }

                  });
                // } else {
                //// (from the second step on, not when the previous step's gradient call made it inside the
                ////  chunks)
                } else if (!nuisance_step_made_with_the_gradient) {
                  fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                                     n_threads_WCP,
                                                                                     [&](const int first,
                                                                                        const int end) {

                    for (int i = first; i < end; i++) {
                        const double kick = half_eps * (grad_us[i] + theta_us[i]);
                        const double velocity = (velocity_us[i] + kick) + kick;
                        const double theta = theta_us[i];
                        theta_us[i] = cos_eps * theta + sin_eps * velocity;
                        velocity_us[i] = cos_eps * velocity - sin_eps * theta;
                    }

                  });
                }
                
                // ---- Recompute gradient ----
                if (chunk_local_leapfrog_step_of_the_library) {
                      const bool rotation_follows = (l + 1 < L_ii);
                      const nuisance_arrays_of_a_leapfrog_step_t arrays = fn_nuisance_arrays_of_this_step(
                                                                            rotation_follows);
                      const auto gradient_call = [&]() {

                            fn_lp_grad_InPlace( lp_and_grad_outs,
                                                Model_type,
                                                force_autodiff,
                                                force_PartialLog,
                                                multi_attempts,
                                                theta_main_vec_proposed_ref,
                                                theta_us_vec_proposed_ref,
                                                y_ref,
                                                grad_option,
                                                Model_args_as_cpp_struct,
                                                Stan_model_as_cpp_struct,
                                                LC_MVP_ws_structs,
                                                n_threads_WCP);

                      };
                      nuisance_step_made_with_the_gradient = rotation_follows ?
                            fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values( gradient_call,
                                                                                                        lp_and_grad_outs,
                                                                                                        arrays,
                                                                                                        closing_kick_kick_and_rotation_into_the_next_values,
                                                                                                        n_nuisance,
                                                                                                        next_values->
                                        values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                                                                                                        fn_chain_runtime_workspace(LC_MVP_ws_structs).
                                                                                                              chunk_local_leapfrog_step_of_this_gradient_call) :
                            fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values( gradient_call,
                                                                                                        lp_and_grad_outs,
                                                                                                        arrays,
                                                                                                        closing_kick_into_the_next_values,
                                                                                                        n_nuisance,
                                                                                                        next_values->
                                        values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                                                                                                        fn_chain_runtime_workspace(LC_MVP_ws_structs).
                                                                                                              chunk_local_leapfrog_step_of_this_gradient_call);
                      if (nuisance_step_made_with_the_gradient) {
                            //// (the next values taken over: the storage of the vectors swapped, no copy)
                            if (rotation_follows) theta_us_vec_proposed_ref.swap(next_values->theta_next);
                            velocity_us_vec_proposed_ref.swap(next_values->velocity_next);
                            theta_us = theta_us_vec_proposed_ref.data();
                            velocity_us = velocity_us_vec_proposed_ref.data();
                      }
                } else {
                      fn_lp_grad_InPlace( lp_and_grad_outs,
                                          Model_type,
                                          force_autodiff,
                                          force_PartialLog,
                                          multi_attempts,
                                          theta_main_vec_proposed_ref,
                                          theta_us_vec_proposed_ref,
                                          y_ref,
                                          grad_option,
                                          Model_args_as_cpp_struct,
                                          Stan_model_as_cpp_struct,
                                          LC_MVP_ws_structs,
                                          n_threads_WCP);
                }
                if (!std::isfinite(lp_and_grad_outs(0))) return;
                //// grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   (grad_main is a view now)
                
                // ---- Half kick: main, fused with the next step's opening half kick: a full kick, and a half kick after the last step ----
                { Eigen::Matrix<double, -1, 1>& M_inv_times_grad_main = fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector; M_inv_times_grad_main.noalias() = M_inv_dense_main * grad_main; velocity_main_vec_proposed_ref += ((l + 1 < L_ii) ? eps : (0.5 * eps)) * M_inv_times_grad_main; }   //// (the product into the chain runtime workspace's vector, made before sampling)
                
                // ---- Half kick: nuisance (with new theta): applied in the next step's pass, or below after the
                //      last step ----
        }
        
        // ---- the last step's closing half kick of the nuisance parameters (unless the last step's gradient
        //      call made it inside the chunks) ----
        if (!nuisance_step_made_with_the_gradient) {
        fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                           n_threads_WCP,
                                                                           [&](const int first, const int end) {

            for (int i = first; i < end; i++) velocity_us[i] += half_eps * (grad_us[i] + theta_us[i]);

        });
        }
  
}



// ============================================================
//// DIFFUSION-PATHSPACE DUAL LEAPFROG — DIAG M for main
// ============================================================
inline void leapfrog_integrator_diag_M_diffusion_HMC_dual_InPlace(  Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                           Eigen::Matrix<double, -1, 1> &velocity_us_vec_proposed_ref,
                                                                           Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                           Eigen::Matrix<double, -1, 1> &theta_us_vec_proposed_ref,
                                                                           Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                           //// (LP-SWAP-2: the log density and gradient at the start, read before the first
                                                                           ////  gradient call only; the same vector as lp_and_grad_outs off the swap path)
                                                                           const Eigen::Matrix<double, -1, 1> &lp_and_grad_outs_at_the_start,
                                                                           ////
                                                                           Eigen::Matrix<double, -1, 1> &us_theta_vec_current_segment,
                                                                           Eigen::Matrix<double, -1, 1> &us_velocity_vec_current_segment,
                                                                           ////
                                                                           const Eigen::Matrix<double, -1, 1> &theta_main_vec_initial_ref,
                                                                           const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                           const Eigen::Matrix<double, -1, 1> &M_inv_main_vec,
                                                                           const Eigen::Matrix<double, -1, 1> &M_inv_us_vec,
                                                                           const Eigen::Matrix<double, -1, 1> &M_us_vec,
                                                                           const Eigen::Matrix<double, -1, 1> &theta_hat_us_vec,
                                                                           const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                           const int L_ii,
                                                                           const double eps,
                                                                           const std::string &Model_type,
                                                                           const bool force_autodiff,
                                                                           const bool force_PartialLog,
                                                                           const bool multi_attempts,
                                                                           const std::string &grad_option,
                                                                           const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                           const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                           std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                           const int n_threads_WCP,
                                                                           std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                              const std::string,
                                                                                              const bool,
                                                                                              const bool,
                                                                                              const bool,
                                                                                              const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                              const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                              const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                              const std::string,
                                                                                              const Model_fn_args_struct &,
                                                                                              const Stan_model_struct &,
                                                                                              std::vector<LC_MVP_workspace_struct> &,
                                                                                              const int &)> fn_lp_grad_InPlace
) {

        const int n_nuisance = Model_args_as_cpp_struct.n_nuisance;
        const int n_params_main = Model_args_as_cpp_struct.n_params_main;

        const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place (no copy), as at line 66

        const double sin_eps = std::sin(eps);
        const double cos_eps = std::cos(eps);

        //// ---- the nuisance part of each step in ONE pass over the nuisance parameters (the same arithmetic, in
        ////      the same order, as the half kick, the rotation around theta_hat and, from the second step on, the
        ////      previous step's closing half kick written as separate passes); no copies of theta or v are made
        ////      (us_theta_vec_current_segment and us_velocity_vec_current_segment are not needed). Independent
        ////      elements: vectorised.
        const double half_eps = 0.5 * eps;
        double* __restrict velocity_us = velocity_us_vec_proposed_ref.data();
        double* __restrict theta_us = theta_us_vec_proposed_ref.data();
        const double* __restrict grad_us = lp_and_grad_outs.data() + 1;
        const double* __restrict M_inv_us = M_inv_us_vec.data();
        const double* __restrict theta_hat = theta_hat_us_vec.data();
        //// (the rotation of the nuisance values: A = M, today's, or A = I when the sampler's
        ////  diffusion_rotation_A_equals_identity is TRUE; set on the chain runtime workspace by the joint iteration)
        const bool rotation_A_equals_identity =
              fn_chain_runtime_workspace(LC_MVP_ws_structs).diffusion_rotation_A_equals_identity;
        //// (over ranges of the values on the chain's own WCP threads when it has several:
        ////  the_TBB_arena_of_each_chain.hpp)
        const auto nuisance_kick_and_rotation = [&](const bool closing_kick_of_the_previous_step) {

          fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                             n_threads_WCP,
                                                                             [&](const int first, const int end) {

            //// (TH1-us: the l == 0 kick and rotation read theta from the current theta, theta_us_vec_initial_ref, and
            ////  write the proposal: off lp_swap the proposal is a copy of it, the same values; on lp_swap the draw does not
            ////  copy it. Separate storage, so no __restrict pointer aliases another. The same arithmetic as the bodies
            ////  below with closing_kick_of_the_previous_step false.)
            if (!closing_kick_of_the_previous_step) {
              const double* __restrict theta_us_now = theta_us_vec_initial_ref.data();
              if (rotation_A_equals_identity) {
                for (int i = first; i < end; i++) {
                  const double inv_sqrt_M = std::sqrt(M_inv_us[i]);
                  const double angle = eps * inv_sqrt_M;
                  const double sin_of_angle = nico::math::nico_sin(angle, nullptr);
                  const double cos_of_angle = nico::math::nico_sin(angle + 1.5707963267948966, nullptr);
                  const double kick = half_eps * M_inv_us[i] * ((grad_us[i] + theta_us_now[i]) - theta_hat[i]);
                  const double velocity = velocity_us[i] + kick;
                  const double distance = theta_us_now[i] - theta_hat[i];
                  theta_us[i] = cos_of_angle * distance + (sin_of_angle / inv_sqrt_M) * velocity + theta_hat[i];
                  velocity_us[i] = cos_of_angle * velocity - (inv_sqrt_M * sin_of_angle) * distance;
                }
              } else {
                for (int i = first; i < end; i++) {
                  const double kick = half_eps * (M_inv_us[i] * grad_us[i] + (theta_us_now[i] - theta_hat[i]));
                  const double velocity = velocity_us[i] + kick;
                  const double distance = theta_us_now[i] - theta_hat[i];
                  theta_us[i] = cos_eps * distance + sin_eps * velocity + theta_hat[i];
                  velocity_us[i] = cos_eps * velocity - sin_eps * distance;
                }
              }
              return;
            }

            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                //// (A = I: the rotation of angle eps / sqrt(M_i), its factors made per value)
                const double inv_sqrt_M = std::sqrt(M_inv_us[i]);
                const double angle = eps * inv_sqrt_M;
                const double sin_of_angle = nico::math::nico_sin(angle, nullptr);
                const double cos_of_angle = nico::math::nico_sin(angle + 1.5707963267948966, nullptr);
                const double kick = half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us[i] = cos_of_angle * distance + (sin_of_angle / inv_sqrt_M) * velocity + theta_hat[i];
                velocity_us[i] = cos_of_angle * velocity - (inv_sqrt_M * sin_of_angle) * distance;
              }
            } else {
            for (int i = first; i < end; i++) {
                const double kick = half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us[i] = cos_eps * distance + sin_eps * velocity + theta_hat[i];
                velocity_us[i] = cos_eps * velocity - sin_eps * distance;
            }
            }

          });

        };
        
        //// ---- the chunk-local leapfrog step (a model library built with it: see
        ////      fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values()): the step of the
        ////      values first to end - 1 into the next values, with the same arithmetic as the pass above (the
        ////      closing half kick of the previous step, the half kick and the rotation), and the closing half
        ////      kick alone after the last step, as the pass below the steps
        const bool chunk_local_leapfrog_step_of_the_library =
              (Model_type == "Stan") &&
              (Stan_model_as_cpp_struct.
                     nicostan_bs_log_density_gradient_with_the_nuisance_block_and_the_chunk_local_leapfrog_step !=
               nullptr);
        next_nuisance_values_of_this_chain_thread_t* next_values = chunk_local_leapfrog_step_of_the_library ?
                                                                   &fn_next_nuisance_values_of_this_chain_thread(
                                                                         LC_MVP_ws_structs,
                                                                         n_nuisance) :
                                                                   nullptr;
        const auto closing_kick_kick_and_rotation_into_the_next_values = [half_eps, cos_eps, sin_eps, eps, rotation_A_equals_identity](const nuisance_arrays_of_a_leapfrog_step_t &arrays, const int first, const int end) {

            const bool closing_kick_of_the_previous_step = true;
            const double* __restrict velocity_us = arrays.velocity;
            const double* __restrict theta_us = arrays.theta;
            const double* __restrict grad_us = arrays.gradient;
            const double* __restrict M_inv_us = arrays.M_inv;
            const double* __restrict theta_hat = arrays.theta_hat;
            double* __restrict theta_us_next = arrays.theta_next;
            double* __restrict velocity_us_next = arrays.velocity_next;
            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                //// (A = I: the rotation of angle eps / sqrt(M_i), as the pass above)
                const double inv_sqrt_M = std::sqrt(M_inv_us[i]);
                const double angle = eps * inv_sqrt_M;
                const double sin_of_angle = nico::math::nico_sin(angle, nullptr);
                const double cos_of_angle = nico::math::nico_sin(angle + 1.5707963267948966, nullptr);
                const double kick = half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us_next[i] = cos_of_angle * distance + (sin_of_angle / inv_sqrt_M) * velocity + theta_hat[i];
                velocity_us_next[i] = cos_of_angle * velocity - (inv_sqrt_M * sin_of_angle) * distance;
              }
              return;
            }
            for (int i = first; i < end; i++) {
                const double kick = half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
                const double velocity = closing_kick_of_the_previous_step ? (velocity_us[i] + kick) + kick
                                                                          : velocity_us[i] + kick;
                const double distance = theta_us[i] - theta_hat[i];
                theta_us_next[i] = cos_eps * distance + sin_eps * velocity + theta_hat[i];
                velocity_us_next[i] = cos_eps * velocity - sin_eps * distance;
            }

        };
        const auto closing_kick_into_the_next_values = [half_eps, rotation_A_equals_identity](const nuisance_arrays_of_a_leapfrog_step_t &arrays, const int first, const int end) {

            const double* __restrict velocity_us = arrays.velocity;
            const double* __restrict theta_us = arrays.theta;
            const double* __restrict grad_us = arrays.gradient;
            const double* __restrict M_inv_us = arrays.M_inv;
            const double* __restrict theta_hat = arrays.theta_hat;
            double* __restrict velocity_us_next = arrays.velocity_next;
            if (rotation_A_equals_identity) {
              for (int i = first; i < end; i++) {
                velocity_us_next[i] = velocity_us[i] +
                                      half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
              }
              return;
            }
            for (int i = first; i < end; i++) {
                velocity_us_next[i] = velocity_us[i] +
                                      half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
            }

        };
        //// (the arrays of a step: the chain's current nuisance values, their velocities and gradient, the
        ////  inverse masses, centres and this chain thread's arrays of the next values)
        const auto fn_nuisance_arrays_of_this_step = [&](const bool rotation_follows) {

            nuisance_arrays_of_a_leapfrog_step_t arrays;
            arrays.theta = theta_us;
            arrays.velocity = velocity_us;
            arrays.gradient = grad_us;
            arrays.M_inv = M_inv_us;
            arrays.theta_hat = theta_hat;
            arrays.theta_next = rotation_follows ? next_values->theta_next.data() : nullptr;
            arrays.velocity_next = next_values->velocity_next.data();
            return arrays;

        };
        //// (true once the gradient call of a step has made the nuisance step that follows it)
        bool nuisance_step_made_with_the_gradient = false;
        
        //// Stan's divergence test at every leapfrog step (base_nuts.hpp tests each new point against
        //// the energy at the start of the trajectory): a rise of more than energy_threshold_of_the_steps
        //// ends the trajectory with lp = -inf, so that the proposal is rejected and counted as a divergence
        const double energy_threshold_of_the_steps = 1000.0;
        //// (the nuisance part of the kinetic energy at the start, made once and handed to the joint iteration's energy_old,
        ////  the same expression on the same values there: velocity_proposed == velocity_0 here)
        const double nuisance_kinetic_sum_at_the_start = (velocity_us_vec_proposed_ref.array().square() * M_us_vec.array()).sum();
        fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_start = nuisance_kinetic_sum_at_the_start;
        //// (LP-SWAP-2: the reads before the first gradient call take the start: the l == 0 main and nuisance kicks and
        ////  the energy at the start; grad_us is repointed to the written vector after the l == 0 nuisance kick)
        grad_us = lp_and_grad_outs_at_the_start.data() + 1;
        const auto grad_main_at_the_start = lp_and_grad_outs_at_the_start.segment(1 + n_nuisance, n_params_main);
        const double energy_at_the_start =
              // - lp_and_grad_outs(0)
              - lp_and_grad_outs_at_the_start(0)
              + 0.5 * (velocity_main_vec_proposed_ref.array().square() / M_inv_main_vec.array()).sum()
              + 0.5 * nuisance_kinetic_sum_at_the_start;
        //// (the closing half kick of the nuisance values, as one pass: made at the last step when the gradient call did not
        ////  make it inside the chunks, so the kinetic energy of that step and energy_new read the stored velocities)
        const auto closing_kick_of_the_nuisance_values = [&]() {

            fn_pass_over_the_nuisance_values_on_the_WCP_threads_of_this_chain( LC_MVP_ws_structs, n_nuisance,
                                                                               n_threads_WCP,
                                                                               [&](const int first, const int end) {

                if (rotation_A_equals_identity) {
                  for (int i = first; i < end; i++) {
                    velocity_us[i] += half_eps * M_inv_us[i] * ((grad_us[i] + theta_us[i]) - theta_hat[i]);
                  }
                  return;
                }
                for (int i = first; i < end; i++) {
                    velocity_us[i] += half_eps * (M_inv_us[i] * grad_us[i] + (theta_us[i] - theta_hat[i]));
                }

            });

        };
        bool closing_kick_made_at_the_last_step = false;

        for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }
          
               //// ---- the main half kick and position update in ONE pass, the first step only: from the second step
               ////      on they are made in the pass after the previous step's gradient, below (the same arithmetic,
               ////      value by value, as v += 0.5 * eps * M_inv * g; theta += eps * v)
               // velocity_main_vec_proposed_ref.array() += 0.5 * eps * M_inv_main_vec.array() * grad_main.array();
               // theta_main_vec_proposed_ref.array() += eps * velocity_main_vec_proposed_ref.array();
               if (l == 0) {
                     const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
                     for (int first = 0; first < n_params_main; first += block) {
                           const int n = std::min(block, n_params_main - first);
                           //// (LP-SWAP-2: the start's gradient)
                           // velocity_main_vec_proposed_ref.segment(first, n).array() +=
                           //       0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array();
                           velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                 0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main_at_the_start.segment(first, n).array();
                           theta_main_vec_proposed_ref.segment(first, n).array() +=
                                 eps * velocity_main_vec_proposed_ref.segment(first, n).array();
                     }
               }

               //// the nuisance (closing half kick of the previous step,) half kick and rotation, in one pass
               // if (l == 0) nuisance_kick_and_rotation(false);
               // else        nuisance_kick_and_rotation(true);
               //// (from the second step on, not when the previous step's gradient call made it inside the
               ////  chunks)
               if (l == 0)                                      nuisance_kick_and_rotation(false);
               else if (!nuisance_step_made_with_the_gradient) nuisance_kick_and_rotation(true);
               //// (LP-SWAP-2: from here on every read of the gradient is of the written vector: the arrays of the step,
               ////  the closing kicks, captured by reference)
               grad_us = lp_and_grad_outs.data() + 1;

               if (chunk_local_leapfrog_step_of_the_library) {
                     const bool rotation_follows = (l + 1 < L_ii);
                     const nuisance_arrays_of_a_leapfrog_step_t arrays = fn_nuisance_arrays_of_this_step(
                                                                           rotation_follows);
                     const auto gradient_call = [&]() {

                           fn_lp_grad_InPlace( lp_and_grad_outs,
                                               Model_type,
                                               force_autodiff,
                                               force_PartialLog,
                                               multi_attempts,
                                               theta_main_vec_proposed_ref,
                                               theta_us_vec_proposed_ref,
                                               y_ref,
                                               grad_option,
                                               Model_args_as_cpp_struct,
                                               Stan_model_as_cpp_struct,
                                               LC_MVP_ws_structs,
                                               n_threads_WCP);

                     };
                     nuisance_step_made_with_the_gradient = rotation_follows ?
                           fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values( gradient_call,
                                                                                                       lp_and_grad_outs,
                                                                                                       arrays,
                                                                                                       closing_kick_kick_and_rotation_into_the_next_values,
                                                                                                       n_nuisance,
                                                                                                       next_values->values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                                                                                                       fn_chain_runtime_workspace(LC_MVP_ws_structs).
                                                                                                             chunk_local_leapfrog_step_of_this_gradient_call) :
                           fn_gradient_call_with_the_chunk_local_leapfrog_step_of_the_nuisance_values( gradient_call,
                                                                                                       lp_and_grad_outs,
                                                                                                       arrays,
                                                                                                       closing_kick_into_the_next_values,
                                                                                                       n_nuisance,
                                                                                                       next_values->values_read_outside_their_own_chunk_in_the_previous_gradient_call,
                                                                                                       fn_chain_runtime_workspace(LC_MVP_ws_structs).
                                                                                                             chunk_local_leapfrog_step_of_this_gradient_call);
               } else {
                     fn_lp_grad_InPlace( lp_and_grad_outs,
                                         Model_type,
                                         force_autodiff,
                                         force_PartialLog,
                                         multi_attempts,
                                         theta_main_vec_proposed_ref,
                                         theta_us_vec_proposed_ref,
                                         y_ref,
                                         grad_option,
                                         Model_args_as_cpp_struct,
                                         Stan_model_as_cpp_struct,
                                         LC_MVP_ws_structs,
                                         n_threads_WCP);
               }
               if (!std::isfinite(lp_and_grad_outs(0))) return;
               //// grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   (grad_main is a view now)
               
               //// ---- the main closing half kick, the main part of the energy of the step and (but after the last step)
               ////      the next step's main half kick and position update, in ONE pass over the main parameters, block
               ////      by block (values_per_block_of_the_nuisance_pass_on_the_WCP_threads values, in the L1 between the
               ////      three expressions): the same Eigen expressions, value by value, as the separate passes, so each
               ////      step reads v, M_inv, g and theta from memory and writes v and theta once (48 bytes per main
               ////      parameter, where the passes moved 104). The sum is the sum of the blocks' sums, so only its last
               ////      bits differ from one sum over all; it is read only by the divergence test of the step below,
               ////      never by the energy of the accept step (fn_diffusion_HMC_dual_single_iter_InPlace_process)
               // velocity_main_vec_proposed_ref.array() += 0.5 * eps * M_inv_main_vec.array() * grad_main.array();
               double kinetic_main = 0.0;
               {
                     const bool next_step_follows = (l + 1 < L_ii);
                     const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
                     for (int first = 0; first < n_params_main; first += block) {
                           const int n = std::min(block, n_params_main - first);
                           velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                 0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array();
                           kinetic_main += (velocity_main_vec_proposed_ref.segment(first, n).array().square() /
                                            M_inv_main_vec.segment(first, n).array()).sum();
                           if (next_step_follows) {
                                 velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                       0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array();
                                 theta_main_vec_proposed_ref.segment(first, n).array() +=
                                       eps * velocity_main_vec_proposed_ref.segment(first, n).array();
                           }
                     }
               }

               //// Evaluate the nuisance kinetic energy at the closing half-kick, before taking the next values.
              //// (at the last step, when the gradient call did not make it inside the chunks: the closing half kick made
              ////  first, in its own pass, and the kinetic energy read from the stored velocities, 2 reads in place of the
              ////  inline 6; the same sum is energy_new's, handed over through the workspace)
              const bool closing_kick_made_at_this_step = (l + 1 == L_ii) && !nuisance_step_made_with_the_gradient;
              if (closing_kick_made_at_this_step) {
                    closing_kick_of_the_nuisance_values();
                    closing_kick_made_at_the_last_step = true;
              }
              {
                    //// (the closing half kick inside it in the form of the rotation: A = I or A = M)
                    //// (KE1: at the last step, when the gradient call made the closing half kick inside the chunks, the
                    ////  kicked velocities are already in velocity_next: their sum, 2 reads in place of the inline 6, is
                    ////  energy_new's own expression on the storage swapped into the proposal below, so it is handed over)
                    const bool closing_kick_made_in_the_chunks_at_this_step = (l + 1 == L_ii) && nuisance_step_made_with_the_gradient;
                    const double kinetic_us_of_the_step = closing_kick_made_at_this_step ?
                          (velocity_us_vec_proposed_ref.array().square() * M_us_vec.array()).sum() :
                          closing_kick_made_in_the_chunks_at_this_step ?
                          (next_values->velocity_next.array().square() * M_us_vec.array()).sum() :
                          rotation_A_equals_identity ?
                          (M_us_vec.array() *
                                (velocity_us_vec_proposed_ref.array() + half_eps * M_inv_us_vec.array() *
                                 (lp_and_grad_outs.segment(1, n_nuisance).array() +
                                  (theta_us_vec_proposed_ref.array() - theta_hat_us_vec.array()))).square()).sum() :
                          (M_us_vec.array() *
                                (velocity_us_vec_proposed_ref.array() + half_eps *
                                 (M_inv_us_vec.array() * lp_and_grad_outs.segment(1, n_nuisance).array() +
                                  (theta_us_vec_proposed_ref.array() - theta_hat_us_vec.array()))).square()).sum();
                    //// (the stored-velocity sum of the last step is energy_new's nuisance sum: handed over)
                    if (closing_kick_made_at_this_step || closing_kick_made_in_the_chunks_at_this_step) {
                          fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_end = kinetic_us_of_the_step;
                    }
                    const double energy_of_the_step =
                          - lp_and_grad_outs(0)
                          + 0.5 * kinetic_main
                          + 0.5 * kinetic_us_of_the_step;
                    if (energy_of_the_step - energy_at_the_start > energy_threshold_of_the_steps) {
                          lp_and_grad_outs(0) = - std::numeric_limits<double>::infinity();
                          return;
                    }
              }
                     if (nuisance_step_made_with_the_gradient) {
                           //// (the next values taken over: the storage of the vectors swapped, no copy)
                           if (l + 1 < L_ii) theta_us_vec_proposed_ref.swap(next_values->theta_next);
                           velocity_us_vec_proposed_ref.swap(next_values->velocity_next);
                           theta_us = theta_us_vec_proposed_ref.data();
                           velocity_us = velocity_us_vec_proposed_ref.data();
                     }
        }

        //// ---- the last step's closing half kick of the nuisance parameters (unless the last step's gradient
        ////      call made it inside the chunks)
        //// (or when the last step made it itself, closing_kick_made_at_the_last_step)
        if (!nuisance_step_made_with_the_gradient && !closing_kick_made_at_the_last_step) {
              closing_kick_of_the_nuisance_values();
        }

}



inline void leapfrog_integrator_diag_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_InPlace(  Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                                                 Eigen::Matrix<double, -1, 1> &velocity_us_vec_proposed_ref,
                                                                                                 Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                                                 Eigen::Matrix<double, -1, 1> &theta_us_vec_proposed_ref,
                                                                                                 Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                                                 ////
                                                                                                 Eigen::Matrix<double, -1, 1> &us_theta_vec_current_segment,
                                                                                                 Eigen::Matrix<double, -1, 1> &us_velocity_vec_current_segment,
                                                                                                 ////
                                                                                                 const Eigen::Matrix<double, -1, 1> &theta_main_vec_initial_ref,
                                                                                                 const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                                                 const Eigen::Matrix<double, -1, 1> &M_inv_main_vec,
                                                                                                 const Eigen::Matrix<double, -1, 1> &M_us_vec,
                                                                                                 const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                                                 const int L_ii,
                                                                                                 const double eps,
                                                                                                 const std::string &Model_type,
                                                                                                 const bool force_autodiff,
                                                                                                 const bool force_PartialLog,
                                                                                                 const bool multi_attempts,
                                                                                                 const std::string &grad_option,
                                                                                                 const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                                                 const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                                                 std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                                                 const int n_threads_WCP,
                                                                                                 std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                                    const std::string,
                                                                                                                    const bool,
                                                                                                                    const bool,
                                                                                                                    const bool,
                                                                                                                    const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                                    const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                                    const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                                    const std::string,
                                                                                                                    const Model_fn_args_struct &,
                                                                                                                    const Stan_model_struct &,
                                                                                                                    std::vector<LC_MVP_workspace_struct> &,
                                                                                                                    const int &)> fn_lp_grad_InPlace
) {
  
        const int n_nuisance = Model_args_as_cpp_struct.n_nuisance;
        const int n_params_main = Model_args_as_cpp_struct.n_params_main;
        
        const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place (no copy), as at line 66
        
        const double cos_eps = std::cos(eps);
        const double sin_eps = std::sin(eps);
        
        //// Stan's divergence test at every leapfrog step (base_nuts.hpp tests each new point against
        //// the energy at the start of the trajectory): a rise of more than energy_threshold_of_the_steps
        //// ends the trajectory with lp = -inf, so that the proposal is rejected and counted as a divergence
        const double energy_threshold_of_the_steps = 1000.0;
        const double energy_at_the_start =
              - lp_and_grad_outs(0)
              + 0.5 * (velocity_main_vec_proposed_ref.array().square() / M_inv_main_vec.array()).sum()
              + 0.5 * velocity_us_vec_proposed_ref.squaredNorm();

        for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }
                
                // ---- Half kick and position update: main, in ONE pass, the first step only: from the second step on
                //      they are made in the pass after the previous step's gradient, below (the same arithmetic, value
                //      by value, as v += 0.5 * eps * M_inv * g; theta += eps * v; the nuisance half kick between them
                //      reads none of the main values)
                // velocity_main_vec_proposed_ref.array() += 0.5 * eps * M_inv_main_vec.array() * grad_main.array();
                if (l == 0) {
                      const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
                      for (int first = 0; first < n_params_main; first += block) {
                            const int n = std::min(block, n_params_main - first);
                            velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                  0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array();
                            theta_main_vec_proposed_ref.segment(first, n).array() +=
                                  eps * velocity_main_vec_proposed_ref.segment(first, n).array();
                      }
                }

                // ---- Half kick: nuisance ----
                // v += (eps/2) * (M⁻¹ * grad_log_post + (θ - θ̂))
                velocity_us_vec_proposed_ref.array() += 0.5 * eps * (lp_and_grad_outs.segment(1, n_nuisance).array() + theta_us_vec_proposed_ref.array());


                // ---- Position update: main: in the pass above (the first step) or after the previous step's gradient ----
                // theta_main_vec_proposed_ref.array() += eps * velocity_main_vec_proposed_ref.array();
                
                // ---- Position update: nuisance (ROTATION around θ̂) ----
                us_theta_vec_current_segment = theta_us_vec_proposed_ref;
                us_velocity_vec_current_segment      = velocity_us_vec_proposed_ref;
                
                theta_us_vec_proposed_ref.array()    = cos_eps * us_theta_vec_current_segment.array()    + sin_eps * us_velocity_vec_current_segment.array();
                velocity_us_vec_proposed_ref.array() = cos_eps * us_velocity_vec_current_segment.array() - sin_eps * us_theta_vec_current_segment.array();
                
                // ---- Recompute gradient ----
                fn_lp_grad_InPlace( lp_and_grad_outs,
                                    Model_type,
                                    force_autodiff,
                                    force_PartialLog,
                                    multi_attempts,
                                    theta_main_vec_proposed_ref,
                                    theta_us_vec_proposed_ref,
                                    y_ref,
                                    grad_option,
                                    Model_args_as_cpp_struct,
                                    Stan_model_as_cpp_struct,
                                    LC_MVP_ws_structs,
                                    n_threads_WCP);
                if (!std::isfinite(lp_and_grad_outs(0))) return;
                //// grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   (grad_main is a view now)
                
                // ---- Half kick: main, with the main part of the energy of the step and (but after the last step) the
                //      next step's main half kick and position update, in ONE pass over the main parameters, block by
                //      block (values_per_block_of_the_nuisance_pass_on_the_WCP_threads values, in the L1 between the
                //      three expressions): the same Eigen expressions, value by value, as the separate passes, so each
                //      step reads v, M_inv, g and theta from memory and writes v and theta once (48 bytes per main
                //      parameter, where the passes moved 104). The sum is the sum of the blocks' sums, so only its last
                //      bits differ from one sum over all; it is read only by the divergence test of the step below,
                //      never by the energy of the accept step (fn_diffusion_HMC_dual_single_iter_InPlace_process). The
                //      nuisance half kick after it reads none of the main values.
                // velocity_main_vec_proposed_ref.array() += 0.5 * eps * M_inv_main_vec.array() * grad_main.array();
                double kinetic_main = 0.0;
                {
                      const bool next_step_follows = (l + 1 < L_ii);
                      const int block = values_per_block_of_the_nuisance_pass_on_the_WCP_threads;
                      for (int first = 0; first < n_params_main; first += block) {
                            const int n = std::min(block, n_params_main - first);
                            velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                  0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array();
                            kinetic_main += (velocity_main_vec_proposed_ref.segment(first, n).array().square() /
                                             M_inv_main_vec.segment(first, n).array()).sum();
                            if (next_step_follows) {
                                  velocity_main_vec_proposed_ref.segment(first, n).array() +=
                                        0.5 * eps * M_inv_main_vec.segment(first, n).array() * grad_main.segment(first, n).array();
                                  theta_main_vec_proposed_ref.segment(first, n).array() +=
                                        eps * velocity_main_vec_proposed_ref.segment(first, n).array();
                            }
                      }
                }

                // ---- Half kick: nuisance (with new θ) ----
                velocity_us_vec_proposed_ref.array() += 0.5 * eps * (lp_and_grad_outs.segment(1, n_nuisance).array() + theta_us_vec_proposed_ref.array());

              {
                    const double energy_of_the_step =
                          - lp_and_grad_outs(0)
                          + 0.5 * kinetic_main
                          + 0.5 * velocity_us_vec_proposed_ref.squaredNorm();
                    if (energy_of_the_step - energy_at_the_start > energy_threshold_of_the_steps) {
                          lp_and_grad_outs(0) = - std::numeric_limits<double>::infinity();
                          return;
                    }
              }
        }
  
}

 

// ============================================================
// SINGLE ITERATION — diffusion-pathspace dual (general M_us)
// ============================================================
//// Changes from standard dual:
//   1. Nuisance velocity sampled as N(0, M_us⁻¹)
//   2. Calls diffusion leapfrog (rotation around θ̂ + corrected kick)
//   3. Nuisance kinetic energy = ½v_us'M_us v_us
// ============================================================
 
template<typename T = RNG_TYPE_dqrng>
inline void fn_diffusion_HMC_dual_single_iter_InPlace_process(    HMCResult &result_input,
                                                                         T &rng_main,
                                                                         T &rng_nuisance,
                                                                         const std::string &Model_type,
                                                                         const bool force_autodiff,
                                                                         const bool force_PartialLog,
                                                                         const bool multi_attempts,
                                                                         const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                         const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                         EHMC_fn_args_struct &EHMC_args_as_cpp_struct,
                                                                         const EHMC_Metric_struct &EHMC_Metric_struct_as_cpp_struct,
                                                                         const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                         std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                         const int n_threads_WCP,
                                                                         bool *current_lp_grad_valid,
                                                                         const bool swap_the_state
) {
  
  const int N = Model_args_as_cpp_struct.N;
  const int n_nuisance = Model_args_as_cpp_struct.n_nuisance;
  const int n_params_main = Model_args_as_cpp_struct.n_params_main;
  const int n_params = n_params_main + n_nuisance;
  
  const std::string grad_option = "all";
  const std::string metric_shape_main = EHMC_Metric_struct_as_cpp_struct.metric_shape_main;
  
  double U_x_initial = 0.0;
  double U_x_prop = 0.0;
  double log_posterior_prop = 0.0;
  double log_posterior_0 = 0.0;
  double log_ratio = 0.0;
  double energy_old = 0.0;
  double energy_new = 0.0;
  
  //// (P1-main: with a diag metric the main theta_0 is copied in the one pass of the main draws below)
  // result_input.main_theta_vec_0() = result_input.main_theta_vec();
  const bool main_draws_in_one_pass = (metric_shape_main == "diag");
  if (!main_draws_in_one_pass) result_input.main_theta_vec_0() = result_input.main_theta_vec();
  //// (the nuisance theta_0 is copied in the one pass of the nuisance draws below)
  // result_input.us_theta_vec_0()   = result_input.us_theta_vec();
  //// (the two nuisance kinetic sums of this trajectory: NaN until the diag integrator makes them, so a path that leaves
  ////  early, or another integrator, never hands over the last trajectory's; energy_old / energy_new then make them)
  fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_start = std::numeric_limits<double>::quiet_NaN();
  fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_end = std::numeric_limits<double>::quiet_NaN();
  //// (LP-SWAP-2 + DV1, the swap path of the diag kick_flow_kick integrator, leapfrog_integrator_diag_M_diffusion_HMC_dual_InPlace,
  ////  the one integrator given the start apart: the gradient of the trajectory is written into lp_and_grad_outs_0, the current
  ////  state's stays in lp_and_grad_outs, so no copy is made; the accept swaps them, a reject touches neither. The other
  ////  integrators and every path off the swap gate keep the copy.)
  //// (ID1: the Id test, worked out once an iteration for the gate and the branch below that runs: under an all-zero
  ////  centre each .all() reads every nuisance value)
  const bool the_integrator_is_Id_M_us_zero_theta_us = (EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec.array() == 0.0).all() &&
                                                       (EHMC_Metric_struct_as_cpp_struct.M_us_vec.array() == 1.0).all();
  const bool lp_swap = swap_the_state && (metric_shape_main == "diag") &&
                       (EHMC_args_as_cpp_struct.diffusion_HMC_integrator != "flow_kick_flow") &&
                       !the_integrator_is_Id_M_us_zero_theta_us;
  //// (DV1: every current main and nuisance value finite, read in the draw passes, which read each current value anyway:
  ////  the theta half of check_state_valid at no pass of its own)
  bool current_theta_finite = true;

  {
    // ---- Draw velocity for main: ----
    //// (the draws go straight into the velocities made once with HMCResult and are scaled in place, as the
    ////  main-only process draws them: no vector is made per iteration; the same draws in the same order)
    //// (P1-main, diag: one pass over the main values in place of five: theta_0 and theta_proposed copied from theta,
    ////  and the draws of generate_random_std_norm_vec_InPlace, from a fresh std::normal_distribution, in the same order
    ////  from rng_main, scaled by sqrt(M_inv_main) into velocity_0 and velocity_proposed: the same values)
    if (main_draws_in_one_pass) {
      std::normal_distribution<double> dist_main(0.0, 1.0);
      const int n_main_of_the_draws = static_cast<int>(result_input.main_velocity_0_vec().size());
      const double* __restrict theta_main_current = result_input.main_theta_vec().data();
      double* __restrict theta_main_0 = result_input.main_theta_vec_0().data();
      double* __restrict theta_main_of_the_proposal = result_input.main_theta_vec_proposed().data();
      double* __restrict velocity_main_0 = result_input.main_velocity_0_vec().data();
      double* __restrict velocity_main_of_the_proposal = result_input.main_velocity_vec_proposed().data();
      const double* __restrict M_inv_main_of_the_draws = EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec.data();
      for (int i = 0; i < n_main_of_the_draws; i++) {
            const double theta_i = theta_main_current[i];
            //// (TZ1: theta_0 is read only by the copy-reject, off the swap gate)
            // theta_main_0[i] = theta_i;
            if (!swap_the_state) theta_main_0[i] = theta_i;
            current_theta_finite = current_theta_finite && std::isfinite(theta_i);
            theta_main_of_the_proposal[i] = theta_i;
            const double velocity_i = dist_main(rng_main) * std::sqrt(M_inv_main_of_the_draws[i]);
            velocity_main_0[i] = velocity_i;
            velocity_main_of_the_proposal[i] = velocity_i;
      }
    } else {
      generate_random_std_norm_vec_InPlace(result_input.main_velocity_0_vec(), rng_main);
      //// (dense: the product into main_velocity_vec_proposed, overwritten below, then copied back: no temporary)
      if (metric_shape_main == "dense") {
            result_input.main_velocity_vec_proposed().noalias() = EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main_chol * result_input.main_velocity_0_vec();
            result_input.main_velocity_0_vec() = result_input.main_velocity_vec_proposed();
      }
    }

    // ---- Draw velocity for nuisance: v ~ N(0, M_us⁻¹) ----
    //// (one pass over the nuisance values in place of five: theta_0 and theta_proposed copied from theta, and the draws
    ////  of generate_random_std_norm_vec_InPlace, from a fresh std::normal_distribution, in the same order from
    ////  rng_nuisance, scaled by sqrt(M_inv_us) into velocity_0 and velocity_proposed: the same values)
    {
      // generate_random_std_norm_vec_InPlace(result_input.us_velocity_0_vec(), rng_nuisance);
      // result_input.us_velocity_0_vec().array() = result_input.us_velocity_0_vec().array() * EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec.array().sqrt();
      std::normal_distribution<double> dist(0.0, 1.0);
      const double* __restrict theta_us_current = result_input.us_theta_vec().data();
      double* __restrict theta_us_0 = result_input.us_theta_vec_0().data();
      double* __restrict theta_us_of_the_proposal = result_input.us_theta_vec_proposed().data();
      double* __restrict velocity_us_0 = result_input.us_velocity_0_vec().data();
      double* __restrict velocity_us_of_the_proposal = result_input.us_velocity_vec_proposed().data();
      const double* __restrict M_inv_us_of_the_draws = EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec.data();
      for (int i = 0; i < n_nuisance; i++) {
            const double theta_i = theta_us_current[i];
            //// (TZ1-us: theta_0 is read only by the copy-reject, off the swap gate)
            // theta_us_0[i] = theta_i;
            if (!swap_the_state) theta_us_0[i] = theta_i;
            current_theta_finite = current_theta_finite && std::isfinite(theta_i);
            //// (TH1-us: on lp_swap the proposal theta is first written by the integrator's l == 0 rotation, from the current theta)
            // theta_us_of_the_proposal[i] = theta_i;
            if (!lp_swap) theta_us_of_the_proposal[i] = theta_i;
            const double velocity_i = dist(rng_nuisance) * std::sqrt(M_inv_us_of_the_draws[i]);
            //// (V0-us: velocity_0 is read on lp_swap by nothing: energy_old takes the integrator's start sum)
            // velocity_us_0[i] = velocity_i;
            if (!lp_swap) velocity_us_0[i] = velocity_i;
            velocity_us_of_the_proposal[i] = velocity_i;
      }
    }
    
    {
      {
        try {
          
          //// (P1-main: with a diag metric the main proposal's velocity and theta are made in the one pass above)
          // result_input.main_velocity_vec_proposed() = result_input.main_velocity_0_vec();
          // result_input.main_theta_vec_proposed() = result_input.main_theta_vec_0();
          if (!main_draws_in_one_pass) {
                result_input.main_velocity_vec_proposed() = result_input.main_velocity_0_vec();
                result_input.main_theta_vec_proposed() = result_input.main_theta_vec_0();
          }
          //// (the nuisance proposal's velocity and theta are made in the one pass of the nuisance draws above)
          // result_input.us_velocity_vec_proposed() = result_input.us_velocity_0_vec();
          // result_input.us_theta_vec_proposed() = result_input.us_theta_vec_0();

          // ---- Compute L ----
          if (EHMC_args_as_cpp_struct.tau_main < EHMC_args_as_cpp_struct.eps_main) {
            EHMC_args_as_cpp_struct.tau_main = EHMC_args_as_cpp_struct.eps_main;
          }
          //// burn-in with share_tau_ii_across_chains: tau_main_ii was set (identically for every chain) by the burn-in worker
          if (!EHMC_args_as_cpp_struct.randomize_tau) {
            EHMC_args_as_cpp_struct.tau_main_ii = EHMC_args_as_cpp_struct.tau_main;
          } else if (!EHMC_args_as_cpp_struct.use_given_tau_main_ii) {
            EHMC_args_as_cpp_struct.tau_main_ii = fn_generate_burnin_tau_ii(LC_MVP_ws_structs, EHMC_args_as_cpp_struct.tau_main,
                                                                            rng_main,
                                                                            true);
          }
          if (EHMC_args_as_cpp_struct.tau_main_ii < EHMC_args_as_cpp_struct.eps_main) {
            EHMC_args_as_cpp_struct.tau_main_ii = EHMC_args_as_cpp_struct.eps_main;
          }
          const int L_ii = fn_number_of_leapfrog_steps_from_tau_eps_and_max_L(
              EHMC_args_as_cpp_struct.tau_main_ii,
              EHMC_args_as_cpp_struct.eps_main,
              EHMC_args_as_cpp_struct.max_L);
          EHMC_args_as_cpp_struct.L_main_ii = L_ii;  //// recorded per iteration with debug = TRUE
          
          // ---- Initial lp: BOTH orderings reuse the current-state evaluation within a caller-owned
          //// sequence of trajectories for the same target. It is valid for KFK exactly as for FKF: the
          //// last evaluation of a KFK trajectory is at the proposal (kept on accept), a reject/divergence
          // restores lp_and_grad_outs_0 (the current state), and an exception clears the flag. KFK used
          //// to recompute it every iteration - one uncounted gradient per iteration (1 / (L + 1) of the
          //// sampling time) giving bit-identical values. Burn-in passes a fresh (false) flag per call. ----
          const bool reuse_initial_lp =
              current_lp_grad_valid != nullptr && *current_lp_grad_valid;
          if (!reuse_initial_lp) {
              if (current_lp_grad_valid != nullptr) *current_lp_grad_valid = false;
              fn_lp_grad_InPlace( result_input.lp_and_grad_outs(),
                                  Model_type,
                                  force_autodiff,
                                  force_PartialLog,
                                  multi_attempts,
                                  result_input.main_theta_vec(),
                                  result_input.us_theta_vec(),
                                  y_ref,
                                  grad_option,
                                  Model_args_as_cpp_struct,
                                  Stan_model_as_cpp_struct,
                                  LC_MVP_ws_structs,
                                  n_threads_WCP);
              if (EHMC_args_as_cpp_struct.diffusion_HMC_integrator == "flow_kick_flow" &&
                  !std::isfinite(result_input.lp_and_grad_outs()(0))) {

                  throw std::runtime_error("Nonfinite initial density in joint diffusion HMC.");

              }
          }

          log_posterior_0 = result_input.lp_and_grad_outs()(0);
          U_x_initial = -log_posterior_0;

          //// (LP-SWAP-2: on lp_swap the trajectory writes lp_and_grad_outs_0 and the start stays in lp_and_grad_outs: no copy)
          // result_input.lp_and_grad_outs_0() = result_input.lp_and_grad_outs(); // ----
          if (!lp_swap) result_input.lp_and_grad_outs_0() = result_input.lp_and_grad_outs(); // ----
          // Both rejection methods restore this evaluation; acceptance retains
          //// the freshly evaluated endpoint. Metric changes do not change lp.
          if (current_lp_grad_valid != nullptr) *current_lp_grad_valid = true;
          
          // ---- Leapfrog (w/ diffusion-pathspace HMC for nuisance) ----
          // Eigen::Matrix<double, -1, 1>  us_theta_vec_current_segment =     result_input.us_theta_vec();
          // Eigen::Matrix<double, -1, 1>  us_velocity_vec_current_segment =  result_input.us_velocity_vec();
          //// (the rotation of the nuisance values for the kick-flow-kick integrators below: A = M or A = I)
          fn_chain_runtime_workspace(LC_MVP_ws_structs).diffusion_rotation_A_equals_identity =
                EHMC_args_as_cpp_struct.diffusion_rotation_A_equals_identity;
          if (EHMC_args_as_cpp_struct.diffusion_rotation_A_equals_identity &&
              (EHMC_args_as_cpp_struct.diffusion_HMC_integrator == "flow_kick_flow")) {
                throw std::runtime_error("diffusion_rotation_A_equals_identity = TRUE needs diffusion_HMC_integrator = kick_flow_kick.");
          }
          //// (a check, printed once per chain per call, no output per step: the integrator taken below, the rotation as
          ////  read from the workspace, the sizes, and this trajectory's eps, tau and L)
          if (!fn_chain_runtime_workspace(LC_MVP_ws_structs).integrator_of_this_chain_printed) {
                fn_chain_runtime_workspace(LC_MVP_ws_structs).integrator_of_this_chain_printed = true;
                const bool integrator_is_Id_M_us_zero_theta_us = (EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec.array() == 0.0).all() &&
                                                                 (EHMC_Metric_struct_as_cpp_struct.M_us_vec.array() == 1.0).all();
                std::fprintf(stderr,
                             "NicoStan sampler check: chain %d, iteration %d: leapfrog_integrator_%s_M_diffusion_HMC_dual%s%s_InPlace | rotation_A_equals_identity (workspace): %d | n_nuisance: %d | n_params_main: %d | eps_main: %.6g | tau_main: %.6g | L: %d\n",
                             fn_chain_runtime_workspace(LC_MVP_ws_structs).failed_gradient_message_state.chain,
                             fn_chain_runtime_workspace(LC_MVP_ws_structs).failed_gradient_message_state.iteration,
                             (metric_shape_main == "dense") ? "dense" : "diag",
                             integrator_is_Id_M_us_zero_theta_us ? "_Id_M_us_zero_theta_us" : "",
                             (EHMC_args_as_cpp_struct.diffusion_HMC_integrator == "flow_kick_flow") ? "_flow_kick_flow" : "",
                             static_cast<int>(fn_chain_runtime_workspace(LC_MVP_ws_structs).diffusion_rotation_A_equals_identity),
                             n_nuisance,
                             n_params_main,
                             EHMC_args_as_cpp_struct.eps_main,
                             EHMC_args_as_cpp_struct.tau_main,
                             L_ii);
          }

          if (EHMC_args_as_cpp_struct.diffusion_HMC_integrator == "flow_kick_flow") {
              
              if (metric_shape_main == "dense") {
                  
                  // if ((EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec.array() == 0.0).all() &&
                  //     (EHMC_Metric_struct_as_cpp_struct.M_us_vec.array() == 1.0).all()) {
                  if (the_integrator_is_Id_M_us_zero_theta_us) {   //// (ID1: made once, above the draws)
                    
                       leapfrog_integrator_dense_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_flow_kick_flow_InPlace(
                                                                                                       result_input.main_velocity_vec_proposed(),
                                                                                                       result_input.us_velocity_vec_proposed(),
                                                                                                       result_input.main_theta_vec_proposed(),
                                                                                                       result_input.us_theta_vec_proposed(),
                                                                                                       result_input.lp_and_grad_outs(),
                                                                                                       result_input.us_theta_vec_current_segment(),
                                                                                                       result_input.us_velocity_vec_current_segment(),
                                                                                                       result_input.main_theta_vec(),
                                                                                                       result_input.us_theta_vec(),
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                                       y_ref,
                                                                                                       L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                                       Model_type,
                                                                                                       force_autodiff, force_PartialLog, multi_attempts,
                                                                                                       grad_option,
                                                                                                       Model_args_as_cpp_struct,
                                                                                                       Stan_model_as_cpp_struct, 
                                                                                                       LC_MVP_ws_structs,
                                                                                                       n_threads_WCP,
                                                                                                       fn_lp_grad_InPlace);
                    
                  } else {
                    
                       leapfrog_integrator_dense_M_diffusion_HMC_dual_flow_kick_flow_InPlace(
                                                                                                       result_input.main_velocity_vec_proposed(),
                                                                                                       result_input.us_velocity_vec_proposed(),
                                                                                                       result_input.main_theta_vec_proposed(),
                                                                                                       result_input.us_theta_vec_proposed(),
                                                                                                       result_input.lp_and_grad_outs(),
                                                                                                       result_input.us_theta_vec_current_segment(),
                                                                                                       result_input.us_velocity_vec_current_segment(),
                                                                                                       result_input.main_theta_vec(),
                                                                                                       result_input.us_theta_vec(),
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec,
                                                                                                       y_ref,
                                                                                                       L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                                       Model_type,
                                                                                                       force_autodiff, force_PartialLog, multi_attempts,
                                                                                                       grad_option,
                                                                                                       Model_args_as_cpp_struct,
                                                                                                       Stan_model_as_cpp_struct, 
                                                                                                       LC_MVP_ws_structs,
                                                                                                       n_threads_WCP,
                                                                                                       fn_lp_grad_InPlace);
                    
                  }
                
              } else if (metric_shape_main == "diag") {
                  
                  // if ((EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec.array() == 0.0).all() &&
                  //     (EHMC_Metric_struct_as_cpp_struct.M_us_vec.array() == 1.0).all()) {
                  if (the_integrator_is_Id_M_us_zero_theta_us) {   //// (ID1: made once, above the draws)
                    
                       leapfrog_integrator_diag_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_flow_kick_flow_InPlace(
                                                                                                       result_input.main_velocity_vec_proposed(),
                                                                                                       result_input.us_velocity_vec_proposed(),
                                                                                                       result_input.main_theta_vec_proposed(),
                                                                                                       result_input.us_theta_vec_proposed(),
                                                                                                       result_input.lp_and_grad_outs(),
                                                                                                       result_input.us_theta_vec_current_segment(),
                                                                                                       result_input.us_velocity_vec_current_segment(),
                                                                                                       result_input.main_theta_vec(),
                                                                                                       result_input.us_theta_vec(),
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                                       y_ref,
                                                                                                       L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                                       Model_type,
                                                                                                       force_autodiff, force_PartialLog, multi_attempts,
                                                                                                       grad_option,
                                                                                                       Model_args_as_cpp_struct,
                                                                                                       Stan_model_as_cpp_struct, 
                                                                                                       LC_MVP_ws_structs,
                                                                                                       n_threads_WCP,
                                                                                                       fn_lp_grad_InPlace);
                    
                  } else {
                    
                       leapfrog_integrator_diag_M_diffusion_HMC_dual_flow_kick_flow_InPlace(
                                                                                                       result_input.main_velocity_vec_proposed(),
                                                                                                       result_input.us_velocity_vec_proposed(),
                                                                                                       result_input.main_theta_vec_proposed(),
                                                                                                       result_input.us_theta_vec_proposed(),
                                                                                                       result_input.lp_and_grad_outs(),
                                                                                                       result_input.us_theta_vec_current_segment(),
                                                                                                       result_input.us_velocity_vec_current_segment(),
                                                                                                       result_input.main_theta_vec(),
                                                                                                       result_input.us_theta_vec(),
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                                       EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec,
                                                                                                       y_ref,
                                                                                                       L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                                       Model_type,
                                                                                                       force_autodiff, force_PartialLog, multi_attempts,
                                                                                                       grad_option,
                                                                                                       Model_args_as_cpp_struct,
                                                                                                       Stan_model_as_cpp_struct, 
                                                                                                       LC_MVP_ws_structs,
                                                                                                       n_threads_WCP,
                                                                                                       fn_lp_grad_InPlace);
                    
                  }
                
              }
              
          } else if (metric_shape_main == "dense") {
                  
                  // if ((EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec.array() == 0.0).all() &&
                  //     (EHMC_Metric_struct_as_cpp_struct.M_us_vec.array() == 1.0).all()) {
                  if (the_integrator_is_Id_M_us_zero_theta_us) {   //// (ID1: made once, above the draws)
                    
                       leapfrog_integrator_dense_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_InPlace(  result_input.main_velocity_vec_proposed(),
                                                                                                      result_input.us_velocity_vec_proposed(),
                                                                                                      result_input.main_theta_vec_proposed(),
                                                                                                      result_input.us_theta_vec_proposed(),
                                                                                                      result_input.lp_and_grad_outs(),
                                                                                                      result_input.us_theta_vec_current_segment(),
                                                                                                      result_input.us_velocity_vec_current_segment(),
                                                                                                      result_input.main_theta_vec(),
                                                                                                      result_input.us_theta_vec(),
                                                                                                      EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main,
                                                                                                      EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                                      y_ref,
                                                                                                      L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                                      Model_type,
                                                                                                      force_autodiff, force_PartialLog, multi_attempts,
                                                                                                      grad_option,
                                                                                                      Model_args_as_cpp_struct,
                                                                                                      Stan_model_as_cpp_struct, 
                                                                                                      LC_MVP_ws_structs,
                                                                                                      n_threads_WCP,
                                                                                                      fn_lp_grad_InPlace);
                    
                  } else { 
                  
                       leapfrog_integrator_dense_M_diffusion_HMC_dual_InPlace(  result_input.main_velocity_vec_proposed(),
                                                                                result_input.us_velocity_vec_proposed(),
                                                                                result_input.main_theta_vec_proposed(),
                                                                                result_input.us_theta_vec_proposed(),
                                                                                result_input.lp_and_grad_outs(),
                                                                                result_input.us_theta_vec_current_segment(),
                                                                                result_input.us_velocity_vec_current_segment(),
                                                                                result_input.main_theta_vec(),
                                                                                result_input.us_theta_vec(),
                                                                                EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main,
                                                                                EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec,
                                                                                EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec,
                                                                                y_ref,
                                                                                L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                Model_type,
                                                                                force_autodiff, force_PartialLog, multi_attempts,
                                                                                grad_option,
                                                                                Model_args_as_cpp_struct,
                                                                                Stan_model_as_cpp_struct, 
                                                                                LC_MVP_ws_structs,
                                                                                n_threads_WCP,
                                                                                fn_lp_grad_InPlace);
                  }
            
          } else if (metric_shape_main == "diag") {
            
                  // if ((EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec.array() == 0.0).all() &&
                  //     (EHMC_Metric_struct_as_cpp_struct.M_us_vec.array() == 1.0).all()) {
                  if (the_integrator_is_Id_M_us_zero_theta_us) {   //// (ID1: made once, above the draws)
                  
                        leapfrog_integrator_diag_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_InPlace(  result_input.main_velocity_vec_proposed(),
                                                                                                      result_input.us_velocity_vec_proposed(),
                                                                                                      result_input.main_theta_vec_proposed(),
                                                                                                      result_input.us_theta_vec_proposed(),
                                                                                                      result_input.lp_and_grad_outs(),
                                                                                                      result_input.us_theta_vec_current_segment(),
                                                                                                      result_input.us_velocity_vec_current_segment(),
                                                                                                      result_input.main_theta_vec(),
                                                                                                      result_input.us_theta_vec(),
                                                                                                      EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec,
                                                                                                      EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                                      y_ref,
                                                                                                      L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                                      Model_type,
                                                                                                      force_autodiff, force_PartialLog, multi_attempts,
                                                                                                      grad_option,
                                                                                                      Model_args_as_cpp_struct,
                                                                                                      Stan_model_as_cpp_struct, 
                                                                                                      LC_MVP_ws_structs,
                                                                                                      n_threads_WCP,
                                                                                                      fn_lp_grad_InPlace);
                    
                  } else { 
                  
                        leapfrog_integrator_diag_M_diffusion_HMC_dual_InPlace(  result_input.main_velocity_vec_proposed(),
                                                                                result_input.us_velocity_vec_proposed(),
                                                                                result_input.main_theta_vec_proposed(),
                                                                                result_input.us_theta_vec_proposed(),
                                                                                //// (LP-SWAP-2: the written vector, then the start)
                                                                                // result_input.lp_and_grad_outs(),
                                                                                lp_swap ? result_input.lp_and_grad_outs_0() : result_input.lp_and_grad_outs(),
                                                                                result_input.lp_and_grad_outs(),
                                                                                result_input.us_theta_vec_current_segment(),
                                                                                result_input.us_velocity_vec_current_segment(),
                                                                                result_input.main_theta_vec(),
                                                                                result_input.us_theta_vec(),
                                                                                EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec,
                                                                                EHMC_Metric_struct_as_cpp_struct.M_inv_us_vec,
                                                                                EHMC_Metric_struct_as_cpp_struct.M_us_vec,
                                                                                EHMC_Metric_struct_as_cpp_struct.theta_hat_us_vec,
                                                                                y_ref,
                                                                                L_ii, EHMC_args_as_cpp_struct.eps_main,
                                                                                Model_type,
                                                                                force_autodiff, force_PartialLog, multi_attempts,
                                                                                grad_option,
                                                                                Model_args_as_cpp_struct,
                                                                                Stan_model_as_cpp_struct, 
                                                                                LC_MVP_ws_structs,
                                                                                n_threads_WCP,
                                                                                fn_lp_grad_InPlace);
                    
                  }
            
          }
          
          // ---- Proposed lp ----
          //// (LP-SWAP-2: from the written vector)
          // log_posterior_prop = result_input.lp_and_grad_outs()(0);
          log_posterior_prop = (lp_swap ? result_input.lp_and_grad_outs_0() : result_input.lp_and_grad_outs())(0);
          //// (the record reads lp_and_grad_outs, the proposal's only off lp_swap; it is burn-in only, and lp_swap is sampling only)
          // if (EHMC_args_as_cpp_struct.record_kinetic_energy_tau_derivatives) result_input.record_kinetic_energy_rate_main();
          if (EHMC_args_as_cpp_struct.record_kinetic_energy_tau_derivatives && !lp_swap) result_input.record_kinetic_energy_rate_main();
          U_x_prop = -log_posterior_prop;
          
          // ============================================================
          //// M-H ENERGY CALCULATION
          // H = -log_post + ½v_main'M_main v_main + ½v_us'M_us v_us
          // ============================================================
          if (metric_shape_main == "dense") {
                  
                  // const Eigen::Matrix<double, 1, -1> v0_x_M = result_input.main_velocity_0_vec().transpose() * EHMC_Metric_struct_as_cpp_struct.M_dense_main;
                  energy_old = U_x_initial;
                  // energy_old += 0.5 * (v0_x_M * result_input.main_velocity_0_vec()).eval()(0, 0);
                  //// (M v into the chain runtime workspace's vector, made before sampling, then v' (M v); nothing made here)
                  {
                        Eigen::Matrix<double, -1, 1>& M_times_the_velocity =
                              fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector;
                        M_times_the_velocity.noalias() = EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_0_vec();
                        energy_old += 0.5 * result_input.main_velocity_0_vec().dot(M_times_the_velocity);
                  }
                  //// for nuisance:
                  energy_old += 0.5 * (result_input.us_velocity_0_vec().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum();
                  
                  // const Eigen::Matrix<double, 1, -1> vp_x_M = result_input.main_velocity_vec_proposed().transpose() * EHMC_Metric_struct_as_cpp_struct.M_dense_main;
                  energy_new = U_x_prop;
                  // energy_new += 0.5 * (vp_x_M * result_input.main_velocity_vec_proposed()).eval()(0, 0);
                  //// (M v into the chain runtime workspace's vector, made before sampling, then v' (M v); nothing made here)
                  {
                        Eigen::Matrix<double, -1, 1>& M_times_the_velocity =
                              fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector;
                        M_times_the_velocity.noalias() = EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_vec_proposed();
                        energy_new += 0.5 * result_input.main_velocity_vec_proposed().dot(M_times_the_velocity);
                  }
                  //// for nuisance:
                  energy_new += 0.5 * (result_input.us_velocity_vec_proposed().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum();
                  
                  log_ratio = -energy_new + energy_old;
            
          } else if (metric_shape_main == "diag") {
                  
                  energy_old = U_x_initial;
                  //// Main: ½v'M_main v (unchanged):
                  energy_old += 0.5 * (result_input.main_velocity_0_vec().array().square() * stan::math::inv(EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec).array()).sum();
                  //// for nuisance (the sum the integrator made at the start of this trajectory, when it made one):
                  // energy_old += 0.5 * (result_input.us_velocity_0_vec().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum();
                  //// (V0-us: on lp_swap velocity_0 is not written, and the integrator always made the start sum, so it is taken
                  ////  as it is, a NaN included: the same value today's fallback makes from velocity_0 == velocity_proposed)
                  // energy_old += 0.5 * (std::isnan(fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_start) ?
                  //                            (result_input.us_velocity_0_vec().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum() :
                  //                            fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_start);
                  energy_old += 0.5 * ((lp_swap || !std::isnan(fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_start)) ?
                                             fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_start :
                                             (result_input.us_velocity_0_vec().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum());

                  energy_new = U_x_prop;
                  //// Main: ½v'M_main v (unchanged):
                  energy_new += 0.5 * (result_input.main_velocity_vec_proposed().array().square() * stan::math::inv(EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec).array()).sum();
                  //// for nuisance (the sum the integrator made at its last step's closing half kick, when it made one):
                  // energy_new += 0.5 * (result_input.us_velocity_vec_proposed().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum();
                  energy_new += 0.5 * (std::isnan(fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_end) ?
                                             (result_input.us_velocity_vec_proposed().array().square() * EHMC_Metric_struct_as_cpp_struct.M_us_vec.array()).sum() :
                                             fn_chain_runtime_workspace(LC_MVP_ws_structs).nuisance_kinetic_sum_at_the_end);
                  
                  log_ratio = -energy_new + energy_old;
            
          }
          
          // ---- Accept/Reject ----
          //// (DV1, on lp_swap: the current theta finite (the flag of the draw passes), log_ratio finite, the values after the
          ////  gradient in the written vector finite (no kick reads them; a non-finite gradient value already makes log_ratio
          ////  non-finite through the velocity it kicks), and the 1000 threshold, as check_divergence; off lp_swap
          ////  check_divergence as before. LP-SWAP-2: on lp_swap the rejects leave the current gradient as it is and the
          ////  accept swaps the proposal's in)
          // if (check_divergence(log_ratio, result_input) == true) {
          const bool trajectory_is_divergent = lp_swap ?
                ( !current_theta_finite ||
                  !std::isfinite(log_ratio) ||
                  !result_input.lp_and_grad_outs_0().tail(result_input.lp_and_grad_outs_0().size() - 1 -
                                                          result_input.main_theta_vec().size() -
                                                          result_input.us_theta_vec().size()).allFinite() ||
                  (- log_ratio > 1000.0) ) :
                check_divergence(log_ratio, result_input);
          if (trajectory_is_divergent) {

                  result_input.main_div() = 1;
                  result_input.main_p_jump() = 0.0;
                  result_input.main_energy_change() = std::numeric_limits<double>::infinity();
                  result_input.us_div() = 1;
                  result_input.us_p_jump() = 0.0;
                  // result_input.reject_proposal_main(swap_the_state, true);
                  result_input.reject_proposal_main(swap_the_state, !lp_swap);
                  result_input.reject_proposal_us(swap_the_state, false);

          } else {

                  result_input.main_div() = 0;
                  result_input.main_p_jump() = std::min(1.0, stan::math::exp(log_ratio));
                  result_input.main_energy_change() = - log_ratio;
                  result_input.us_div() = 0;
                  result_input.us_p_jump() = std::min(1.0, stan::math::exp(log_ratio));

                  const double rand_unif = generate_random_std_uniform(rng_main);
                  const double log_rand_unif = stan::math::log(rand_unif);

                  if (log_rand_unif > log_ratio) {
                    // result_input.reject_proposal_main(swap_the_state, true);
                    result_input.reject_proposal_main(swap_the_state, !lp_swap);
                    result_input.reject_proposal_us(swap_the_state, false);
                  } else {
                    // result_input.accept_proposal_main(swap_the_state, false);
                    result_input.accept_proposal_main(swap_the_state, lp_swap);
                    result_input.accept_proposal_us(swap_the_state);
                  }
            
          }
          
        } catch (...) {
              //// (a diagnostic: the message of the first failed gradient of this chain, written to stderr; the
              ////  failure is recorded below as before; message_of_the_first_failed_gradient_of_each_chain.hpp)
              try {
                    throw;
              } catch (const std::exception &failed_gradient) {
                    fn_write_the_message_of_the_first_failed_gradient_of_this_chain(
                        LC_MVP_ws_structs,
                        "main and nuisance parameters, diffusion HMC",
                        failed_gradient.what());
              } catch (...) {
                    fn_write_the_message_of_the_first_failed_gradient_of_this_chain(
                        LC_MVP_ws_structs,
                        "main and nuisance parameters, diffusion HMC",
                        "not a std::exception");
              }
          
                if (current_lp_grad_valid != nullptr) *current_lp_grad_valid = false;
                result_input.us_div() = 1;
                result_input.us_p_jump() = 0.0;
                result_input.reject_proposal_us(swap_the_state, false);
                result_input.main_div() = 1;
                result_input.main_p_jump() = 0.0;
                result_input.main_energy_change() = std::numeric_limits<double>::infinity();
                //// (LP-SWAP-2: on lp_swap the current gradient is never written, so the reject leaves it)
                // result_input.reject_proposal_main(swap_the_state, true);
                result_input.reject_proposal_main(swap_the_state, !lp_swap);
          
        }
      }
    }
  }
  
}






















