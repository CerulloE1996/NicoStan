
 


 
# R_fn_get_unpermute_map <- function( param_names,
#                                     test_perm,
#                                     family_test_index_pos = list( "Se_baseline" = 1,
#                                                                   "Sp_baseline" = 1,
#                                                                   "Se"    = 1,
#                                                                   "Sp"    = 1,
#                                                                   "beta"  = 2,          ## beta[coeff_row, test]
#                                                                   "C"     = 1,          ## MVOP cutpoints C[test, k] -- EDIT to actual name(s)
#                                                                   "Omega" = c(2, 3)),   ## Omega[class, t1, t2]
#                                     symmetric_families = c("Omega"),
#                                     chol_families = c("L_Omega")                        ## CANNOT be un-permuted by reindexing
# ) {
#         
#         test_perm <- as.integer(test_perm)
#         n_p <- length(param_names)
#         ##
#         identity_out <- list( slice_map = seq_len(n_p),
#                               changed = FALSE,
#                               skipped_chol = character(0))
#         ##
#         if (identical(test_perm, seq_along(test_perm))) return(identity_out)
#         ##
#         ## ---- Parse "fam[1,2]" / "fam.1.2" / plain "fam":
#         ##
#         parse_name <- function(nm) {
#           if (grepl("\\[", nm)) {
#             fam    <- sub("^([^\\[]+)\\[.*$", "\\1", nm)
#             inside <- sub("^[^\\[]+\\[(.*)\\]$", "\\1", nm)
#             return(list(fam = fam,
#                         idxs = as.integer(strsplit(inside, "[,[:space:]]+")[[1]]),
#                         fmt = "bracket"))
#           }
#           parts <- strsplit(nm, "\\.")[[1]]
#           if (length(parts) > 1) {
#             is_num <- grepl("^[0-9]+$", parts)
#             k <- length(parts)
#             while (k >= 1 && is_num[k]) k <- k - 1
#             if (k < length(parts)) {
#               return(list(fam  = paste(parts[1:k], collapse = "."),
#                           idxs = as.integer(parts[(k + 1):length(parts)]),
#                           fmt  = "dot"))
#             }
#           }
#           return(list(fam = nm, idxs = integer(0), fmt = "none"))
#         }
#         ##
#         rebuild_name <- function(fam, idxs, fmt) {
#           if (length(idxs) == 0)  return(fam)
#           if (fmt == "bracket")   return(paste0(fam, "[", paste(idxs, collapse = ","), "]"))
#           return(paste(c(fam, idxs), collapse = "."))
#         }
#         ##
#         ## ---- For each slice, compute its TRUE (original-test-order) name.
#         ##      Semantics (matches R_fn_sample_model): model fit on y[, test_perm],
#         ##      so permuted-model slot j == ORIGINAL test test_perm[j].
#         ##
#         parsed       <- lapply(param_names, parse_name)
#         true_names   <- param_names
#         skipped_chol <- character(0)
#         ##
#         for (h in seq_len(n_p)) {
#           p <- parsed[[h]]
#           if (p$fam %in% chol_families) {
#             skipped_chol <- c(skipped_chol, p$fam)
#             next    ## leave in place (true name = own name => identity slot)
#           }
#           pos <- family_test_index_pos[[p$fam]]
#           if (is.null(pos) || length(p$idxs) == 0) next
#           pos_ok <- pos[pos <= length(p$idxs)]
#           if (length(pos_ok) == 0) next
#           idxs <- p$idxs
#           idxs[pos_ok] <- test_perm[idxs[pos_ok]]
#           true_names[h] <- rebuild_name(p$fam, idxs, p$fmt)
#         }
#         ##
#         ## ---- Pass 1: direct match  (canonical name k  <-  slice whose true name == param_names[k]):
#         ##
#         slice_map <- match(param_names, true_names)
#         ##
#         ## ---- Pass 2: symmetric families stored one-triangle-only -- retry with the
#         ##      two test indices swapped:
#         ##
#         if (anyNA(slice_map)) {
#           for (k in which(is.na(slice_map))) {
#             p <- parsed[[k]]
#             pos <- family_test_index_pos[[p$fam]]
#             if (!(p$fam %in% symmetric_families) || is.null(pos) || length(pos) != 2) next
#             ## invert: canonical test pair (i,j) lives in permuted slot pair (inv[i], inv[j]):
#             inv  <- order(test_perm)
#             idxs <- p$idxs
#             idxs[pos] <- inv[p$idxs[pos]]
#             cand <- c( rebuild_name(p$fam, idxs, p$fmt),
#                        { idxs2 <- idxs; idxs2[pos] <- rev(idxs2[pos]); rebuild_name(p$fam, idxs2, p$fmt) })
#             hit <- match(cand, param_names)
#             hit <- hit[!is.na(hit)]
#             if (length(hit) >= 1) slice_map[k] <- hit[1]
#           }
#         }
#         ##
#         if (anyNA(slice_map)) {
#           stop(paste0("R_fn_get_unpermute_map: could not map: ",
#                       paste(param_names[is.na(slice_map)], collapse = ", "),
#                       " -- check family_test_index_pos."))
#         }
#         ##
#         return(list( slice_map = slice_map,
#                      changed = !identical(slice_map, seq_len(n_p)),
#                      skipped_chol = unique(skipped_chol)))
# }




#' thin_mcmc
#' @export
thin_mcmc <- function(trace, 
                      thin) {
  
        # Validate inputs
        if (!is.list(trace)) {
          stop("trace must be a list")
        }
        if (thin < 1 || thin != round(thin)) {
          stop("thin must be a positive integer")
        }
        
        # Apply thinning to each chain
        thinned_trace <- lapply(trace, function(chain) {

          if (!is.matrix(chain)) {
            stop("Each chain must be a matrix")
          }
          
          # Get dimensions
          n_params <- nrow(chain)
          n_iter <- ncol(chain)
          
          # Create indices for thinning
          keep_indices <- seq(1, n_iter, by = thin)
          
          # Return thinned chain
          return(chain[, keep_indices, drop = FALSE])
        })

        
        return(thinned_trace)
  
}



#' permute_3d_draws_array
#' @export
permute_3d_draws_array <- function(array,
                                   iter_index = 1,
                                   chain_index = 2,
                                   param_index = 3,
                                   new_iter_index = 2,
                                   new_chain_index = 3,
                                   new_param_index = 1) {
  
        # Create the permutation vector
        # We need to map old positions to new positions
        perm_vector <- numeric(3)
        
        # Find which old index goes to position 1
        if (new_iter_index == 1) perm_vector[1] <- iter_index
        else if (new_chain_index == 1) perm_vector[1] <- chain_index
        else if (new_param_index == 1) perm_vector[1] <- param_index
        
        # Find which old index goes to position 2
        if (new_iter_index == 2) perm_vector[2] <- iter_index
        else if (new_chain_index == 2) perm_vector[2] <- chain_index
        else if (new_param_index == 2) perm_vector[2] <- param_index
        
        # Find which old index goes to position 3
        if (new_iter_index == 3) perm_vector[3] <- iter_index
        else if (new_chain_index == 3) perm_vector[3] <- chain_index
        else if (new_param_index == 3) perm_vector[3] <- param_index
        
        # Apply the permutation
        new_array <- aperm(array, perm = perm_vector)
        
        # Update dimension names if they exist
        if (!is.null(dimnames(array))) {
          old_names <- dimnames(array)
          new_names <- list(
            old_names[[perm_vector[1]]],
            old_names[[perm_vector[2]]],
            old_names[[perm_vector[3]]]
          )
          
          # Rename based on new positions
          names(new_names) <- c(
            if (new_iter_index == 1) "iteration" else if (new_chain_index == 1) "chain" else "parameter",
            if (new_iter_index == 2) "iteration" else if (new_chain_index == 2) "chain" else "parameter",
            if (new_iter_index == 3) "iteration" else if (new_chain_index == 3) "chain" else "parameter"
          )
          
          dimnames(new_array) <- new_names
        }
        
        return(new_array)
  
}


#### --------------------------------------------------------------------------------------------------------------------------------------------------
fn_names_of_structurally_fixed_stan_parameter_values <- function(Stan_model_source,
                                                                 parameter_names) {

        if (!is.character(Stan_model_source) || length(Stan_model_source) != 1) {
              stop("Stan_model_source must be one character string.")
        }
        if (!is.character(parameter_names)) {
              stop("parameter_names must be a character vector.")
        }
        ##
        ## Remove comments before reading the parameter declarations:
        ##
        Stan_model_source_without_comments <- gsub(pattern = "//[^\\n]*",
                                                   replacement = "",
                                                   x = Stan_model_source,
                                                   perl = TRUE)
        Stan_model_source_without_comments <- gsub(pattern = "(?s)/\\*.*?\\*/",
                                                   replacement = "",
                                                   x = Stan_model_source_without_comments,
                                                   perl = TRUE)
        parameters_block_match <- regexec(pattern = "(?s)parameters\\s*\\{(.*?)\\}",
                                           text = Stan_model_source_without_comments,
                                           perl = TRUE)
        parameters_block_parts <- regmatches(Stan_model_source_without_comments,
                                             parameters_block_match)[[1]]
        if (length(parameters_block_parts) < 2) {
              stop("A Stan parameters block could not be read from Stan_model_source.")
        }
        stan_parameter_declarations <- strsplit(parameters_block_parts[2], ";", fixed = TRUE)[[1]]
        structurally_fixed_parameter_names <- character(0)
        ##
        ## These Stan types have constrained entries which are fixed by their definition:
        ## cholesky factors have a structural upper triangle, and correlation matrices have a unit diagonal.
        ##
        structural_type_pattern <- paste0(
              "^\\s*((?:array\\s*\\[[^]]*\\]\\s*)*)",
              "(cholesky_factor_corr|cholesky_factor_cov|corr_matrix)\\s*\\[[^]]*\\]\\s*",
              "([A-Za-z][A-Za-z0-9_]*)\\s*$")
        for (stan_parameter_declaration in stan_parameter_declarations) {
              declaration_match <- regexec(pattern = structural_type_pattern,
                                           text = stan_parameter_declaration,
                                           perl = TRUE)
              declaration_parts <- regmatches(stan_parameter_declaration, declaration_match)[[1]]
              if (length(declaration_parts) < 4) {
                    next
              }
              array_prefix_matches <- gregexpr(pattern = "array\\s*\\[[^]]*\\]",
                                               text = declaration_parts[2],
                                               perl = TRUE)[[1]]
              array_rank <- if (length(array_prefix_matches) == 1 &&
                                array_prefix_matches[1] == -1) 0 else
                    length(array_prefix_matches)
              parameter_name_pattern <- paste0("^", declaration_parts[4], "\\[([^]]+)\\]$")
              parameter_name_matches <- regexec(pattern = parameter_name_pattern,
                                                text = parameter_names,
                                                perl = TRUE)
              parameter_name_parts <- regmatches(parameter_names, parameter_name_matches)
              for (parameter_name_index in seq_along(parameter_name_parts)) {
                    if (length(parameter_name_parts[[parameter_name_index]]) < 2) {
                          next
                    }
                    parameter_indices <- as.integer(strsplit(
                          parameter_name_parts[[parameter_name_index]][2],
                          ",\\s*",
                          perl = TRUE)[[1]])
                    if (length(parameter_indices) != array_rank + 2 || anyNA(parameter_indices)) {
                          next
                    }
                    matrix_row <- parameter_indices[length(parameter_indices) - 1]
                    matrix_column <- parameter_indices[length(parameter_indices)]
                    parameter_type <- declaration_parts[3]
                    is_structurally_fixed <- if (parameter_type == "cholesky_factor_corr") {
                          matrix_row < matrix_column || (matrix_row == 1 && matrix_column == 1)
                    } else if (parameter_type == "cholesky_factor_cov") {
                          matrix_row < matrix_column
                    } else {
                          matrix_row == matrix_column
                    }
                    if (is_structurally_fixed) {
                          structurally_fixed_parameter_names <- c(
                                structurally_fixed_parameter_names,
                                parameter_names[parameter_name_index])
                    }
              }
        }
        unique(structurally_fixed_parameter_names)
}



#' create_summary_and_traces
#' @export
##
## ---- The draws of the nuisance blocks held by NicoStan (nico_reduce_sum) on their own scale: NicoStan holds
##      each block on its unconstrained scale, so the rows of a constrained block (the blocks one after the other,
##      each block's size its terms times its values per term, worked out from the data) are put back on its
##      constrained scale with Stan's own transforms (lower a: a + exp(u); upper b: b - exp(u); lower a and upper
##      b: a + (b - a) inv_logit(u); offset a and multiplier b: a + b u) -
##
fn_nuisance_draws_on_the_constrained_scale <-  function(nuisance_trace,
                                                        nuisance_blocks_held_by_NicoStan,
                                                        Stan_data_list) {

        fn_value_from_the_data <-  function(expression) {

              value <-  tryCatch(eval(parse(text = expression), envir = Stan_data_list),
                                 error = function(e) NA_real_)
              if (!is.numeric(value) || length(value) != 1) value <-  NA_real_
              return(value)
        }

        first_row_of_the_block <-  1
        for (i in seq_len(nrow(nuisance_blocks_held_by_NicoStan))) {

              block <-  nuisance_blocks_held_by_NicoStan[i, ]
              size_of_the_block <-  fn_value_from_the_data(block$terms) *
                                    fn_value_from_the_data(block$values_per_term)
              if (is.na(size_of_the_block)) {
                    message(colourise(paste0("create_summary_and_traces: the size of the nuisance block ",
                                             block$name, " cannot be worked out from the data, so the draws of ",
                                             "the constrained nuisance blocks are left on their unconstrained ",
                                             "scale"), "red",
                                      bg = NULL))
                    return(nuisance_trace)
              }
              rows <-  first_row_of_the_block + seq_len(size_of_the_block) - 1
              first_row_of_the_block <-  first_row_of_the_block + size_of_the_block
              if (block$constraint == "") next
              a <-  fn_value_from_the_data(block$first_bound)
              b <-  fn_value_from_the_data(block$second_bound)
              if (is.na(a) || is.na(b) || max(rows) > dim(nuisance_trace)[1]) {
                    message(colourise(paste0("create_summary_and_traces: the bounds of the nuisance block ",
                                             block$name, " (", block$first_bound, ", ", block$second_bound,
                                             ") cannot be worked out from the data, so its draws are left on ",
                                             "their unconstrained scale"), "red",
                                      bg = NULL))
                    next
              }
              u <-  nuisance_trace[rows, , , drop = FALSE]
              nuisance_trace[rows, , ] <-  switch(block$constraint,
                                                  "lower"              = a + exp(u),
                                                  "upper"              = b - exp(u),
                                                  "lower_upper"        = a + (b - a) * stats::plogis(u),
                                                  "offset_multiplier"  = a + b * u)
        }

        return(nuisance_trace)

}
##
##
create_summary_and_traces <- function(    model_results,
                                          ##
                                          compute_main_params, # excludes nuisance params. and log-lik 
                                          compute_transformed_parameters,
                                          compute_generated_quantities,
                                          ##
                                          save_log_lik_trace, 
                                          save_nuisance_trace,
                                          ##
                                          compute_nested_rhat,
                                          n_superchains,
                                          ##
                                          save_trace_tibbles,
                                          ##
                                          n_iter_to_store,
                                          ##
                                          use_disk,
                                          use_disk_path,
                                          use_disk_path_post_hoc_dir,
                                          ##
                                          n_threads = NULL
) {
  
        require(bridgestan)
        require(stringr)
      
        ## Start timer: 
        tictoc::tic()
        ##
        init_object   <- model_results$init_object
        burnin_object <- model_results$burnin_object
        ## sampling_object <- model_results$sampling_object
        ##
        n_nuisance    <- model_results$init_object$n_nuisance
        n_params_main <- model_results$init_object$n_params_main
        ##
        ## Number of CONSTRAINED names belonging to the nuisance block (differs from the
        ## unconstrained n_nuisance whenever the nuisance block has dimension-changing
        ## constraints, e.g. a simplex). Used to locate the main block within the
        ## constrained draws:
        n_nuisance_names <- model_results$init_object$n_nuisance_names_constrained
        ##
        if (is.null(n_nuisance_names)) {
          n_nuisance_names <- n_nuisance
        }
        ##
        ## ---- ... but only if the nuisance block is actually PART of the model that produces
        ## those constrained draws. param_constrain runs against init_object$bs_model: for an
        ## external Stan model that declares the nuisance coordinates, the constrained draw is
        ## [nuisance | main] and n_nuisance_names locates the split. For a BUILT-IN model it is
        ## the cpp skeleton, and LC_MVP / LC_MVOP / MVP / MVOP skeletons declare the MAIN
        ## parameters only - the latent block lives in the C++ likelihood - so the constrained
        ## draw has NO nuisance rows and the offset must be 0. (latent_trait's skeleton does
        ## declare u_raw, so it keeps the full layout.)
        ##
        ## A main-only skeleton has exactly n_params_main unconstrained coordinates.
        ## Comparing that dimension with the nuisance count fails for small ordinal datasets,
        ## where the cutpoints/covariates can outnumber the latent observations.
        ##
        if (n_nuisance_names > 0) {

              bs_tok <- paste(Sys.getpid(), tempdir(), sep = "|")
              bs_cand <- model_results$init_object$bs_model
              bs_lib <- if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$lib_name, error = function(e) NULL) else NULL
              bs_ptr <- if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$model, error = function(e) NULL) else NULL
              bs_live_ok <- inherits(bs_cand, "StanModel") &&
                            identical(attr(bs_cand, ".nicostan_session_token", exact = TRUE), bs_tok) &&
                            is.raw(bs_ptr) && (length(bs_ptr) == 8L) && !all(bs_ptr == as.raw(0L)) &&
                            is.character(bs_lib) && (length(bs_lib) == 1L) && is.loaded("bs_model_construct_R", PACKAGE = bs_lib)
              bs_model_live <- if (bs_live_ok) bs_cand else tryCatch({
                    bs_json_fp <- model_results$init_object$json_file_path
                    if (is.null(bs_json_fp) || identical(bs_json_fp, "")) bs_json_fp <- model_results$init_object$Model_args_as_Rcpp_List$json_file_path
                    bs_so_fp <- model_results$init_object$model_so_file
                    if (is.null(bs_so_fp) || identical(bs_so_fp, "")) bs_so_fp <- model_results$init_object$Model_args_as_Rcpp_List$model_so_file
                    bs_rebuilt <- R_fn_create_BridgeStan_model(lib = bs_so_fp,
                                                               data = bs_json_fp,
                                                               seed = 123L,
                                                               stanc_args = NULL,
                                                               make_args = NULL,
                                                               auto_chunking = isTRUE(model_results$init_object$auto_chunking))
                    attr(bs_rebuilt, ".nicostan_session_token") <- bs_tok
                    bs_rebuilt
              }, error = function(e) NULL)
              if (!is.null(bs_model_live)) model_results$init_object$bs_model <- bs_model_live
              constrain_model_unc_num <-  if (!is.null(bs_model_live)) {
                    tryCatch(bs_model_live$param_unc_num(), error = function(e) NA_integer_)
              } else {
                    NA_integer_
              }
              ##
              if (!is.na(constrain_model_unc_num) && (constrain_model_unc_num == n_params_main)) {

                    message("create_summary_and_traces: the model used for param_constrain has ",
                            constrain_model_unc_num, " unconstrained coordinates, i.e. it does NOT contain the ",
                            n_nuisance, "-coordinate nuisance block (built-in model: the latent block is in the ",
                            "C++ likelihood, not the skeleton). Treating the constrained draws as main-only.")
                    ##
                    n_nuisance_names <- 0L

              }

        }
        ##
        ## Extract essential model info from "model_results$init_object" object:
        ##
        Model_type      <- model_results$init_object$Model_type
        sample_nuisance <- model_results$init_object$sample_nuisance
        ##
        ## ---- Extract traces:
        ##
        main_trace <- model_results$sampling_object[[1]]
        div_trace  <- model_results$sampling_object[[2]]
        ##
        ## Nuisance trace (the FULL unconstrained nuisance draws - required to reconstruct
        ## complete draws before constraining). RAM: sampling_object[[3]]. Disk mode: the
        ## binary file written by the C++ sampler.
        nuisance_trace <- NULL
        ##
        n_chains_sampling <- length(main_trace)
        n_chains <- n_chains_sampling
        ##
        n_iter <- dim(main_trace[[1]])[2]
        ##
        ## ---- Thread budget for the summary:
##
        ##      This function used to set mc.cores, OMP_NUM_THREADS and the RcppParallel/TBB pool to
        ##      parallel::detectCores() (192 on the local HPC). That ignored the thread count the caller had set,
        ##      ignored taskset / CPU-affinity limits (detectCores() counts every CPU in the machine), and the TBB
        ##      setting persisted after $summary() returned. That overloaded the machine.
        ##      Now: the caller's n_threads if given, otherwise the number of sampling chains, never more than the
        ##      CPUs this process may run on; the previous settings are restored when this function exits.
        ##
        n_cpus_available_to_this_process <-  length(tryCatch(parallel::mcaffinity(),
                                                             error = function(error_object) NULL))
        if (n_cpus_available_to_this_process < 1) n_cpus_available_to_this_process <-  parallel::detectCores()
        ##
        n_threads_summary <-  if_null_then_set_to(n_threads,
                                                  min(n_chains_sampling, n_cpus_available_to_this_process),
                                                  debugging = FALSE)
        ##
        if (!(is.numeric(n_threads_summary) && length(n_threads_summary) == 1 && is.finite(n_threads_summary) &&
              n_threads_summary >= 1)) {

              stop(paste0("create_summary_and_traces: n_threads must be a single number >= 1, got: ",
                          paste(format(n_threads), collapse = ", ")))
        }

        n_threads_summary <-  min(round(n_threads_summary), n_cpus_available_to_this_process)
        ##
        previous_mc_cores <-  getOption("mc.cores")
        previous_OMP_NUM_THREADS <-  Sys.getenv("OMP_NUM_THREADS", unset = NA)
        previous_RcppParallel_num_threads <-  Sys.getenv("RCPP_PARALLEL_NUM_THREADS", unset = NA)
        ##
        tryCatch({
            ##
            message(paste0("create_summary_and_traces: using ", n_threads_summary, " threads (",
                           n_cpus_available_to_this_process, " CPUs available to this process)."))
            ##
            ## Check if using disk mode:
            # use_disk <- TRUE
            ##
            if (use_disk) { ## Read nuisance trace from disk:
             
                    read_binary_trace <- function(filepath, 
                                                  n_params, 
                                                  n_iter) {
                      
                          if (!file.exists(filepath)) {
                            warning(paste("File not found:", filepath))
                            return(NULL)
                          }
                          con <- file(filepath, "rb")
                          data <- readBin(con, "double", n = n_params * n_iter)
                          close(con)
                          matrix(data, nrow = n_params, ncol = n_iter)
                      
                    }
                    
                    # trace_dir <- result$trace_dir
                    
                    ## Read nuisance traces
                    if ((sample_nuisance == TRUE) && (n_nuisance > 0)) {
                      nuisance_trace <- lapply(0:(n_chains - 1), 
                                               function(i) {
                        
                              read_binary_trace(
                                filepath = file.path(use_disk_path, paste0("chain_", i, "_nuisance.bin")),
                                n_params = n_nuisance,
                                n_iter = n_iter)
                                                    
                        })
                    }
                    
                    ## Read log_lik traces
                    if (Model_type != "Stan") {
                        log_lik_trace <- lapply(0:(n_chains - 1), function(i) {

                          read_binary_trace(
                            file.path(use_disk_path, paste0("chain_", i, "_loglik.bin")),
                            n_params = model_results$init_object$model_args_list$N,
                            n_iter = n_iter
                          )
                        })

                    }
              
            } else {    ## Data is in RAM as usual
               
                    if ((sample_nuisance == TRUE) && (n_nuisance > 0)) {
                      nuisance_trace <- model_results$sampling_object[[3]]
                      ##
                      ## the sampler stores NO nuisance trace when n_nuisance_to_track = 0 (it is only
                      ## needed to constrain a model that declares the nuisance block); what comes back
                      ## is then empty / zero-row and must be treated as absent, not thinned or fed to
                      ## param_constrain:
                      first_chain <-  if (is.list(nuisance_trace) && length(nuisance_trace) > 0)
                                          nuisance_trace[[1]] else nuisance_trace
                      if (is.null(first_chain) || length(first_chain) == 0 || NROW(first_chain) == 0) {
                        nuisance_trace <- NULL
                      }
                    }
                    # log_lik_trace <- result$trace_log_lik
            }
            
            # str(nuisance_trace)
            # 
            # use_disk_path
            # list.files("/tmp/hmc_traces/")
            # ##
            # list.files("/tmp/hmc_traces_1/")
            # list.files("/tmp/hmc_traces_1/chain_")
            # ##
            # list.files("/tmp/constrain_traces")
            
            {
              
                    # tictoc::tic("Timer 1")
          
                    # try({  
                    #   model_results$sampling_object[[3]] <- NULL
                    #   gc()
                    # })
                    ##
                    # str(div_trace)
                    ##
                    if ((is.null(n_iter_to_store))) { 
                      n_iter_to_store <- n_iter
                    }
                    thin <- round(n_iter/n_iter_to_store)
                    ##
                    if (thin > 1) {
                        main_trace <-  thin_mcmc( trace = main_trace,
                                                  thin = thin)
                        ##
                        div_trace <-  thin_mcmc( trace = div_trace,
                                                  thin = thin)
                        ##
                        if (!is.null(nuisance_trace)) {
                          nuisance_trace <-  thin_mcmc( trace = nuisance_trace,
                                                        thin = thin)
                        }
                    }
                    
                    if (save_log_lik_trace == TRUE) {
                      if (Model_type != "Stan") {
                        if (length(model_results$sampling_object[[6]]) > 0 &&
                            NROW(model_results$sampling_object[[6]][[1]]) == 0) {
                          stop("save_log_lik_trace = TRUE, but the model was sampled with store_log_lik_trace = ",
                               "FALSE, so there is no log-lik trace. ",
                               "Re-run the sampler with store_log_lik_trace = TRUE (the default).")
                        }
                        log_lik_trace_mnl_models <-  model_results$sampling_object[[6]] 
                      } else { 
                        log_lik_trace_mnl_models <- NULL
                      }
                    } else { 
                      log_lik_trace_mnl_models <- NULL
                    }
                    
                    # tictoc::toc(log = TRUE)
                  
            }
            
            {
              
                    # tictoc::tic("Timer 2")
                
                    # if (Model_type != "Stan") {
                    #   log_lik_trace_mnl_models <-  model_results$result[[6]] 
                    # }
                    
                    #### time_burnin <- model_results$time_burnin
                    time_burnin <- model_results$burnin_object$time_burnin
                    if(is.na(time_burnin)) { 
                      time_burnin <- model_results$time_burnin
                    }
                    time_sampling <- model_results$time_sampling
                    time_total_wo_summaries <- time_burnin + time_sampling
                    
                    #### Other MCMC / HMC info
                    n_chains_burnin <- burnin_object$n_chains_burnin
                    n_burnin <- model_results$n_burnin
                    
                    LR_main <- model_results$LR_main
                    LR_us <- model_results$LR_us
                    adapt_delta <- model_results$adapt_delta
                    
                    metric_type_main <- model_results$metric_type_main
                    metric_shape_main <- model_results$metric_shape_main
                    metric_type_nuisance <- model_results$metric_type_nuisance
                    metric_shape_nuisance <- model_results$metric_shape_nuisance
                    
                    diffusion_HMC <- model_results$diffusion_HMC
                    partitioned_HMC <- model_results$partitioned_HMC
                    
                    n_superchains <- model_results$n_superchains
                    interval_width_main <- model_results$interval_width_main
                    interval_width_nuisance <- model_results$interval_width_nuisance
                    ##
                    force_autodiff <- model_results$force_autodiff
                    force_PartialLog <- model_results$force_PartialLog
                    multi_attempts <- model_results$multi_attempts
                  
                    L_main_during_burnin_vec <- burnin_object$L_main_during_burnin_vec
                    L_main_during_burnin <- burnin_object$L_main_during_burnin
                    L_us_during_burnin_vec <- burnin_object$L_us_during_burnin_vec
                    L_us_during_burnin <- burnin_object$L_us_during_burnin
                     
                    # tictoc::toc(log = TRUE)
                  
            }
            
             # str(nuisance_trace)
          
            {
              
                    # tictoc::tic("Timer 3")
                    
                    if (sample_nuisance == TRUE) {
                        n_nuisance <- n_nuisance
                        ## what was ACTUALLY stored (0 when the sampler was told not to keep it):
                        n_nuisance_tracked <- if (is.null(nuisance_trace)) 0L else
                                              NROW(if (is.list(nuisance_trace)) nuisance_trace[[1]] else
                                                   nuisance_trace)
                    } else { 
                        n_nuisance <- 0
                        n_nuisance_tracked <- 0
                    }
                    
                    n_divs <- sum(unlist(div_trace))
                    pct_divs <- 100 * n_divs / length(unlist(div_trace))
                    
                    n_chains_sampling  <- length(main_trace)
                    print(paste("n_chains_sampling = ", n_chains_sampling))
                    
                    if (is.null(compute_nested_rhat)) {
                      compute_nested_rhat <-  n_chains_sampling > 15
                    }
                    
                    n_chains_burnin <- burnin_object$n_chains_burnin
                    print(paste("n_chains_burnin = ", n_chains_burnin))
                    ##
                    n_iter <-   dim(main_trace[[1]])[2]
                    print(paste("n_iter = ", n_iter))
                    
                    n_params_main <- dim(main_trace[[1]])[1]
                    print(paste("n_params_main = ", n_params_main))
                    ##
                  
                    nested_rhat_grouping <-  model_results$nested_rhat_grouping
                    if (is.null(x = nested_rhat_grouping)) {
                        nested_rhat_grouping <-  list(status = "unavailable_initial_state_mapping_not_recorded")
                    }
                    if (isTRUE(x = compute_nested_rhat)) {
                        if (nested_rhat_grouping$status %in% c("ok", "singleton_groups")) {
                            cat("Nested R-hat: ",
                                nested_rhat_grouping$n_superchains,
                                " actual starting-state groups x ",
                                nested_rhat_grouping$n_chains_per_superchain,
                                " chains = ",
                                nested_rhat_grouping$n_chains_used,
                                "; ",
                                nested_rhat_grouping$n_chains_omitted,
                                " excluded from nRhat ONLY. ESS uses all chains.\n",
                                sep = "")
                        } else {
                            warning("Nested R-hat unavailable: ", nested_rhat_grouping$status, call. = FALSE)
                        }
                    }
                    
                    #### Stan_model_file_path <- (file.path(pkg_dir, "inst/stan_models/PO_LC_MVP_bin.stan"))  ### TEMP
                    #### Stan_model_file_path <- model_results$init_object$Stan_model_file_path
                    
                    if (Model_type == "Stan") {
                      json_file_path <- model_results$init_object$json_file_path
                      model_so_file <-  model_results$init_object$model_so_file
                    } else { 
                      json_file_path <- model_results$init_object$dummy_json_file_path
                      model_so_file <-  model_results$init_object$dummy_model_so_file
                    }
                    
                    ## a model with NO data gets an empty OBJECT ({}), not an empty ARRAY. Written ATOMICALLY
                    ## (temporary file + rename; the shared stan_data folder is read by concurrent fits - see
                    ## fn_write_file_atomically):
                    fn_write_stan_json_atomically( stan_data_list = model_results$init_object$Stan_data_list,
                                                   json_file_path = json_file_path)
                    
                    ##
                    print(paste("model_results$init_object$json_file_path = "))
                    print(model_results$init_object$json_file_path)
                    ##
                    print(paste("model_results$init_object$model_so_file = "))
                    print(model_results$init_object$model_so_file)
                    ##
                    print(paste("model_results$init_object$dummy_json_file_path = "))
                    print(model_results$init_object$dummy_json_file_path)
                    ##
                    print(paste("model_results$init_object$dummy_model_so_file = "))
                    print(model_results$init_object$dummy_model_so_file)
                    ##
                    Sys.setenv(STAN_THREADS = "true")
                    
                    # tictoc::toc(log = TRUE)
            
            }
            
            
            {
            
                # tictoc::tic("Timer 4")
               
                #### bs_model <- StanModel$new(Stan_model_file_path, data = json_file_path, 1234) # creates .so file
                bs_model <- model_results$init_object$bs_model
                # bs_names  <-  (bs_model$param_names())
                bs_names <- model_results$init_object$stan_main_param_names
                
                n_stan_parameters_block <- length(bs_names) ; n_stan_parameters_block
                
                # message(print(paste("bs_names - head = ", head(bs_names))))
                # message(print(paste("bs_names - tail = ", tail(bs_names))))
                
                bs_names_inc_tp <-  model_results$init_object$stan_main_and_tp_param_names ##  (bs_model$param_names(include_tp = TRUE))
                bs_names_inc_tp_and_gq <-  model_results$init_object$stan_main_and_tp_and_gq_param_names ##  (bs_model$param_names(include_tp = TRUE, include_gq = TRUE))
                
                pars_names <- bs_names_inc_tp_and_gq
                ####  pars_names <- model_results$init_object$param_names
                
                if (model_results$init_object$stan_main_param_names[1] == "lp__") { 
                  pars_names <- pars_names[-1]
                }
                
                # message(print(paste("pars_names - head = ", head(pars_names))))
                # message(print(paste("pars_names - tail = ", tail(pars_names))))
                
                index_lp  <- grep("^lp__", pars_names, invert = FALSE)
                
                # if (index_lp == 1) {  # if Stan model generates __lp variable (not all models will)
                #     pars_names <- pars_names[-c(1)]
                # } else { 
                #     pars_names <- pars_names
                # }
              
                #   pars_names <- bs_model$param_names(  include_tp = TRUE, include_gq = TRUE)
                #   pars_names <- model_results$init_object$init_vals_object$param_names
                n_par_inc_tp_and_gq <- length(pars_names) 
                ##
                ## Names of the nuisance block, as CONSTRAINED names (may exceed n_nuisance
                ## for dimension-changing constraints; may be zero-length when there is no
                ## nuisance block):
                names_nuisance_tracked <- pars_names[seq_len(min(n_nuisance_names, n_par_inc_tp_and_gq))]
                
                index_log_lik  <- grep("^log_lik", pars_names, invert = FALSE)
                names_log_lik <- pars_names[index_log_lik]
                if (length(index_log_lik) == 0) {  
                  if (Model_type == "Stan") {  ## if log_lik doesn't exist in Stan model
                    warning("No log_lik parameter found in Stan model. Log_lik will not be computed even if save_log_lik = TRUE")
                  }
                } 
                
                # tictoc::toc(log = TRUE)
            
            }
            
            {
              
                # tictoc::tic("Timer 5")
              
                n_params  <- length(bs_names)
                n_params_inc_tp <- length(bs_names_inc_tp)
                n_params_inc_tp_and_gq <- length(bs_names_inc_tp_and_gq) 
                
                bs_index <-  1:n_params
                bs_index_inc_tp <-  1:n_params_inc_tp
                bs_index_inc_tp_and_gq <-  1:n_params_inc_tp_and_gq
                
                # Mow find names, indexes and N's of tp and gq ONLY
                index_tp <- setdiff(bs_index_inc_tp, bs_index)
                names_tp <- pars_names[index_tp]
                index_tp_wo_log_lik <- setdiff(index_tp, index_log_lik)
                names_tp_wo_log_lik <- pars_names[index_tp_wo_log_lik]
                ## replace names_tp etc. to be w/o log_lik (as stored in seperate array only if user chooses)
                names_tp <- names_tp_wo_log_lik
                index_tp <- index_tp_wo_log_lik
                ##
                index_gq <- setdiff(bs_index_inc_tp_and_gq, bs_index_inc_tp)
                names_gq <- pars_names[index_gq]
                ##
                n_tp <- length(names_tp)
                n_gq <- length(names_gq)
                ##
                # # exclude nuisance params from summary
                # index_wo_nuisance <- (n_nuisance + 1):n_par_inc_tp_and_gq
                # names_wo_nuisance <- pars_names[index_wo_nuisance]
                # n_params_wo_nuisance <- length(names_wo_nuisance) ; n_params_wo_nuisance
                
                index_wo_nuisance <- 1:n_par_inc_tp_and_gq
                names_wo_nuisance <- pars_names[index_wo_nuisance]
                n_params_wo_nuisance <- length(names_wo_nuisance) ; n_params_wo_nuisance
                
                
                ##
                index_wo_log_lik <-  grep("^log_lik", pars_names, invert = TRUE)
                names_wo_log_lik <-  pars_names[index_wo_log_lik]
                ##
                print(head(index_wo_log_lik))
                print(head(index_wo_nuisance))
                ##
                names_wo_nuisance_and_log_lik <-  intersect(names_wo_log_lik, names_wo_nuisance)
                index_wo_nuisance_and_log_lik <-  intersect(index_wo_log_lik, index_wo_nuisance)
                n_params_wo_nuisance_and_log_lik <- length(index_wo_nuisance_and_log_lik)
                ##
                ## ---- MAIN block within the CONSTRAINED draws: the constrained rows AFTER the
                ## nuisance block. n_params_main is an UNCONSTRAINED count; the constrained main
                ## count can differ whenever the main block has dimension-changing constraints,
                ## so the row range comes from constrained metadata:
                print(paste("n_params_main = ", n_params_main))
                n_params_main_constrained <- n_params - n_nuisance_names
                index_params_main <- (n_nuisance_names + 1):(n_params)
                ##
                print(paste("n_params_main_constrained = ", n_params_main_constrained))
                
                # tictoc::toc(log = TRUE)
                
            }
          
            # print(head(index_params_main))
            
            {
                
                 if (sample_nuisance == TRUE) {
                    
                       try({  
                          if (n_nuisance_tracked == n_nuisance) {
                            include_nuisance <- TRUE
                          } else { 
                            include_nuisance <- FALSE
                            warning("assumed all nuisance params = 0 as not all nuisance params were tracked during sampling. Hence some outputs (e.g. log_lik) won't be correct.")
                          }
                       })
                    
                 } else { 
                    
                       include_nuisance <- FALSE
                     
                 }
                 ##
                 # pars_indicies_to_track <- 1:n_par_inc_tp_and_gq
                 pars_indicies_to_track <- 0:(n_par_inc_tp_and_gq - 1) ## start from 0 as C++ uses 0-based indexing
                 n_params_full <- n_par_inc_tp_and_gq
                 ##
                 options(mc.cores = n_threads_summary)
                 Sys.setenv(OMP_NUM_THREADS = n_threads_summary)
                 RcppParallel::setThreadOptions(numThreads = n_threads_summary)
                 ##
                 ##
                 read_constrained_traces <- function(result, 
                                                     use_disk,
                                                     n_chains,
                                                     n_iter,
                                                     n_params,
                                                     trace_dir) {
                       
                             if (use_disk == FALSE) {
                               return(result)  # Already in RAM
                             }
                             
                             read_binary_trace <- function( filepath, 
                                                            n_params, 
                                                            n_iter) {
                               
                                   con <- file(filepath, "rb")
                                   data <- readBin(con, "double", n = n_params * n_iter)
                                   close(con)
                                   matrix(data, nrow = n_params, ncol = n_iter)
                               
                             }
                             
                             traces <- lapply(0:(n_chains - 1), function(i) {

                                 read_binary_trace(
                                   filepath = file.path(trace_dir, paste0("chain_", i, "_constrained.bin")),
                                   n_params = n_params,
                                   n_iter = n_iter)
                             })

                             
                             return(traces)
                 
                 }
                 ##
                 # if (use_disk) {
                 #   
                 #         result <- fn_compute_param_constrain_from_trace_parallel( unc_params_trace_input_main = main_trace,
                 #                                                                   unc_params_trace_input_nuisance = if (is.null(nuisance_trace)) list() else nuisance_trace,
                 #                                                                   pars_indicies_to_track = pars_indicies_to_track,
                 #                                                                   n_params_full = n_params_full,
                 #                                                                   n_nuisance = n_nuisance,
                 #                                                                   n_params_main = n_params_main,
                 #                                                                   include_nuisance = include_nuisance,
                 #                                                                   model_so_file = model_so_file,
                 #                                                                   json_file_path = json_file_path,
                 #                                                                   use_disk = TRUE,  # Enable disk mode
                 #                                                                   trace_dir = "/tmp/constrain_traces")
                 # 
                 # } else { 
                 #   
                 #         result <- fn_compute_param_constrain_from_trace_parallel( unc_params_trace_input_main = main_trace,
                 #                                                                                 unc_params_trace_input_nuisance = if (is.null(nuisance_trace)) list() else nuisance_trace,
                 #                                                                                 pars_indicies_to_track = pars_indicies_to_track,
                 #                                                                                 n_params_full = n_params_full,
                 #                                                                                 n_nuisance = n_nuisance,
                 #                                                                                 n_params_main = n_params_main,
                 #                                                                                 include_nuisance = include_nuisance,
                 #                                                                                 model_so_file = model_so_file,
                 #                                                                                 json_file_path = json_file_path,
                 #                                                                                 use_disk = FALSE,
                 #                                                                                 trace_dir = "/tmp/constrain_traces")
                 #   
                 # }
                 ##
                 ## **** RAM spikes again here (so it ends up being double what it should be), when running "fn_compute_param_constrain_from_trace_v2"
                 ##
                 ## ---- Which LAYOUT does the model being constrained actually use?
                 ##
                 ## param_constrain runs against the compiled model in 'model_so_file'. For an external
                 ## Stan model whose parameters block DECLARES the nuisance
                 ## coordinates, so the complete unconstrained draw is [nuisance | main]. For a BUILT-IN
                 ## model it is the cpp SKELETON, and most skeletons (LC_MVP, LC_MVOP, MVP, MVOP)
                 ## declare the MAIN parameters only - the latent block lives in the C++ likelihood, not
                 ## in the skeleton - so the draw must be main-only. latent_trait is the exception: its
                 ## skeleton does declare u_raw.
                 ##
                 ## Read this off the model's own unconstrained dimension rather than from a list of
                 ## model names, so it stays correct if a skeleton changes. The C++ side validates the
                 ## same quantity and throws "n_nuisance (...) + n_params_main (...) does not match the
                 ## model's unconstrained dimension" when the two disagree.
                 ##
                 bs_tok <- paste(Sys.getpid(), tempdir(), sep = "|")
                 bs_cand <- model_results$init_object$bs_model
                 bs_lib <- if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$lib_name, error = function(e) NULL) else NULL
                 bs_ptr <- if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$model, error = function(e) NULL) else NULL
                 bs_live_ok <- inherits(bs_cand, "StanModel") &&
                               identical(attr(bs_cand, ".nicostan_session_token", exact = TRUE), bs_tok) &&
                               is.raw(bs_ptr) && (length(bs_ptr) == 8L) && !all(bs_ptr == as.raw(0L)) &&
                               is.character(bs_lib) && (length(bs_lib) == 1L) && is.loaded("bs_model_construct_R", PACKAGE = bs_lib)
                 bs_model_live <- if (bs_live_ok) bs_cand else tryCatch({
                       bs_json_fp <- model_results$init_object$json_file_path
                       if (is.null(bs_json_fp) || identical(bs_json_fp, "")) bs_json_fp <- model_results$init_object$Model_args_as_Rcpp_List$json_file_path
                       bs_so_fp <- model_results$init_object$model_so_file
                       if (is.null(bs_so_fp) || identical(bs_so_fp, "")) bs_so_fp <- model_results$init_object$Model_args_as_Rcpp_List$model_so_file
                       bs_rebuilt <- R_fn_create_BridgeStan_model(lib = bs_so_fp,
                                                                  data = bs_json_fp,
                                                                  seed = 123L,
                                                                  stanc_args = NULL,
                                                                  make_args = NULL,
                                                                  auto_chunking = isTRUE(model_results$init_object$auto_chunking))
                       attr(bs_rebuilt, ".nicostan_session_token") <- bs_tok
                       bs_rebuilt
                 }, error = function(e) {
                       warning("create_summary_and_traces: ", conditionMessage(e), call. = FALSE)
                       NULL
                 })
                 if (!is.null(bs_model_live)) model_results$init_object$bs_model <- bs_model_live
                 constrain_model_unc_num <-  if (!is.null(bs_model_live)) {
                       tryCatch(bs_model_live$param_unc_num(), error = function(e) NA_integer_)
                 } else {
                       NA_integer_
                 }
                 ##
                 if (!is.na(constrain_model_unc_num) && (constrain_model_unc_num == n_params_main)) {

                       n_nuisance_for_constrain <-  0L
                       nuisance_trace_for_constrain <-  list()
                       ##
                       if (n_nuisance > 0) {
                         message("create_summary_and_traces: the model used for param_constrain declares ",
                                 n_params_main, " unconstrained coordinates (main only), so the ", n_nuisance,
                                 " nuisance coordinates are not part of its parameter vector - constraining ",
                                 "from the main block alone.")
                       }

                 } else {

                       n_nuisance_for_constrain <-  n_nuisance
                       nuisance_trace_for_constrain <- if (is.null(nuisance_trace)) list() else nuisance_trace

                 }
                 ##
                 if (use_disk) {
                   
                         result <- fn_compute_param_constrain_from_trace_parallel( unc_params_trace_input_main = main_trace,
                                                                                                unc_params_trace_input_nuisance = nuisance_trace_for_constrain,
                                                                                                pars_indicies_to_track = pars_indicies_to_track,
                                                                                                n_params_full = n_params_full,
                                                                                                n_nuisance =
                                                                                                    n_nuisance_for_constrain,
                                                                                                n_params_main = n_params_main,
                                                                                                model_so_file = model_so_file,
                                                                                                json_file_path = json_file_path,
                                                                                                use_disk = TRUE, # Enable disk mode
                                                                                                trace_dir = use_disk_path_post_hoc_dir,
                                                                                                include_tp = TRUE,
                                                                                                include_gq = TRUE)
                         
                         ## Read from disk when needed
                         all_param_outs_trace <- read_constrained_traces( result = result,
                                                                          use_disk = use_disk,
                                                                          n_chains = n_chains,
                                                                          n_iter = n_iter,
                                                                          n_params = n_params_full,
                                                                          trace_dir = use_disk_path_post_hoc_dir)
                 
                 } else if ((n_nuisance_for_constrain == 0) && (n_nuisance > 0) && is.list(nuisance_trace) &&
                            (length(nuisance_trace) > 0) && (NROW(nuisance_trace[[1]]) == n_nuisance)) {

                         ## ---- the nuisance blocks held by NicoStan (nico_reduce_sum): the model reads them through
                         ##      NicoStan's readers, so each draw's nuisance values are set first (the values used
                         ##      outside NicoStan's gradient call), then that draw is constrained, draw by draw:
                         library_name_of_the_model <-  tools::file_path_sans_ext(basename(model_so_file))
                         bs_tok <- paste(Sys.getpid(), tempdir(), sep = "|")
                         bs_cand <- model_results$init_object$bs_model
                         bs_lib <- if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$lib_name, error = function(e) NULL) else NULL
                         bs_ptr <- if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$model, error = function(e) NULL) else NULL
                         bs_live_ok <- inherits(bs_cand, "StanModel") &&
                                       identical(attr(bs_cand, ".nicostan_session_token", exact = TRUE), bs_tok) &&
                                       is.raw(bs_ptr) && (length(bs_ptr) == 8L) && !all(bs_ptr == as.raw(0L)) &&
                                       is.character(bs_lib) && (length(bs_lib) == 1L) && is.loaded("bs_model_construct_R", PACKAGE = bs_lib)
                         bs_model_for_constrain <- if (bs_live_ok) bs_cand else {
                               bs_json_fp <- model_results$init_object$json_file_path
                               if (is.null(bs_json_fp) || identical(bs_json_fp, "")) bs_json_fp <- model_results$init_object$Model_args_as_Rcpp_List$json_file_path
                               bs_so_fp <- model_results$init_object$model_so_file
                               if (is.null(bs_so_fp) || identical(bs_so_fp, "")) bs_so_fp <- model_results$init_object$Model_args_as_Rcpp_List$model_so_file
                               bs_rebuilt <- R_fn_create_BridgeStan_model(lib = bs_so_fp,
                                                                          data = bs_json_fp,
                                                                          seed = 123L,
                                                                          stanc_args = NULL,
                                                                          make_args = NULL,
                                                                          auto_chunking = isTRUE(model_results$init_object$auto_chunking))
                               attr(bs_rebuilt, ".nicostan_session_token") <- bs_tok
                               bs_rebuilt
                         }
                         model_results$init_object$bs_model <-  bs_model_for_constrain
                         rng_for_constrain <-  bs_model_for_constrain$new_rng(seed = 1)
                         all_param_outs_trace <-  lapply(seq_along(main_trace), function(kk) {

                               n_iter_of_chain <-  NCOL(main_trace[[kk]])
                               outputs_of_chain <-  matrix(NA_real_, nrow = length(pars_indicies_to_track),
                                                           ncol = n_iter_of_chain)
                               for (ii in seq_len(n_iter_of_chain)) {
                                     do.call(".C", list( "nicostan_set_the_nuisance_values_used_outside_NicoStan_R",
                                                         as.double(nuisance_trace[[kk]][, ii]),
                                                         as.integer(n_nuisance),
                                                         PACKAGE = library_name_of_the_model))
                                     constrained <-  bs_model_for_constrain$param_constrain(
                                                           theta_unc   = as.double(main_trace[[kk]][, ii]),
                                                           include_tp  = TRUE,
                                                           include_gq  = TRUE,
                                                           rng         = rng_for_constrain)
                                     outputs_of_chain[, ii] <-  constrained[pars_indicies_to_track + 1]
                               }
                               return(outputs_of_chain)
                         })

                         ## (never a silent NaN: a draw whose constrained parameters-block values are not
                         ##  all finite stops here, naming the chain and draw; the transformed parameters and
                         ##  generated quantities may be NaN by the model's own design, as in Stan, so their
                         ##  values that are not finite are counted and named instead)
                         rows_of_the_parameters_block <-  seq_len(n_params_main_constrained)
                         for (kk in seq_along(all_param_outs_trace)) {
                               draws_not_finite <-  which(colSums(!is.finite(
                                                         all_param_outs_trace[[kk]][rows_of_the_parameters_block, ,
                                                                                    drop = FALSE])) > 0)
                               if (length(draws_not_finite) > 0) {
                                     stop(paste0("create_summary_and_traces: the constrained parameters-block ",
                                                 "values of ",
                                                 length(draws_not_finite), " draws of chain ", kk, " (first: draw ",
                                                 draws_not_finite[1], ") are not all finite, with the nuisance ",
                                                 "blocks held by NicoStan"))
                               }
                         }
                         rows_not_finite <-  which(rowSums(!is.finite(do.call(cbind, all_param_outs_trace))) > 0)
                         if (length(rows_not_finite) > 0) {
                               names_not_finite <-  tryCatch(bs_names_inc_tp_and_gq[rows_not_finite],
                                                             error = function(e) as.character(rows_not_finite))
                               message(paste0("create_summary_and_traces: ", length(rows_not_finite),
                                              " transformed parameters / generated quantities have values ",
                                              "that are not finite (as the model computes them): ",
                                              paste0(utils::head(names_not_finite, 10), collapse = ", ")))
                         }

                 } else {
                         
                         ## ---- nuisance blocks held by NicoStan (nico_reduce_sum): the sampler's own constrain
                         ##      puts the kept values back at their positions, so the transformed parameters and the
                         ##      generated quantities use each draw's own nuisance values. A value that was NOT kept
                         ##      cannot be reconstructed: a quantity computed from it would not be the posterior's,
                         ##      so this STOPS rather than save a wrong one (e.g. a quantity from the cutpoints of a
                         ##      random-cutpoint model); a model whose constrain takes the main block alone
                         ##      (n_nuisance_for_constrain = 0, the built-in skeletons) needs none of them:
                         if (n_nuisance > 0 && n_nuisance_for_constrain > 0) {
                               ## (the positions are re-set here because they are one per library and another model
                               ##  may have sampled since; with every value kept they are simply all of them)
                               ## (a trace of a subset of the nuisance blocks named in nuisance_to_track, e.g. CLC_MVOP's
                               ##  C_unc_vec without u_raw: its rows go back at their positions, the others are 0)
                               positions_kept_in_the_trace <-  model_results$init_object$positions_of_the_nuisance_values_kept_in_the_trace
                               rows_of_the_trace <-  if (is.list(nuisance_trace_for_constrain) && (length(nuisance_trace_for_constrain) > 0))
                                                           NROW(nuisance_trace_for_constrain[[1]]) else 0L
                               if ((n_nuisance_for_constrain == n_nuisance) && (rows_of_the_trace > 0) &&
                                   (rows_of_the_trace < n_nuisance) && (length(positions_kept_in_the_trace) == rows_of_the_trace)) {
                                     Rcpp_fn_set_the_positions_of_the_nuisance_values_kept_in_the_trace(
                                           positions_from_0 = as.integer(positions_kept_in_the_trace))
                               } else if (n_nuisance_for_constrain == n_nuisance) {
                                     Rcpp_fn_set_the_positions_of_the_nuisance_values_kept_in_the_trace(
                                           positions_from_0 = as.integer(seq_len(n_nuisance) - 1L))
                               } else {
                                     stop(paste0("create_summary_and_traces: the model holds ", n_nuisance,
                                                 " nuisance values by NicoStan and only ", n_nuisance_for_constrain,
                                                 " of them were kept (nuisance_to_track), so every transformed ",
                                                 "parameter and generated quantity computed from the rest is not ",
                                                 "the posterior's. Run with nuisance_to_track naming every block ",
                                                 "the summaries need, e.g. c(\"beta_z\", \"C_raw\")."))
                               }
                         }
                         ##
                         has_leading_lp <- identical(model_results$init_object$stan_main_param_names[1], "lp__")
                         if (!has_leading_lp) {
                               rows_needed_1based <- sort(unique(as.integer(c(
                                     if (isTRUE(compute_main_params)) index_params_main else integer(0),
                                     if (isTRUE(compute_transformed_parameters) && length(index_tp_wo_log_lik) > 0L) index_tp_wo_log_lik else integer(0),
                                     if (isTRUE(compute_generated_quantities) && length(index_gq) > 0L) index_gq else integer(0),
                                     if (isTRUE(save_log_lik_trace) && identical(Model_type, "Stan") && length(index_log_lik) > 0L) index_log_lik else integer(0)
                               ))))
                               need_tp_constrain <- any(rows_needed_1based > n_params & rows_needed_1based <= n_params_inc_tp)
                               need_gq_constrain <- any(rows_needed_1based > n_params_inc_tp)
                               n_tp_block <- n_params_inc_tp - n_params
                               n_gq_block <- n_params_inc_tp_and_gq - n_params_inc_tp
                               constrain_out_len <- as.integer(n_params + (if (need_tp_constrain) n_tp_block else 0L) + (if (need_gq_constrain) n_gq_block else 0L))
                               tracked_0based <- as.integer(ifelse(rows_needed_1based > n_params_inc_tp & !need_tp_constrain,
                                                                   rows_needed_1based - 1L - n_tp_block,
                                                                   rows_needed_1based - 1L))
                         } else {
                               rows_needed_1based <- seq_len(n_params_full)
                               need_tp_constrain <- TRUE
                               need_gq_constrain <- TRUE
                               constrain_out_len <- as.integer(n_params_full)
                               tracked_0based <- as.integer(pars_indicies_to_track)
                         }
                         all_param_outs_trace <- fn_compute_param_constrain_from_trace_parallel( unc_params_trace_input_main = main_trace,
                                                                                                unc_params_trace_input_nuisance = nuisance_trace_for_constrain,
                                                                                                pars_indicies_to_track = tracked_0based,
                                                                                                n_params_full = constrain_out_len,
                                                                                                n_nuisance =
                                                                                                    n_nuisance_for_constrain,
                                                                                                n_params_main = n_params_main,
                                                                                                model_so_file = model_so_file,
                                                                                                json_file_path = json_file_path,
                                                                                                use_disk = FALSE,
                                                                                                trace_dir = use_disk_path_post_hoc_dir,
                                                                                                include_tp = need_tp_constrain,
                                                                                                include_gq = need_gq_constrain)
                 
                 }
             
            }
            
             
             # if (index_lp == 1) { 
             #   offset <- 1
             # } else { 
             #   offset <- 0
             # }
            
             {
              
                 # tictoc::tic("Timer 7")
                 
                 offset <- 0
                 if (exists("rows_needed_1based", inherits = FALSE)) {
                   fn_map_rows <- function(idx_vec) match(idx_vec - offset, rows_needed_1based)
                 } else {
                   fn_map_rows <- function(idx_vec) idx_vec - offset
                 }
                 # offset <- 1
                 
                 # message(print(paste("offset = ", offset)))
                 # 
                 # message(print(paste("n_chains_sampling = ", n_chains_sampling)))
                 # message(print(paste("n_iter = ", n_iter)))
                 # message(print(paste("n_params_main = ", n_params_main)))
                 # 
                 # message(print(paste("length(all_param_outs_trace) = ", length(all_param_outs_trace))))
                 # message(print(paste("length(index_params_main) = ", length(index_params_main))))
                 # 
                 # message(print(paste("index_params_main = ", index_params_main)))
                 
                 trace_params_main <- array(dim = c(n_params_main_constrained, n_iter, n_chains_sampling))
                 
                 # message(print(str(all_param_outs_trace)))
                
                 if (compute_main_params == TRUE) {
                   kk <- 1
                   # all_param_outs_trace[[kk]][fn_map_rows(index_params_main), 1:n_iter] 
                  ##   trace_params_main[1:n_params_main, 1:n_iter, kk] <- all_param_outs_trace[[kk]][fn_map_rows(index_params_main), 1:n_iter] 
                    for (kk in 1:n_chains_sampling) {
                      try({ 
                         # trace_params_main[1:n_params_main, 1:n_iter, kk] <-   all_param_outs_trace[[kk]][fn_map_rows(index_params_main), 1:n_iter]  
                        trace_params_main[1:n_params_main_constrained, 1:n_iter, kk] <-   all_param_outs_trace[[kk]][fn_map_rows(index_params_main), 1:n_iter]
                      }, silent = TRUE)
                    }
                 }
                   
                 try({
                   trace_tp <- NULL
                   ##
                   message(print(paste("index_tp_wo_log_lik = ")))
                   message(print(head(index_tp_wo_log_lik)))
                   message(print(length(index_tp_wo_log_lik)))
                   ##
                   message(print(paste("index_tp = ")))
                   message(print(head(index_tp)))
                   message(print(length(index_tp)))
                   ##
                   n_tp_wo_log_lik <- length(index_tp_wo_log_lik)
                   
                   if (compute_transformed_parameters == TRUE) { 
                     trace_tp <- array(dim = c(n_tp_wo_log_lik, n_iter, n_chains_sampling))
                     if (n_tp_wo_log_lik > 0L) {
                       for (kk in 1:n_chains_sampling) {
                         trace_tp[1:n_tp_wo_log_lik,  1:n_iter, kk] <- all_param_outs_trace[[kk]][fn_map_rows(index_tp_wo_log_lik), 1:n_iter] #  params_subset_trace[[kk]][param, 1:n_iter]
                       }
                     }
                   }
                 })
               
                 try({ 
                   trace_gq <- NULL
                   if (compute_generated_quantities == TRUE) {
                       trace_gq <- array(dim = c(n_gq, n_iter, n_chains_sampling))
                       if (n_gq > 0L) {
                         for (kk in 1:n_chains_sampling) {
                           trace_gq[1:n_gq, 1:n_iter, kk] <- all_param_outs_trace[[kk]][fn_map_rows(index_gq), 1:n_iter] #  params_subset_trace[[kk]][param, 1:n_iter]
                         }
                       }
                   }
                 })
                 
                 try({ 
                   log_lik_trace <- NULL
                   if (save_log_lik_trace == TRUE) {
                     
                         n_log_lik_names <- length(index_log_lik)
                     
                         log_lik_trace <- array(dim = c(n_log_lik_names, n_iter, n_chains_sampling))
                     
                         if (Model_type == "Stan") {
                           
                                if (n_log_lik_names > 0L) {
                                  for (kk in 1:n_chains_sampling) {
                                      log_lik_trace[1:n_log_lik_names,  1:n_iter, kk] <- all_param_outs_trace[[kk]][fn_map_rows(index_log_lik), 1:n_iter] #  params_subset_trace[[kk]][param, 1:n_iter]
                                  }
                                }
                           
                         } else {  ## if built-in / manual model
                           
                               log_lik_trace <- log_lik_trace_mnl_models
                             
                         }
                     
                   }
                 })
                 
                 # try({ 
                 #    nuisance_trace <- NULL
                 #    if (save_nuisance_trace == TRUE) {
                 #      index_nuisance <- 1:n_nuisance_tracked
                 #      nuisance_trace <- array(dim = c(n_nuisance_tracked, n_iter, n_chains_sampling))
                 #      for (kk in 1:n_chains_sampling) {
                 #        nuisance_trace[1:n_nuisance_tracked,  1:n_iter, kk] <- all_param_outs_trace[[kk]][index_nuisance - offset, 1:n_iter] #  params_subset_trace[[kk]][param, 1:n_iter]
                 #      }
                 #    }
                 # })
              
                 n_cores <- n_threads_summary ## was parallel::detectCores() (see "Thread budget for the summary")
                 
                 rm(all_param_outs_trace)
                 
                 # tictoc::toc(log = TRUE)
             
             }
            
            ## ---- Un-permuting is done in the SKELETON gq (test_perm passed as data).
            ##      Raw main params + tp remain in FITTED order by design (per-fit coords).
            ##      (beta, Omega and L_Omega are re-indexed into the ORIGINAL test order for LC_MVP in the block
            ##      after the commented-out un-permutation code below.)
            test_perm <- model_results$test_perm
            if (is.null(test_perm) && (Model_type %in% c("MVP", "MVOP", "LC_MVP", "LC_MVOP", "CLC_MVOP", "CLC-MVOP"))) {
              warning("create_summary_and_traces: no test_perm in model_results for a built-in model -- old run or R_fn_sample.R not updated.")
            }
            
            # ## ---- Un-permute test-indexed params back to ORIGINAL test order  ----------------------
            # ##      (undoes the Dissmann column reordering applied in R_fn_sample_model)
            # ##
            # test_perm <- model_results$test_perm   ## NULL for non-LC models AND for runs saved before this patch
            # ##
            # if (is.null(test_perm)) {
            #         if (Model_type %in% c("LC_MVP", "LC_MVOP")) {
            #           warning(paste0("create_summary_and_traces: no test_perm found in model_results for an LC model -- ",
            #                          "either an old saved run (pre-patch) or R_fn_sample.R wasn't updated. ",
            #                          "Test-indexed params may be in PERMUTED order!"))
            #         }
            # } else if (!identical(as.integer(test_perm), seq_along(test_perm))) {
            #     
            #         message(paste0("Un-permuting test-indexed params (test_perm = ",
            #                        paste(test_perm, collapse = ","), ")"))
            #         ##
            #         names_main_tmp <- head(names_wo_nuisance_and_log_lik, n_params_main)
            #         ##
            #         map_main <- R_fn_get_unpermute_map(names_main_tmp, 
            #                                            test_perm)
            #         if (map_main$changed) trace_params_main <- trace_params_main[map_main$slice_map, , , drop = FALSE]
            #         ##
            #         if (!is.null(trace_tp)) {
            #           map_tp <- R_fn_get_unpermute_map(names_tp_wo_log_lik, 
            #                                            test_perm)
            #           if (map_tp$changed) trace_tp <- trace_tp[map_tp$slice_map, , , drop = FALSE]
            #           if (length(map_tp$skipped_chol) > 0) {
            #             warning(paste0("Cholesky-factor families left in PERMUTED order (cannot reindex a chol): ",
            #                            paste(map_tp$skipped_chol, collapse = ", ")))
            #           }
            #         }
            #         ##
            #         if (!is.null(trace_gq)) {
            #           map_gq <- R_fn_get_unpermute_map(names_gq,
            #                                            test_perm)
            #           if (map_gq$changed) trace_gq <- trace_gq[map_gq$slice_map, , , drop = FALSE]
            #         }
            #   
            # }
            ##
            ## ---- Test-indexed parameters returned in the ORIGINAL test order (Model_type = "LC_MVP",
            ##      reorder_cols_MVP = TRUE). The sampler works in the fitted test order: fitted slot j holds
            ##      original test test_perm[j], so original test t sits in fitted slot order(test_perm)[t]. The
            ##      skeleton returns Omega_orig, L_Omega_orig, Xbeta_baseline_nd / _d and the generated quantities
            ##      in the original order, but beta (parameters block) and Omega / L_Omega
            ##      (transformed parameters) come back in the fitted order under the same names. Here, draw by draw:
            ##        beta[c,k,t]     <-  beta[c,k,order(test_perm)[t]] of the sampler (the same draws, re-indexed);
            ##        Omega[c,i,j]    <-  Omega_orig[c,i,j]   (= Omega[c,order(test_perm)[i],order(test_perm)[j]]);
            ##        L_Omega[c,i,j]  <-  L_Omega_orig[c,i,j] (the Cholesky factor of Omega_orig, which is not a
            ##                            re-indexing of the fitted-order Cholesky factor).
            ##      Omega_unconstrained_vec stays in the sampler's coordinates of the fitted order: the bounded LDL
            ##      parameterisation of the correlations depends on the test order, so it has no original-order
            ##      counterpart. The raw sampler draws (sampling_object), the burn-in draws and the metric are the
            ##      sampler's own coordinates and stay in the fitted order too. HMC_info records both lists:
            ##
            parameter_families_re_indexed_into_original_test_order <-  character(0)
            parameter_families_left_in_fitted_test_order            <-  character(0)
            ##
            test_order_of_fit_is_not_original_order <-  !is.null(test_perm) &&
                                                        !identical(as.integer(test_perm), seq_along(test_perm))
            ##
            if (test_order_of_fit_is_not_original_order && (Model_type == "Stan")) {
              
                  ## (external Stan models: only y is permuted and NicoStan cannot identify the model's test-indexed
                  ##  parameters, see the reorder_cols_MVP documentation)
                  ## (a Stan model with latent_test_order permutes internally and returns every output in the original
                  ##  order itself, e.g. the four-class LC-MVOP model)
                  if (!is.null(init_object$Stan_data_list$latent_test_order)) {
                        parameter_families_re_indexed_into_original_test_order <-
                              "every output (kept in the original test order by the model itself, through latent_test_order)"
                  } else {
                        parameter_families_left_in_fitted_test_order <-
                              "every test-indexed parameter of the external Stan model (not identified by NicoStan)"
                  }
              
            } else if (test_order_of_fit_is_not_original_order) {
              
                  # if (Model_type != "LC_MVP") {
                  ##
                  ## ---- LC_MVOP too (beta, Omega and L_Omega as for LC_MVP; the cutpoint families below):
                  ##
                  ## (MVP and MVOP too: their skeletons have the same one-class layout, beta[1,k,t], Omega_orig[1,i,j],
                  ##  C_unc_vec[1,j], C_raw_vec[1,j], C_vec[1,j])
                  if (!(Model_type %in% c("MVP", "MVOP", "LC_MVP", "LC_MVOP", "CLC_MVOP", "CLC-MVOP"))) {
                        stop(paste0("create_summary_and_traces: the fit used test_perm = ",
                                    paste(test_perm, collapse = " "), " for Model_type = '", Model_type,
                                    "', but returning the test-indexed parameters in the original test order is ",
                                    "implemented for MVP, MVOP, LC_MVP, LC_MVOP and CLC_MVOP only."))
                  }
                  ##
                  fitted_slot_of_original_test <-  order(test_perm)
                  ##
                  ## ---- beta[c,k,t] (parameters block): the row of original test t takes the draws of fitted slot
                  ##      fitted_slot_of_original_test[t]:
                  ##
                  names_of_main_trace_rows <-  pars_names[index_params_main]
                  beta_rows <-  grep("^beta\\[[0-9]+,[0-9]+,[0-9]+\\]$", names_of_main_trace_rows)
                  if (length(beta_rows) > 0) {
                        beta_indices <-  do.call(rbind,
                                                 lapply(strsplit(sub("^beta\\[(.*)\\]$", "\\1",
                                                                     names_of_main_trace_rows[beta_rows]), ","),
                                                        as.integer))
                        names_of_fitted_rows_holding_the_original_tests <-
                              paste0("beta[", beta_indices[, 1], ",", beta_indices[, 2], ",",
                                     fitted_slot_of_original_test[beta_indices[, 3]], "]")
                        rows_holding_the_original_tests <-  match(names_of_fitted_rows_holding_the_original_tests,
                                                                  names_of_main_trace_rows)
                        if (anyNA(rows_holding_the_original_tests)) {
                              stop("create_summary_and_traces: a beta row of the fitted test order is missing.")
                        }
                        trace_params_main[beta_rows, , ] <-  trace_params_main[rows_holding_the_original_tests, , ,
                                                                               drop = FALSE]
                        parameter_families_re_indexed_into_original_test_order <-  "beta"
                  }
                  ##
                  ## ---- CLC_MVOP: beta, C_vec, Omega_orig and L_Omega_orig in transformed parameters
                  ##      are already returned in ORIGINAL test order by CLC_MVOP_cpp_skeleton.stan.
                  ##
                  ## ---- CLC_MVOP: beta_vec (parameters block, flat) holds the coefficients class by class, then fitted
                  ##      slot by fitted slot, then covariate by covariate (n_covs_per_outcome[c, j] of fitted slot j; the
                  ##      skeleton's beta_fitted). Returned in the ORIGINAL test order: the k-th coefficient of class c and
                  ##      original test t takes the draws of the k-th coefficient of class c and fitted slot
                  ##      fitted_slot_of_original_test[t] (the same order as the skeleton's transformed beta[c, t, k]):
                  ##
                  if (Model_type %in% c("CLC_MVOP", "CLC-MVOP")) {
                        beta_vec_rows <-  grep("^beta_vec\\[[0-9]+\\]$", names_of_main_trace_rows)
                        n_covs_in_fitted_order <-  if (!is.null(init_object$model_args_list$n_free_beta_per_outcome)) {
                              init_object$model_args_list$n_free_beta_per_outcome
                        } else {
                              init_object$model_args_list$n_covariates_per_outcome_mat
                        }
                        if ((length(beta_vec_rows) > 0) && is.null(n_covs_in_fitted_order)) {
                              stop("create_summary_and_traces: no n_free_beta_per_outcome / n_covariates_per_outcome_mat for the CLC_MVOP beta_vec layout.")
                        }
                        if (length(beta_vec_rows) > 0) {
                              start_of_fitted_block <-  matrix(0, nrow = nrow(n_covs_in_fitted_order), ncol = ncol(n_covs_in_fitted_order))
                              position <-  0
                              for (c in 1:nrow(n_covs_in_fitted_order)) {
                                    for (j in 1:ncol(n_covs_in_fitted_order)) {
                                          start_of_fitted_block[c, j] <-  position
                                          position <-  position + n_covs_in_fitted_order[c, j]
                                    }
                              }
                              ## fitted_index_of_original_index[i] = the beta_vec index, in the fitted layout, of the i-th
                              ## coefficient of the original layout:
                              fitted_index_of_original_index <-  c()
                              for (c in 1:nrow(n_covs_in_fitted_order)) {
                                    for (t in 1:ncol(n_covs_in_fitted_order)) {
                                          j <-  fitted_slot_of_original_test[t]
                                          fitted_index_of_original_index <-  c(fitted_index_of_original_index,
                                                                               start_of_fitted_block[c, j] + seq_len(n_covs_in_fitted_order[c, j]))
                                    }
                              }
                              if (length(fitted_index_of_original_index) != length(beta_vec_rows)) {
                                    stop("create_summary_and_traces: the CLC_MVOP beta_vec layout does not match the number of beta_vec rows.")
                              }
                              original_indices_of_beta_vec_rows <-  as.integer(sub("^beta_vec\\[(.*)\\]$", "\\1",
                                                                                   names_of_main_trace_rows[beta_vec_rows]))
                              rows_holding_the_original_coefficients <-
                                    match(paste0("beta_vec[", fitted_index_of_original_index[original_indices_of_beta_vec_rows], "]"),
                                          names_of_main_trace_rows)
                              if (anyNA(rows_holding_the_original_coefficients)) {
                                    stop("create_summary_and_traces: a beta_vec row of the fitted layout is missing.")
                              }
                              trace_params_main[beta_vec_rows, , ] <-  trace_params_main[rows_holding_the_original_coefficients, , ,
                                                                                         drop = FALSE]
                              parameter_families_re_indexed_into_original_test_order <-
                                    c(parameter_families_re_indexed_into_original_test_order, "beta_vec")
                        }
                  }
                  ##
                  ##
                  ## ---- Omega and L_Omega (transformed parameters) <- the skeleton's Omega_orig and L_Omega_orig:
                  ##
                  if (!is.null(trace_tp) && (length(names_tp_wo_log_lik) > 0)) {
                        for (family_name in c("Omega", "L_Omega")) {
                              family_rows <-  grep(paste0("^", family_name, "\\["), names_tp_wo_log_lik)
                              if (length(family_rows) == 0) next
                              names_of_original_order_rows <-  sub(paste0("^", family_name, "\\["),
                                                                  paste0(family_name, "_orig["),
                                                                  names_tp_wo_log_lik[family_rows])
                              original_order_rows <-  match(names_of_original_order_rows, names_tp_wo_log_lik)
                              if (anyNA(original_order_rows)) {
                                    stop(paste0("create_summary_and_traces: the skeleton returns ", family_name,
                                                " but not ", family_name, "_orig for every entry."))
                              }
                              trace_tp[family_rows, , ] <-  trace_tp[original_order_rows, , , drop = FALSE]
                              parameter_families_re_indexed_into_original_test_order <-
                                    c(parameter_families_re_indexed_into_original_test_order, family_name)
                        }
                  }
                  ##
                  ##
                  ## ---- LC_MVOP / CLC_MVOP cutpoints: C_unc_vec (parameters) and C_raw_vec, C_vec (transformed
                  ##      parameters) hold the cutpoints of the ordinal tests concatenated in the
                  ##      ordinal slot order of the fit. Returned concatenated in the ORIGINAL order of the ordinal
                  ##      tests: the block of original ordinal test o is the block of the fitted ordinal slot that
                  ##      holds it (each test's cutpoint transform reads its own block only, so the blocks are the
                  ##      same draws, re-indexed):
                  ##
                  if (Model_type %in% c("LC_MVOP", "MVOP", "CLC_MVOP", "CLC-MVOP")) {
                        n_cat_per_test_in_fitted_order <-  as.numeric(init_object$model_args_list$n_cat_per_test)
                        n_thr_per_fitted_ordinal_slot <-  as.numeric(init_object$model_args_list$n_thr_per_ord_test)
                        if (length(n_thr_per_fitted_ordinal_slot) > 0) {
                              fitted_positions_of_ordinal_slots <-  which(n_cat_per_test_in_fitted_order > 2)
                              original_test_of_fitted_ordinal_slot <-  test_perm[fitted_positions_of_ordinal_slots]
                              fitted_ordinal_slot_of_original_ordinal_test <-
                                    match(sort(original_test_of_fitted_ordinal_slot), original_test_of_fitted_ordinal_slot)
                              end_of_fitted_slot <-  cumsum(n_thr_per_fitted_ordinal_slot)
                              start_of_fitted_slot <-  end_of_fitted_slot - n_thr_per_fitted_ordinal_slot + 1
                              ## fitted_position_of_original_position[j] = the position, in the fitted concatenation, of
                              ## the j-th cutpoint of the original concatenation:
                              fitted_position_of_original_position <-
                                    unlist(lapply(fitted_ordinal_slot_of_original_ordinal_test,
                                                  function(k) start_of_fitted_slot[k]:end_of_fitted_slot[k]))
                              fn_re_index_cutpoint_rows <-  function(trace_array,
                                                                     row_names,
                                                                     family_name) {

                                    family_rows_2d <-  grep(paste0("^", family_name, "\\[[0-9]+,[0-9]+\\]$"), row_names)
                                    if (length(family_rows_2d) > 0) {
                                          indices <-  do.call(rbind, lapply(strsplit(sub(paste0("^", family_name, "\\[(.*)\\]$"),
                                                                                         "\\1", row_names[family_rows_2d]), ","),
                                                                            as.integer))
                                          names_of_fitted_rows <-  paste0(family_name, "[", indices[, 1], ",",
                                                                          fitted_position_of_original_position[indices[, 2]], "]")
                                          fitted_rows <-  match(names_of_fitted_rows, row_names)
                                          if (anyNA(fitted_rows)) {
                                                stop(paste0("create_summary_and_traces: a ", family_name, " row of the fitted ",
                                                            "cutpoint layout is missing."))
                                          }
                                          trace_array[family_rows_2d, , ] <-  trace_array[fitted_rows, , , drop = FALSE]
                                          return(list(trace_array = trace_array, done = TRUE))
                                    }
                                    family_rows_1d <-  grep(paste0("^", family_name, "\\[[0-9]+\\]$"), row_names)
                                    if (length(family_rows_1d) > 0) {
                                          indices_1d <-  as.integer(sub(paste0("^", family_name, "\\[(.*)\\]$"),
                                                                        "\\1", row_names[family_rows_1d]))
                                          names_of_fitted_rows <-  paste0(family_name, "[",
                                                                          fitted_position_of_original_position[indices_1d], "]")
                                          fitted_rows <-  match(names_of_fitted_rows, row_names)
                                          if (anyNA(fitted_rows)) {
                                                stop(paste0("create_summary_and_traces: a ", family_name, " row of the fitted ",
                                                            "cutpoint layout is missing."))
                                          }
                                          trace_array[family_rows_1d, , ] <-  trace_array[fitted_rows, , , drop = FALSE]
                                          return(list(trace_array = trace_array, done = TRUE))
                                    }
                                    return(list(trace_array = trace_array, done = FALSE))
                              }

                              for (main_cut_family in c("C_unc_vec", "d_raw_present")) {
                                    re_indexed <-  fn_re_index_cutpoint_rows( trace_params_main, names_of_main_trace_rows,
                                                                              main_cut_family)
                                    trace_params_main <-  re_indexed$trace_array
                                    if (re_indexed$done) {
                                          parameter_families_re_indexed_into_original_test_order <-
                                                c(parameter_families_re_indexed_into_original_test_order, main_cut_family)
                                    }
                              }
                              if (!is.null(trace_tp) && (length(names_tp_wo_log_lik) > 0)) {
                                    for (family_name in c("C_raw_vec", "C_vec")) {
                                          re_indexed <-  fn_re_index_cutpoint_rows( trace_tp, names_tp_wo_log_lik,
                                                                                    family_name)
                                          trace_tp <-  re_indexed$trace_array
                                          if (re_indexed$done) {
                                                parameter_families_re_indexed_into_original_test_order <-
                                                      c(parameter_families_re_indexed_into_original_test_order, family_name)
                                          }
                                    }
                              }
                        }
                  }
                  ##
                  parameter_families_left_in_fitted_test_order <-
                        intersect(c("Omega_unconstrained_vec", "kappa_and_phi_of_the_pooled_cutpoints"), sub("\\[.*$", "", names_of_main_trace_rows))
                  ##
                  message(colourise(paste0("test order of the fit (fitted slot j holds original test test_perm[j]): ",
                                           paste(test_perm, collapse = " "),
                                           " | returned in the ORIGINAL test order: ",
                                           paste(parameter_families_re_indexed_into_original_test_order,
                                                 collapse = ", "),
                                           " (Omega_orig, L_Omega_orig, Xbeta_baseline and the generated quantities ",
                                           "already were) | left in the fitted order (the sampler's coordinates): ",
                                           paste(parameter_families_left_in_fitted_test_order, collapse = ", ")),
                                    "cyan",
                                    bg = NULL))
              
            }
            
            ### --------- MAIN PARAMETERS / "PARAMETERS" BLOCK IN STAN  ----------------------------------------
            
            
            {
                # tictoc::tic("Timer 8")
                
                Min_ESS_main <- NULL
                Min_ESS_sd_main <-  NULL
                Min_ESS_tail_main <-  NULL
                ## (the min ESS over the parameters of interest, which every efficiency measure uses, and over the
                ##  joint block, i.e. every main parameter and the tracked nuisance parameters)
                Min_ESS_parameters_of_interest <-  NULL
                Min_ESS_sd_parameters_of_interest <-  NULL
                Min_ESS_tail_parameters_of_interest <-  NULL
                parameters_of_interest <-  NULL
                families_of_interest_not_in_the_main_block <-  character(0)
                families_of_main_parameters_for_ESS <-  character(0)
                parameter_families_of_interest_for_min_ESS <-  NULL
                Min_ESS_joint <-  NULL
                Min_ESS_sd_joint <-  NULL
                Min_ESS_tail_joint <-  NULL
                summary_tibble_main_params <- NULL
                names_main <- pars_names[index_params_main]
                
                ## Before calling generate_summary_tibble for main params:
                print(paste("dim trace_params_main:", paste(dim(trace_params_main), collapse=" x ")))
                print(paste("length names_main:", length(names_main)))
                print(paste("n_params_main (unconstrained):", n_params_main))
                print(paste("n_params_main_constrained:", n_params_main_constrained))
                
                if (compute_main_params == TRUE) { 
                  
                      summary_tibble_main_params <- generate_summary_tibble(   n_threads = n_cores,
                                                                                          trace = trace_params_main,
                                                                                          param_names = names_main,
                                                                                          n_to_compute = n_params_main_constrained,
                                                                                          compute_nested_rhat = compute_nested_rhat,
                                                                                          n_chains = n_chains_sampling, 
                                                                                          n_superchains = n_superchains,
                                                                                          nested_rhat_grouping =
                                                                                              nested_rhat_grouping)
                                
                                
                      ## Missing parameter diagnostics must not silently become infinite efficiency or apparent
                      ## convergence.
                      ##
                      ## ---- LC_MVP / LC_MVOP with known (fixed) correlations: the raw coordinate of a known
                      ##      correlation (its Omega_unconstrained_vec entry) is not a model parameter (the
                      ##      transform never reads it; it has an independent standard normal density), so it is
                      ##      left out of the main diagnostics (Min_ESS_main, Min_ESS_sd_main, Max_rhat_main,
                      ##      Max_nested_rhat_main):
                      ##
                      rows_of_main_parameters_in_diagnostics <-  seq_len(length.out = n_params_main_constrained)
                      known_values_indicator_list_of_fit <-
                            model_results$init_object$model_args_list$known_values_indicator_list
                      if ((Model_type %in% c("LC_MVP", "MVP", "LC_MVOP", "MVOP", "CLC_MVOP", "CLC-MVOP")) &&
                          is.list(known_values_indicator_list_of_fit)) {
                            names_of_raw_coordinates_of_known_correlations <-  c()
                            for (c in seq_along(known_values_indicator_list_of_fit)) {
                                  known_indicator_of_class <-  known_values_indicator_list_of_fit[[c]]
                                  for (i in seq_len(nrow(known_indicator_of_class))[-1]) {
                                        for (j in seq_len(i - 1)) {
                                              if (known_indicator_of_class[i, j] == 1) {
                                                    position_in_class_raw_vector <-  (i - 1) * (i - 2) / 2 + j
                                                    names_of_raw_coordinates_of_known_correlations <-
                                                          c(names_of_raw_coordinates_of_known_correlations,
                                                            paste0("Omega_unconstrained_vec[", c, ",",
                                                                   position_in_class_raw_vector, "]"))
                                              }
                                        }
                                  }
                            }
                            parameter_names_in_diagnostics <-
                                  summary_tibble_main_params$parameter[rows_of_main_parameters_in_diagnostics]
                            rows_left_out <-  which(parameter_names_in_diagnostics %in%
                                                    names_of_raw_coordinates_of_known_correlations)
                            if (length(rows_left_out) > 0) {
                                  message(colourise(paste0("Raw coordinates of known correlations left out of ",
                                                           "the main diagnostics (Min ESS / R-hat): ",
                                                           paste(parameter_names_in_diagnostics[rows_left_out],
                                                                 collapse = ", ")), "cyan",
                                                    bg = NULL))
                                  rows_of_main_parameters_in_diagnostics <-
                                        rows_of_main_parameters_in_diagnostics[-rows_left_out]
                            }
                      }
                      rows_of_main_parameters_for_ESS <- rows_of_main_parameters_in_diagnostics
                      Stan_model_file_path <- model_results$init_object$Stan_model_file_path
                      if (identical(Model_type, "Stan") &&
                          is.character(Stan_model_file_path) &&
                          length(Stan_model_file_path) == 1 &&
                          file.exists(Stan_model_file_path)) {
                            Stan_model_source <- paste0(readLines(con = Stan_model_file_path, warn = FALSE),
                                                        collapse = "\n")
                            names_of_structurally_fixed_parameters <-
                                  fn_names_of_structurally_fixed_stan_parameter_values(
                                        Stan_model_source = Stan_model_source,
                                        parameter_names =
                                              summary_tibble_main_params$parameter[
                                                    rows_of_main_parameters_for_ESS])
                            rows_left_out <- which(
                                  summary_tibble_main_params$parameter[
                                        rows_of_main_parameters_for_ESS] %in%
                                        names_of_structurally_fixed_parameters)
                            if (length(rows_left_out) > 0) {
                                  message(colourise(paste0(
                                        "Structurally fixed Stan parameter values left out of main ESS diagnostics: ",
                                        paste(summary_tibble_main_params$parameter[
                                                    rows_of_main_parameters_for_ESS][rows_left_out],
                                              collapse = ", ")), "cyan",
                                                    bg = NULL))
                                  rows_of_main_parameters_for_ESS <-
                                        rows_of_main_parameters_for_ESS[-rows_left_out]
                            }
                      }
                      # main_ess_values <- summary_tibble_main_params$n_eff[seq_len(length.out =
                      #                                                       n_params_main_constrained)]
                      # main_rhat_values <- summary_tibble_main_params$Rhat[seq_len(length.out =
                      #                                                       n_params_main_constrained)]
                      main_ess_values <-  summary_tibble_main_params$n_eff[rows_of_main_parameters_for_ESS]
                      main_rhat_values <-  summary_tibble_main_params$Rhat[rows_of_main_parameters_in_diagnostics]
                      Min_ESS_main <- if (length(x = main_ess_values) > 0 && all(is.finite(x = main_ess_values)))
                          min(main_ess_values) else NA_real_
                      ## the same minimum for the ESS of the centred squared draws (n_eff_sd, the posterior SD's ESS):
                      # main_ess_sd_values <- summary_tibble_main_params$n_eff_sd[seq_len(length.out =
                      #                                                             n_params_main_constrained)]
                      main_ess_sd_values <-
                            summary_tibble_main_params$n_eff_sd[rows_of_main_parameters_for_ESS]
                      Min_ESS_sd_main <-  if (length(x = main_ess_sd_values) > 0 &&
                                              all(is.finite(x = main_ess_sd_values)))
                          min(main_ess_sd_values) else NA_real_
                      ## the same minimum for the tail ESS:
                      main_ess_tail_values <-
                            summary_tibble_main_params$n_eff_tail[rows_of_main_parameters_for_ESS]
                      Min_ESS_tail_main <-  if (length(x = main_ess_tail_values) > 0 &&
                                               all(is.finite(x = main_ess_tail_values))) {
                          min(main_ess_tail_values)
                      } else NA_real_
                      ##
                      ## ---- primary: the min ESS over the parameters of interest, which every efficiency
                      ##      measure below uses, whatever the burn-in adaptation block (main, joint or
                      ##      interest_only), so that fits with different blocks are compared on the same
                      ##      parameters. The parameters of interest are the main parameters of
                      ##      parameter_families_of_interest_for_min_ESS ($sample(); NULL there = interest_only,
                      ##      else the built-in LC_MVP / LC_MVOP set, else every main parameter). The secondary
                      ##      min ESS (Min_ESS_main above) is over every main parameter, i.e. the parameters block
                      ##      except the nuisance parameters:
                      ##
                      fn_smallest_value_or_NA <-  function(values) {

                            if (length(x = values) > 0 && all(is.finite(x = values))) min(values) else NA_real_
                      }

                      parameter_families_of_interest_for_min_ESS <-
                            model_results$parameter_families_of_interest_for_min_ESS
                      rows_of_parameters_of_interest <-  rows_of_main_parameters_for_ESS
                      if (length(x = parameter_families_of_interest_for_min_ESS) > 0) {
                            names_of_main_parameters_for_ESS <-
                                  summary_tibble_main_params$parameter[rows_of_main_parameters_for_ESS]
                            families_of_main_parameters_for_ESS <-
                                  sub(pattern = "[.\\[].*$", replacement = "",
                                      x = names_of_main_parameters_for_ESS)
                            is_parameter_of_interest <-  families_of_main_parameters_for_ESS %in%
                                                         parameter_families_of_interest_for_min_ESS
                            ## (families of interest that are not main parameters, e.g. the generated quantities
                            ##  Se_baseline and Sp_baseline, are searched in the transformed parameters and the generated
                            ##  quantities below)
                            families_of_interest_not_in_the_main_block <-
                                  setdiff(parameter_families_of_interest_for_min_ESS,
                                          families_of_main_parameters_for_ESS)
                            rows_of_parameters_of_interest <-  rows_of_main_parameters_for_ESS[
                                  is_parameter_of_interest]
                      }
                      Min_ESS_parameters_of_interest <-  fn_smallest_value_or_NA(
                            summary_tibble_main_params$n_eff[rows_of_parameters_of_interest])
                      Min_ESS_sd_parameters_of_interest <-  fn_smallest_value_or_NA(
                            summary_tibble_main_params$n_eff_sd[rows_of_parameters_of_interest])
                      Min_ESS_tail_parameters_of_interest <-  fn_smallest_value_or_NA(
                            summary_tibble_main_params$n_eff_tail[rows_of_parameters_of_interest])
                      parameters_of_interest <-  summary_tibble_main_params$parameter[rows_of_parameters_of_interest]
                      ##
                      ## ---- tertiary: the min ESS over the joint block, i.e. every main parameter and the tracked
                      ##      nuisance parameters; only with n_nuisance_to_track > 0 (otherwise no nuisance draws are
                      ##      stored, so it stays NA):
                      ##
                      Min_ESS_joint <-  NA_real_
                      Min_ESS_sd_joint <-  NA_real_
                      Min_ESS_tail_joint <-  NA_real_
                      if (!is.null(nuisance_trace)) {
                            Min_ESS_of_tracked_nuisance_by_type <-  tryCatch(expr = {
                                  nuisance_trace_by_chain <-  if (is.list(nuisance_trace)) nuisance_trace else
                                                              list(nuisance_trace)
                                  n_tracked_nuisance <-  NROW(nuisance_trace_by_chain[[1]])
                                  n_iterations_of_tracked_nuisance <-  NCOL(nuisance_trace_by_chain[[1]])
                                  tracked_nuisance_trace_array <-  array(dim = c(n_tracked_nuisance,
                                                                                 n_iterations_of_tracked_nuisance,
                                                                                 length(nuisance_trace_by_chain)))
                                  for (kk in seq_along(nuisance_trace_by_chain)) {
                                        tracked_nuisance_trace_array[, , kk] <-
                                              as.matrix(nuisance_trace_by_chain[[kk]])
                                  }
                                  summary_tibble_tracked_nuisance <-  generate_summary_tibble(
                                        n_threads = n_cores,
                                        trace = tracked_nuisance_trace_array,
                                        param_names = paste0("nuisance[", seq_len(n_tracked_nuisance), "]"),
                                        n_to_compute = n_tracked_nuisance,
                                        compute_nested_rhat = FALSE,
                                        n_chains = length(nuisance_trace_by_chain),
                                        n_superchains = n_superchains,
                                        nested_rhat_grouping = nested_rhat_grouping)
                                  c( bulk = fn_smallest_value_or_NA(summary_tibble_tracked_nuisance$n_eff),
                                     tail = fn_smallest_value_or_NA(summary_tibble_tracked_nuisance$n_eff_tail),
                                     sd   = fn_smallest_value_or_NA(summary_tibble_tracked_nuisance$n_eff_sd))
                            }, error = function(condition) {

                                  message(paste0("min ESS (joint) not computed: ", conditionMessage(condition)))
                                  c(bulk = NA_real_, tail = NA_real_, sd = NA_real_)
                            })

                            Min_ESS_joint <-  min(Min_ESS_main,
                                                  Min_ESS_of_tracked_nuisance_by_type[["bulk"]])
                            Min_ESS_sd_joint <-  min(Min_ESS_sd_main,
                                                     Min_ESS_of_tracked_nuisance_by_type[["sd"]])
                            Min_ESS_tail_joint <-  min(Min_ESS_tail_main,
                                                       Min_ESS_of_tracked_nuisance_by_type[["tail"]])
                      }
                      ##
                      Max_rhat_main <- if (length(x = main_rhat_values) > 0 && !anyNA(x = main_rhat_values))
                          max(main_rhat_values) else NA_real_
                      Max_nested_rhat_main <- NULL
                      if (compute_nested_rhat == TRUE) {
                         # main_nested_rhat_values <- summary_tibble_main_params$n_Rhat[seq_len(length.out =
                         #                                                               n_params_main_constrained)]
                         main_nested_rhat_values <-
                               summary_tibble_main_params$n_Rhat[rows_of_main_parameters_in_diagnostics]
                         Max_nested_rhat_main <- if (length(x = main_nested_rhat_values) > 0 &&
                                                     !anyNA(x = main_nested_rhat_values))
                             max(main_nested_rhat_values) else NA_real_
                      } 
                            
                }
               
                # tictoc::toc(log = TRUE)
            }
          
            ### --------- GENERATED QUANTITIES ---------------------------------------------------------------- 
            
            ## Before calling generate_summary_tibble for gq:
            print(paste("dim trace_gq:", paste(dim(trace_gq), collapse=" x ")))
            print(paste("length names_gq:", length(names_gq)))
            print(paste("n_gq:", n_gq))
            
            {
                # tictoc::tic("Timer 9")
                
                summary_tibble_generated_quantities <- NULL
                
                if  ((compute_generated_quantities == TRUE) && (n_gq > 0))  { 
                          
                      summary_tibble_generated_quantities <- generate_summary_tibble(    n_threads = n_cores,
                                                                                                    trace = trace_gq,
                                                                                                    param_names = names_gq,
                                                                                                    n_to_compute = n_gq,
                                                                                                    compute_nested_rhat = compute_nested_rhat,
                                                                                                    n_chains = n_chains_sampling,
                                                                                                    n_superchains = n_superchains,
                                                                                                    nested_rhat_grouping = nested_rhat_grouping)


                }

                # tictoc::toc(log = TRUE)
            }

            
            ### --------- TRANSFORMED PARAMETERS -------------------------------------------------------------- 
            
            ## Before calling generate_summary_tibble for tp:
            print(paste("dim trace_tp:", paste(dim(trace_tp), collapse=" x ")))
            print(paste("length names_tp_wo_log_lik:", length(names_tp_wo_log_lik)))
            print(paste("n_tp_wo_log_lik:", n_tp_wo_log_lik))
            
            {
                # tictoc::tic("Timer 10")
                
                summary_tibble_transformed_parameters <- NULL
                if ((compute_transformed_parameters == TRUE) && (n_tp > 0)) {
                  
                      ## Remove log-lik trace from tp trace array (since we store it in seperate array called "log_lik_trace" if user chooses to store it)
                      ## trace_tp <- R_fn_remove_log_lik_from_array(trace_tp)
                      
                      summary_tibble_transformed_parameters <- generate_summary_tibble(      n_threads = n_cores,
                                                                                                        trace = trace_tp,
                                                                                                        param_names = names_tp_wo_log_lik,
                                                                                                        n_to_compute = n_tp_wo_log_lik,
                                                                                                        compute_nested_rhat = compute_nested_rhat,
                                                                                                        n_chains = n_chains_sampling, 
                                                                                                        n_superchains = n_superchains,
                                                                                                        nested_rhat_grouping = nested_rhat_grouping)

                }

                # tictoc::toc(log = TRUE)
            }
            ##
            ## ---- the min ESS over the parameters of interest whose families are not main parameters (e.g. the generated
            ##      quantities Se_baseline and Sp_baseline): searched over the transformed parameters and the generated
            ##      quantities, together with the main parameters of interest found above; quantities with an undefined
            ##      ESS (draws that never change) are left out:
            ##
            if (length(x = families_of_interest_not_in_the_main_block) > 0) {

                  summary_tibble_of_other_quantities <-  rbind(summary_tibble_transformed_parameters,
                                                               summary_tibble_generated_quantities)
                  families_of_other_quantities <-  if (is.null(summary_tibble_of_other_quantities)) character(0) else
                        sub(pattern = "[.\\[].*$", replacement = "", x = summary_tibble_of_other_quantities$parameter)
                  families_found_nowhere <-  setdiff(families_of_interest_not_in_the_main_block,
                                                     families_of_other_quantities)
                  if (length(families_found_nowhere) > 0) {
                        stop(paste0("parameter_families_of_interest_for_min_ESS: ",
                                    paste(families_found_nowhere, collapse = ", "),
                                    " match(es) no main parameter, transformed parameter or generated quantity (with ",
                                    "compute_transformed_parameters / compute_generated_quantities = TRUE); the families ",
                                    "are: ", paste(unique(c(families_of_main_parameters_for_ESS,
                                                            families_of_other_quantities)), collapse = ", "), "."))
                  }
                  rows_of_other_quantities_of_interest <-  which(families_of_other_quantities %in%
                                                                 families_of_interest_not_in_the_main_block)
                  fn_smallest_finite_value_or_NA <-  function(values) {

                        values <-  values[is.finite(x = values)]
                        if (length(x = values) > 0) min(values) else NA_real_

                  }
                  Min_ESS_parameters_of_interest <-  fn_smallest_finite_value_or_NA(c(
                        summary_tibble_main_params$n_eff[rows_of_parameters_of_interest],
                        summary_tibble_of_other_quantities$n_eff[rows_of_other_quantities_of_interest]))
                  Min_ESS_sd_parameters_of_interest <-  fn_smallest_finite_value_or_NA(c(
                        summary_tibble_main_params$n_eff_sd[rows_of_parameters_of_interest],
                        summary_tibble_of_other_quantities$n_eff_sd[rows_of_other_quantities_of_interest]))
                  Min_ESS_tail_parameters_of_interest <-  fn_smallest_finite_value_or_NA(c(
                        summary_tibble_main_params$n_eff_tail[rows_of_parameters_of_interest],
                        summary_tibble_of_other_quantities$n_eff_tail[rows_of_other_quantities_of_interest]))
                  parameters_of_interest <-  c(summary_tibble_main_params$parameter[rows_of_parameters_of_interest],
                                               summary_tibble_of_other_quantities$parameter[
                                                     rows_of_other_quantities_of_interest])

            }

             #### -----------------------------  DF / tibble creation (for "posterior" and "bayesplot" R packages)  --------------------------------------------
             trace_params_main_tibble <- NULL ;   trace_params_main_reshaped <- NULL
             trace_transformed_params_tibble <- NULL ;   trace_tp_reshaped <- NULL
             trace_generated_quantities_tibble <- NULL ; trace_gq_reshaped <- NULL
          
             ## re-shape data (so can easily use with "posterior" & "bayesplot" R packages)
             trace_params_main_reshaped <-  base::aperm(trace_params_main, c(2, 3, 1))
             if (compute_transformed_parameters == TRUE)   trace_tp_reshaped <- base::aperm(trace_tp, c(2, 3, 1))
             if (compute_generated_quantities == TRUE)     trace_gq_reshaped <- base::aperm(trace_gq, c(2, 3, 1))
            
             ## add the parameter names to the array
             dimnames(trace_params_main_reshaped) <- list( iterations = 1:n_iter, 
                                                           chains = 1:n_chains_sampling, 
                                                           parameters = names_main)
             ##
             if (compute_transformed_parameters == TRUE)  dimnames(trace_tp_reshaped) <- list( iterations = 1:n_iter, 
                                                                                               chains = 1:n_chains_sampling,
                                                                                               parameters = names_tp_wo_log_lik)
             ##
             if (compute_generated_quantities == TRUE) dimnames(trace_gq_reshaped) <- list( iterations = 1:n_iter, 
                                                                                            chains = 1:n_chains_sampling, 
                                                                                            parameters = names_gq)
            
             ## then convert from array -> to df/tibble format  
             if (save_trace_tibbles == TRUE) {
                 mat_main <- matrix(trace_params_main_reshaped,
                                    nrow = n_iter * n_chains_sampling,
                                    ncol = dim(trace_params_main_reshaped)[3L])
                 colnames(mat_main) <- dimnames(trace_params_main_reshaped)[[3L]]
                 trace_params_main_tibble <- dplyr::as_tibble(mat_main)
                 trace_params_main_tibble$.chain <- rep(seq_len(n_chains_sampling), each = n_iter)
                 trace_params_main_tibble$.iteration <- rep(seq_len(n_iter), times = n_chains_sampling)
                 trace_params_main_tibble$.draw <- seq_len(n_iter * n_chains_sampling)
                 if (compute_transformed_parameters == TRUE) {
                     mat_tp <- matrix(trace_tp_reshaped,
                                      nrow = n_iter * n_chains_sampling,
                                      ncol = dim(trace_tp_reshaped)[3L])
                     colnames(mat_tp) <- dimnames(trace_tp_reshaped)[[3L]]
                     trace_transformed_params_tibble <- dplyr::as_tibble(mat_tp)
                     trace_transformed_params_tibble$.chain <- trace_params_main_tibble$.chain
                     trace_transformed_params_tibble$.iteration <- trace_params_main_tibble$.iteration
                     trace_transformed_params_tibble$.draw <- trace_params_main_tibble$.draw
                 }
                 if (compute_generated_quantities == TRUE) {
                     mat_gq <- matrix(trace_gq_reshaped,
                                      nrow = n_iter * n_chains_sampling,
                                      ncol = dim(trace_gq_reshaped)[3L])
                     colnames(mat_gq) <- dimnames(trace_gq_reshaped)[[3L]]
                     trace_generated_quantities_tibble <- dplyr::as_tibble(mat_gq)
                     trace_generated_quantities_tibble$.chain <- trace_params_main_tibble$.chain
                     trace_generated_quantities_tibble$.iteration <- trace_params_main_tibble$.iteration
                     trace_generated_quantities_tibble$.draw <- trace_params_main_tibble$.draw
                 }
             }
             ##
             ##  ----- Make OVERALL (full) draws array   --------------- 
             ##
             dims_main <- dim(trace_params_main_reshaped)[3]
             dims_tp <- dim(trace_tp_reshaped)[3]
             dims_gq <- dim(trace_gq_reshaped)[3]
             ##
             dim_total <- dims_main
             if (compute_transformed_parameters == TRUE) dim_total <- dim_total + dims_tp
             if (compute_generated_quantities == TRUE)   dim_total <- dim_total + dims_gq
             ##
             names_total <- names_main
             if (compute_transformed_parameters == TRUE) names_total <- c(names_total, names_tp_wo_log_lik)
             if (compute_generated_quantities == TRUE)   names_total <- c(names_total, names_gq)
             ##
             draws_array <- array(NA, dim = c(n_iter, n_chains_sampling, dim_total))
             draws_array[1:n_iter, 1:n_chains_sampling, 1:dims_main] <- trace_params_main_reshaped # main first 
             ##
             if ((compute_transformed_parameters == TRUE) && (dims_tp > 0L)) {
               draws_array[1:n_iter, 1:n_chains_sampling, (dims_main + 1):(dims_main + dims_tp)] <- trace_tp_reshaped
             }
             if ((compute_generated_quantities == TRUE) && (compute_transformed_parameters == TRUE) && (dims_gq > 0L)) {
               draws_array[1:n_iter, 1:n_chains_sampling, (dims_main + dims_tp + 1):(dims_main + dims_tp + dims_gq)] <- trace_gq_reshaped
             }
             ##
             if ((compute_generated_quantities == TRUE) && (compute_transformed_parameters == FALSE) && (dims_gq > 0L)) {
               draws_array[1:n_iter, 1:n_chains_sampling, (dims_main + 1):(dims_main + dims_gq)] <- trace_gq_reshaped
             }
             if ((compute_generated_quantities == FALSE) && (compute_transformed_parameters == TRUE) && (dims_tp > 0L)) {
               draws_array[1:n_iter, 1:n_chains_sampling, (dims_main + 1):(dims_main + dims_tp)] <- trace_tp_reshaped
             }
             ##
             dimnames(draws_array) <- list( iterations = 1:n_iter, 
                                            chains = 1:n_chains_sampling, 
                                            parameters = names_total)
             ##
             try({
               summaries_toc_result <-  tictoc::toc(log = TRUE)
               print(summaries_toc_result)
               tictoc::tic.clearlog()
               ## elapsed seconds straight from toc()'s numbers. Parsing the "X sec elapsed" text with "\\d+\\.\\d+"
               ## gave NA whenever the time rounded to a whole second (tictoc then prints e.g. "2 sec elapsed"):
               time_summaries <- as.numeric(summaries_toc_result$toc - summaries_toc_result$tic)
             })
             ##
             time_total <- time_summaries + time_burnin + time_sampling
             ##
             EHMC_args_as_Rcpp_List <- model_results$burnin_object$EHMC_args_as_Rcpp_List
             ##
             try({
                message(((paste("time_burnin = ", round(time_burnin, 1)))))
                message(((paste("time_sampling = ", round(time_sampling, 1)))))
                message(((paste("time_summaries = ", round(time_summaries, 1)))))
                ##
                message(((paste("time_total = ", round(time_total, 1)))))
                ##
                L_main_during_sampling <- (EHMC_args_as_Rcpp_List$tau_main / EHMC_args_as_Rcpp_List$eps_main)
                message(((paste("L (main) = L_main_during_sampling", round(L_main_during_sampling, 1)))))
             })
          
             # ESS_per_sec_samp <- Min_ESS_main / time_sampling
             # ESS_per_sec_total <- Min_ESS_main / time_total
             # ESS_sd_per_sec_samp <-  if (is.null(Min_ESS_sd_main)) NA_real_ else Min_ESS_sd_main / time_sampling
             # ESS_sd_per_sec_total <-  if (is.null(Min_ESS_sd_main)) NA_real_ else Min_ESS_sd_main / time_total
             ## (over the parameters of interest)
             ESS_per_sec_samp <- Min_ESS_parameters_of_interest / time_sampling
             ESS_per_sec_total <- Min_ESS_parameters_of_interest / time_total
             ESS_sd_per_sec_samp <-  if (is.null(Min_ESS_sd_parameters_of_interest)) NA_real_ else
                                           Min_ESS_sd_parameters_of_interest / time_sampling
             ESS_sd_per_sec_total <-  if (is.null(Min_ESS_sd_parameters_of_interest)) NA_real_ else
                                            Min_ESS_sd_parameters_of_interest / time_total
             Min_ess_sd_per_grad_main_samp <-  NA_real_
            
             try({
                message(((paste("Max R-hat (parameters block, main only) = ", round(Max_rhat_main, 4)))))
             }, silent = TRUE)
             try({
                message(((paste( "Max nested R-hat (parameters block, main only) = ",
                                 round(Max_nested_rhat_main, 4)))))
             }, silent = TRUE)
             try({
                ## primary (every efficiency measure from here on uses it), secondary and tertiary min ESS:
                message(paste0("Min ESS (parameters of interest: ",
                               if (length(x = parameter_families_of_interest_for_min_ESS) > 0) {
                                     paste(parameter_families_of_interest_for_min_ESS, collapse = ", ")
                               } else "every main parameter", ") = ", round(Min_ESS_parameters_of_interest, 0),
                               " (tail ", round(Min_ESS_tail_parameters_of_interest, 0), ", ESS(theta^2) ",
                               round(Min_ESS_sd_parameters_of_interest, 0), ")"))
                message(paste0("Min ESS (main only: every main parameter, i.e. the parameters block except the ",
                               "nuisance parameters) = ", round(Min_ESS_main, 0)))
                message(paste0("Min ESS (joint: every main parameter and the tracked nuisance parameters) = ",
                               if (is.na(Min_ESS_joint)) "not computed (no nuisance parameters tracked)" else
                                     round(Min_ESS_joint, 0)))
                ##
                # message(((paste("Min ESS / sec [samp.] (parameters block, main only) = ",
                #                 signif(ESS_per_sec_samp, 3)))))
                # message(((paste("Min ESS / sec [overall] (parameters block, main only) = ",
                #                 signif(ESS_per_sec_total, 3)))))
                message(paste0("Min ESS / sec [samp.] (parameters of interest) = ", signif(ESS_per_sec_samp, 3)))
                message(paste0("Min ESS / sec [overall] (parameters of interest) = ", signif(ESS_per_sec_total, 3)))
             }, silent = TRUE)
             try({
                message(((paste("Min ESS(theta^2) [posterior SD's ESS] (parameters block, main only) = ",
                                round(Min_ESS_sd_main, 0)))))
                message(((paste("Min ESS(theta^2) / sec [samp.] (parameters block, main only) = ",
                                signif(ESS_sd_per_sec_samp, 3)))))
             }, silent = TRUE)
             try({ 
                L_main_during_sampling <- (EHMC_args_as_Rcpp_List$tau_main / EHMC_args_as_Rcpp_List$eps_main)
                ## n_grad_evals_sampling_main <- L_main_during_sampling * n_iter * n_chains_sampling
                ## executed gradients: the sampler takes L_ii = max(1, ceiling(tau_ii / eps)) steps with tau_ii ~ U(0,
                ## 2 * tau) when the sampling trajectory length is randomised, so the expected count per iteration is
                ## ( f * (f + 1) / 2 + (a - f) * (f + 1) ) / a with a = 2 * tau / eps and f = floor(a) (max(1,
                ## ceiling(tau / eps)) without jitter):
                ## L_main_expected_steps_sampling <- if (is.null(EHMC_args_as_Rcpp_List$randomize_tau) || isTRUE(EHMC_args_as_Rcpp_List$randomize_tau)) {
                ##       upper_bound_in_steps <- 2 * L_main_during_sampling
                ##       whole_steps_below_upper_bound <- floor(upper_bound_in_steps)
                ##       ( whole_steps_below_upper_bound * (whole_steps_below_upper_bound + 1) / 2 +
                ##         (upper_bound_in_steps - whole_steps_below_upper_bound) * (whole_steps_below_upper_bound + 1) ) / upper_bound_in_steps
                ## } else max(1, ceiling(L_main_during_sampling))
                ## n_grad_evals_sampling_main <- L_main_expected_steps_sampling * n_iter * n_chains_sampling
                ##
                ## gradient EVALUATIONS per chain for the native sampling path (runtime/MCMC; one sampling call per
                ## chain covers all n_iter iterations and the endpoint-reuse flag lives for that call):
                ##     main-only (no nuisance) or standard joint HMC (diffusion off, not partitioned):  (E[L] + 1) *
                ##     n_iter
                ##     joint diffusion, kick_flow_kick (endpoint gradient reused):                       E[L] * n_iter
                ##       + 1
                ##     joint diffusion, flow_kick_flow:                                                  (E[L] + 1) *
                ##     n_iter + 1 partitioned:  (E[L_main] + 1) * n_iter main, and (E[L_us] + 1) * n_iter nuisance
                ##     (below)
                ## with E[L] = E[max(1, ceiling(tau_ii / eps))], tau_ii ~ U(0, 2 * max(tau, eps)) (the sampler raises
                ## tau to eps first):
                fn_expected_leapfrog_steps_sampling <-  function(tau,
                                                                 eps,
                                                                 randomize_tau_sampling) {

                      steps_nominal <-  max(tau, eps) / eps
                      if (!isTRUE(randomize_tau_sampling)) return(max(1, ceiling(steps_nominal)))
                      upper_bound_in_steps <-  2 * steps_nominal
                      whole_steps_below_upper_bound <-  floor(upper_bound_in_steps)
                      return(( whole_steps_below_upper_bound * (whole_steps_below_upper_bound + 1) / 2 +
                               (upper_bound_in_steps - whole_steps_below_upper_bound) *
                               (whole_steps_below_upper_bound + 1) ) / upper_bound_in_steps)
                }

                randomize_tau_sampling_used <-  if (!is.null(model_results$randomize_tau_sampling)) {
                      isTRUE(model_results$randomize_tau_sampling)
                } else (is.null(EHMC_args_as_Rcpp_List$randomize_tau) || isTRUE(EHMC_args_as_Rcpp_List$randomize_tau))
                diffusion_HMC_integrator_used <-  if (is.null(EHMC_args_as_Rcpp_List$diffusion_HMC_integrator))
                                                      "kick_flow_kick" else
                                                  EHMC_args_as_Rcpp_List$diffusion_HMC_integrator
                has_nuisance_parameters <-  isTRUE(sample_nuisance) && isTRUE(n_nuisance > 0)
                is_joint_diffusion_path <-  has_nuisance_parameters && isTRUE(diffusion_HMC) &&
                                            !isTRUE(partitioned_HMC)
                endpoint_evaluations_per_iteration <-  if (is_joint_diffusion_path &&
                                                           identical(diffusion_HMC_integrator_used, "kick_flow_kick"))
                                                           0 else 1
                start_of_call_evaluations_per_chain <-  if (is_joint_diffusion_path) 1 else 0
                L_main_expected_steps_sampling <-  fn_expected_leapfrog_steps_sampling(
                    tau =
                         EHMC_args_as_Rcpp_List$tau_main,
                    eps =
                        EHMC_args_as_Rcpp_List$eps_main,
                    randomize_tau_sampling =
                        randomize_tau_sampling_used)
                n_grad_evals_sampling_main <- ((L_main_expected_steps_sampling + endpoint_evaluations_per_iteration) *
                                               n_iter + start_of_call_evaluations_per_chain) * n_chains_sampling
                # Min_ess_per_grad_main_samp <-  Min_ESS_main / n_grad_evals_sampling_main
                # Min_ess_sd_per_grad_main_samp <-  Min_ESS_sd_main / n_grad_evals_sampling_main
                Min_ess_per_grad_main_samp <-  Min_ESS_parameters_of_interest / n_grad_evals_sampling_main
                Min_ess_sd_per_grad_main_samp <-  Min_ESS_sd_parameters_of_interest / n_grad_evals_sampling_main
             }, silent = TRUE)
             try({
                L_us_during_sampling <- (EHMC_args_as_Rcpp_List$tau_us / EHMC_args_as_Rcpp_List$eps_us)
                ## n_grad_evals_sampling_us <-  L_us_during_sampling  * n_iter * n_chains_sampling
                ## nuisance gradient evaluations (partitioned path): expected executed steps at tau_us / eps_us + 1
                ## per iteration:
                L_us_expected_steps_sampling <-  fn_expected_leapfrog_steps_sampling(
                    tau =
                         EHMC_args_as_Rcpp_List$tau_us,
                    eps =
                        EHMC_args_as_Rcpp_List$eps_us,
                    randomize_tau_sampling =
                        randomize_tau_sampling_used)
                n_grad_evals_sampling_us <-  (L_us_expected_steps_sampling + 1) * n_iter * n_chains_sampling
                # Min_ess_per_grad_us_samp <-  Min_ESS_main / n_grad_evals_sampling_us
                Min_ess_per_grad_us_samp <-  Min_ESS_parameters_of_interest / n_grad_evals_sampling_us
             }, silent = TRUE)
             try({ 
                    if (partitioned_HMC == TRUE) { ## i.e. if nuisance are sampledseperately 
                      if (Model_type == "Stan") {
                        weight_nuisance_grad <- 1.0
                        weight_main_grad <- 1.0 
                      } else { 
                        weight_nuisance_grad <- 0.3333333
                        weight_main_grad <- 0.6666667 ## main grad takes ~ 2x as long to compute as nuisance grad 
                      }
                        Min_ess_per_grad_samp_weighted <- (weight_nuisance_grad * Min_ess_per_grad_us_samp + weight_main_grad * Min_ess_per_grad_main_samp) /
                                                          (weight_nuisance_grad + weight_main_grad)
                    } else if (partitioned_HMC == FALSE) {  # if not partitioned, grad isnt seperate and "main" grad = "all" grad so use weight_main_grad only !!
                        weight_nuisance_grad <- 0.00
                        weight_main_grad <- 1.00
                        Min_ess_per_grad_samp_weighted <- (weight_nuisance_grad * Min_ess_per_grad_us_samp + weight_main_grad * Min_ess_per_grad_main_samp) / 
                                                          (weight_nuisance_grad + weight_main_grad)
                    }
                    
                message(((paste( "Min ESS / grad [samp., weighted] (parameters block, main only) = ",
                                 signif(1000 *  Min_ess_per_grad_samp_weighted, 3)))))
             }, silent = TRUE)
             try({
                message(((paste("Min ESS(theta^2) / grad [samp.] (parameters block, main only) = ",
                                signif(1000 *  Min_ess_sd_per_grad_main_samp, 3)))))
             }, silent = TRUE)
             try({ 
                grad_evals_per_sec <- ESS_per_sec_samp / Min_ess_per_grad_samp_weighted
                message(((paste( "Grad evals / sec [samp.] (parameters block, main only) = ",
                                 signif(grad_evals_per_sec, 3)))))
             }, silent = TRUE)
             ##
             try({ 
                    sampling_time_to_Min_ESS <- time_sampling
                    # sampling_time_to_100_ESS <- (100 / Min_ESS_main) * sampling_time_to_Min_ESS
                    sampling_time_to_100_ESS <- (100 / Min_ESS_parameters_of_interest) * sampling_time_to_Min_ESS
                    # sampling_time_to_1000_ESS <- (1000 / Min_ESS_main) * sampling_time_to_Min_ESS
                    sampling_time_to_1000_ESS <- (1000 / Min_ESS_parameters_of_interest) * sampling_time_to_Min_ESS
                    # sampling_time_to_10000_ESS <- (10000 / Min_ESS_main) * sampling_time_to_Min_ESS
                    sampling_time_to_10000_ESS <- (10000 / Min_ESS_parameters_of_interest) * sampling_time_to_Min_ESS
                    
                    ## w/o summary time
                    total_time_to_100_ESS_wo_summaries <-   time_burnin + sampling_time_to_100_ESS
                    total_time_to_1000_ESS_wo_summaries <-  time_burnin + sampling_time_to_1000_ESS
                    total_time_to_10000_ESS_wo_summaries <- time_burnin + sampling_time_to_10000_ESS
                    
                    ## w/ summary time (note: assuming that time_summaries scales linearly w/ 
                    # the min ESS required (i.e. n_iter and/or n_chains_sampling) Might be over-estimate)
                    summary_time_to_Min_ESS <- time_summaries
                    # summary_time_to_100_ESS <- (100 / Min_ESS_main) * summary_time_to_Min_ESS
                    summary_time_to_100_ESS <- (100 / Min_ESS_parameters_of_interest) * summary_time_to_Min_ESS
                    # summary_time_to_1000_ESS <- (1000 / Min_ESS_main) * summary_time_to_Min_ESS
                    summary_time_to_1000_ESS <- (1000 / Min_ESS_parameters_of_interest) * summary_time_to_Min_ESS
                    # summary_time_to_10000_ESS <- (10000 / Min_ESS_main) * summary_time_to_Min_ESS
                    summary_time_to_10000_ESS <- (10000 / Min_ESS_parameters_of_interest) * summary_time_to_Min_ESS
                    
                    total_time_to_100_ESS_with_summaries <-   time_burnin + sampling_time_to_100_ESS   + summary_time_to_100_ESS
                    total_time_to_1000_ESS_with_summaries <-  time_burnin + sampling_time_to_1000_ESS  + summary_time_to_1000_ESS
                    total_time_to_10000_ESS_with_summaries <- time_burnin + sampling_time_to_10000_ESS + summary_time_to_10000_ESS
             })
             ##
             if (n_divs > 0) { 
                warning("divergences detected!")
                try({ 
                  message(print(paste("Number of divergences = ", n_divs)))
                  message(print(paste("% divergences = ", pct_divs)))
                })
             } else { 
                message("No divergences detected!")
             }
             ##
             ## ---------  Make R lists to output  --------------------------------------
             ##
             ## list to store summary tibbles / DF's
             summary_tibbles <- list( summary_tibble_main_params = summary_tibble_main_params,
                                      summary_tibble_transformed_parameters = summary_tibble_transformed_parameters,
                                      summary_tibble_generated_quantities = summary_tibble_generated_quantities)
             ##
             ## list to store traces (as 3D arrays)
             ##
             traces_as_arrays <- list(draws_array = draws_array,
                                       trace_params_main = trace_params_main_reshaped,
                                       trace_transformed_params = trace_tp_reshaped,
                                       trace_generated_quantities = trace_gq_reshaped)
             ##
             ## list to store traces (as tibbles/DF's)
             ##
             traces_as_tibbles <- list( trace_params_main_tibble = trace_params_main_tibble,
                                        trace_transformed_params_tibble = trace_transformed_params_tibble,
                                        trace_generated_quantities_tibble = trace_generated_quantities_tibble)
             ##
             HMC_info <- list(  tau_main = EHMC_args_as_Rcpp_List$tau_main,
                                tau_jitter_sampling_type = if (is.null(model_results$tau_jitter_sampling_type))
                                                               "uniform" else model_results$tau_jitter_sampling_type,
                                eps_main = EHMC_args_as_Rcpp_List$eps_main,
                                tau_us = EHMC_args_as_Rcpp_List$tau_us,
                                eps_us = EHMC_args_as_Rcpp_List$eps_us,
                                n_chains_sampling = n_chains_sampling,
                                n_chains_burnin = n_chains_burnin,
                                n_iter = n_iter,
                                n_burnin = n_burnin,
                                LR_main = LR_main,
                                LR_us = LR_us,
                                adapt_delta = adapt_delta,
                                metric_type_main = metric_type_main,
                                metric_shape_main = metric_shape_main,
                                metric_type_nuisance = metric_type_nuisance,
                                metric_shape_nuisance = metric_shape_nuisance,
                                diffusion_HMC = diffusion_HMC,
                                diffusion_HMC_integrator = if (is.null(EHMC_args_as_Rcpp_List$diffusion_HMC_integrator)) {
                                  "kick_flow_kick"
                                } else {
                                  EHMC_args_as_Rcpp_List$diffusion_HMC_integrator
                                },
                                partitioned_HMC = partitioned_HMC,
                                n_superchains = n_superchains,
                                nested_rhat_grouping = nested_rhat_grouping,
                                burnin_schedule = model_results$burnin_schedule,
                                ## pooled metric estimator settings as the sampler reported them (NULL for a run made
                                ## before they existed):
                                metric_estimator = model_results$metric_estimator,
                                metric_pooled_window_resets = model_results$metric_pooled_window_resets,
                                metric_pooled_window_reset_iterations =
                                    model_results$metric_pooled_window_reset_iterations,
                                metric_pooled_offdiagonal_shrinkage =
                                    model_results$metric_pooled_offdiagonal_shrinkage,
                                interval_width_main = interval_width_main,
                                interval_width_nuisance = interval_width_nuisance,
                                force_autodiff = force_autodiff,
                                force_PartialLog = force_PartialLog,
                                multi_attempts = multi_attempts,
                                ##
                                # test_perm = model_results$test_perm)
                                test_perm = model_results$test_perm,
                                ## the rule that set test_perm (NULL for a run made before the option existed):
                                test_order_rule_for_reorder_cols_MVP =
                                      model_results$test_order_rule_for_reorder_cols_MVP,
                                ## the number-of-chunks multiplier of every PartialLog (log-scale) evaluation
                                ## (NULL for a run made before the option existed):
                                n_chunks_multiplier_for_PartialLog_log_scale_evaluation =
                                      # model_results$n_chunks_multiplier_for_PartialLog_log_scale_evaluation)
                                      model_results$n_chunks_multiplier_for_PartialLog_log_scale_evaluation,
                                ## the parameter families of the traces and summaries re-indexed from the fitted
                                ## into the ORIGINAL test order, and those left in the fitted test order (the
                                ## sampler's coordinates); both empty when the fit used the original order:
                                parameter_families_re_indexed_into_original_test_order =
                                      parameter_families_re_indexed_into_original_test_order,
                                parameter_families_left_in_fitted_test_order =
                                      parameter_families_left_in_fitted_test_order)
              ##
              ## ---- the smallest bulk ESS, tail ESS and ESS of the centred squared draws (ESS(theta^2), n_eff_sd)
              ##      over the generated quantities (e.g. the sensitivities, specificities and prevalences of a latent
              ##      class model), from their per-quantity values (NicoStan's C++ diagnostics); quantities with an
              ##      undefined ESS (draws that never change) are left out and counted:
              ##
              Min_ESS_gq <-  NA_real_
              Min_ESS_tail_gq <-  NA_real_
              Min_ESS_sd_gq <-  NA_real_
              n_gq_with_an_undefined_ESS_left_out <-  NA_real_
              try({
                    if (!is.null(summary_tibble_generated_quantities) &&
                        nrow(summary_tibble_generated_quantities) > 0) {
                          gq_ESS_defined <-  is.finite(summary_tibble_generated_quantities$n_eff) &
                                            is.finite(summary_tibble_generated_quantities$n_eff_tail) &
                                            is.finite(summary_tibble_generated_quantities$n_eff_sd)
                          n_gq_with_an_undefined_ESS_left_out <-  sum(!gq_ESS_defined)
                          if (any(gq_ESS_defined)) {
                                Min_ESS_gq <-  min(summary_tibble_generated_quantities$n_eff[gq_ESS_defined])
                                Min_ESS_tail_gq <-
                                    min(summary_tibble_generated_quantities$n_eff_tail[gq_ESS_defined])
                                Min_ESS_sd_gq <-  min(summary_tibble_generated_quantities$n_eff_sd[gq_ESS_defined])
                          }
                    }
              }, silent = TRUE)
              ##
              ## ---- gradient evaluations of the burn-in (all burn-in chains): at each iteration the expected
              ##      executed leapfrog steps under the burn-in jitter, with the L in force at that iteration (the L
              ##      recorded at the iteration before it; 1 at the first), plus the pre-burn-in when it ran
              ##      (pre_burnin_L steps at each of its iterations, or its recorded L history when its trajectory
              ##      length was set in tau units):
              ##
              n_grad_evals_main_burnin <-  NA_real_
              n_grad_evals_pre_burnin <-  NA_real_
              try({
                    randomize_tau_burnin_used <-  !isFALSE(model_results$randomize_tau_burnin)
                    fn_expected_executed_leapfrog_steps_at_L <-  function(L) {

                          fn_expected_leapfrog_steps_sampling( tau = L,
                                                               eps = 1,
                                                               randomize_tau_sampling = randomize_tau_burnin_used)
                    }

                    fn_burnin_gradient_evaluations_of_L_history <-  function(L_recorded) {

                          L_recorded <-  as.numeric(L_recorded)
                          if (length(L_recorded) == 0 || anyNA(L_recorded)) return(NA_real_)
                          L_in_force <-  pmax(1, c(1, L_recorded[-length(L_recorded)]))
                          return(n_chains_burnin * sum(unlist(sapply(X = L_in_force, FUN = fn_expected_executed_leapfrog_steps_at_L))))
                    }

                    n_grad_evals_main_burnin <-  fn_burnin_gradient_evaluations_of_L_history(
                                                      burnin_object$L_main_during_burnin_vec)
                    n_grad_evals_pre_burnin <-  if (!isTRUE(model_results$pre_burnin_n_iter_run > 0)) {
                          0
                    } else if (is.numeric(model_results$pre_burnin_L) && length(model_results$pre_burnin_L) == 1) {
                          n_chains_burnin * model_results$pre_burnin_n_iter_run *
                                fn_expected_executed_leapfrog_steps_at_L(model_results$pre_burnin_L)
                    } else {
                          fn_burnin_gradient_evaluations_of_L_history(
                                model_results$pre_burnin_L_main_during_burnin_vec)
                    }
              }, silent = TRUE)
              ## (+ the gradient evaluations of the Hessian main metric's updates, metric_type_main = "Hessian";
              ##  0 otherwise)
              n_grad_evals_Hessian_metric_burnin <-  if (is.numeric(burnin_object$n_grad_evals_Hessian_metric)) {
                    burnin_object$n_grad_evals_Hessian_metric
              } else 0
              ## (+ the gradient evaluations of the eps calibration on the sampling chains, between the burn-in and
              ##  the sampling (R_fn_calibrate_eps_on_sampling_chains_to_adapt_delta.R): each block is n_iter
              ##  iterations of every sampling chain at the block's eps, counted as the sampling's are; 0 without
              ##  the calibration)
              n_grad_evals_eps_calibration_on_sampling_chains <-  0
              eps_calibration_on_sampling_chains <-  model_results$eps_calibration_on_sampling_chains
              if (!is.null(eps_calibration_on_sampling_chains)) {
                    n_grad_evals_eps_calibration_on_sampling_chains <-  NA_real_
                    try({
                          blocks <-  eps_calibration_on_sampling_chains$blocks
                          n_grad_evals_of_blocks <-  rep(x = NA_real_, times = nrow(blocks))
                          for (block_row in seq_len(nrow(blocks))) {
                                L_main_expected_steps_of_block <-  fn_expected_leapfrog_steps_sampling(
                                      tau = eps_calibration_on_sampling_chains$tau_main,
                                      eps = blocks$eps_main[block_row],
                                      randomize_tau_sampling = randomize_tau_sampling_used)
                                n_grad_evals_of_blocks[block_row] <-
                                      ((L_main_expected_steps_of_block + endpoint_evaluations_per_iteration) *
                                       blocks$n_iter[block_row] + start_of_call_evaluations_per_chain) *
                                      blocks$n_chains[block_row]
                          }
                          n_grad_evals_eps_calibration_on_sampling_chains <-  sum(n_grad_evals_of_blocks)
                    }, silent = TRUE)
              }
              # n_grad_evals_burnin <- n_grad_evals_main_burnin + n_grad_evals_pre_burnin
              # n_grad_evals_burnin <-  n_grad_evals_main_burnin + n_grad_evals_pre_burnin +
              #                        n_grad_evals_Hessian_metric_burnin
              n_grad_evals_burnin <-  n_grad_evals_main_burnin + n_grad_evals_pre_burnin +
                                     n_grad_evals_Hessian_metric_burnin +
                                     n_grad_evals_eps_calibration_on_sampling_chains
              ##
              ## ---- ESS per sampling gradient evaluation (all sampling chains) for each ESS type:
              ##
              n_grad_evals_sampling <-  if (exists("n_grad_evals_sampling_main", inherits = FALSE)) {
                    n_grad_evals_sampling_main
              } else NA_real_
              if (!exists("Min_ess_per_grad_main_samp", inherits = FALSE)) Min_ess_per_grad_main_samp <-  NA_real_
              fn_ESS_per_sampling_gradient <-  function(ESS) {

                    if (is.null(ESS)) NA_real_ else ESS / n_grad_evals_sampling
              }

              Min_ess_tail_per_grad_main_samp <-  fn_ESS_per_sampling_gradient(Min_ESS_tail_main)
              Min_ess_per_grad_gq_samp <-  fn_ESS_per_sampling_gradient(Min_ESS_gq)
              Min_ess_tail_per_grad_gq_samp <-  fn_ESS_per_sampling_gradient(Min_ESS_tail_gq)
              Min_ess_sd_per_grad_gq_samp <-  fn_ESS_per_sampling_gradient(Min_ESS_sd_gq)
              try({
                    message(paste0("Min ESS (bulk / tail / theta^2) over the generated quantities = ",
                                   round(Min_ESS_gq), " / ", round(Min_ESS_tail_gq), " / ", round(Min_ESS_sd_gq),
                                   "; per 1,000 sampling gradients = ",
                                   signif(1000 * Min_ess_per_grad_gq_samp, 3), " / ",
                                   signif(1000 * Min_ess_tail_per_grad_gq_samp, 3), " / ",
                                   signif(1000 * Min_ess_sd_per_grad_gq_samp, 3)))
                    message(paste0("Gradient evaluations: burn-in ", round(n_grad_evals_burnin), " (pre-burn-in ",
                                   round(n_grad_evals_pre_burnin), "), sampling ", round(n_grad_evals_sampling)))
              }, silent = TRUE)
              ##
              ## list to store efficiency information
              ##
              efficiency_info <- list(              n_iter = n_iter,
                                                    bulk_local_tuner = model_results$bulk_local_tuner,
                                                    bulk_local_tuner_metadata =
                                                          model_results$bulk_local_tuner_metadata,
                                                    ##
                                                    Max_rhat_main = Max_rhat_main,
                                                    Max_nested_rhat_main = Max_nested_rhat_main,
                                                    ##
                                                    Min_ESS_main = Min_ESS_main, 
                                                    ## the primary min ESS (over the parameters of interest; every
                                                    ## ESS rate and time to a target ESS uses it) and the tertiary one
                                                    ## (joint: every main parameter and the tracked nuisance
                                                    ## parameters; NA when none are tracked):
                                                    Min_ESS_parameters_of_interest = Min_ESS_parameters_of_interest,
                                                    Min_ESS_tail_parameters_of_interest =
                                                          Min_ESS_tail_parameters_of_interest,
                                                    Min_ESS_sd_parameters_of_interest =
                                                          Min_ESS_sd_parameters_of_interest,
                                                    parameters_of_interest = parameters_of_interest,
                                                    parameter_families_of_interest_for_min_ESS =
                                                          parameter_families_of_interest_for_min_ESS,
                                                    Min_ESS_joint = Min_ESS_joint,
                                                    Min_ESS_tail_joint = Min_ESS_tail_joint,
                                                    Min_ESS_sd_joint = Min_ESS_sd_joint,
                                                    tau_adaptation_block =
                                                          model_results$burnin_object$tau_adaptation_block,
                                                    ESS_per_sec_samp = ESS_per_sec_samp, 
                                                    ESS_per_sec_total = ESS_per_sec_total,
                                                    ## the posterior SD's ESS (n_eff_sd) and its rates, alongside the
                                                    ## bulk ones above:
                                                    Min_ESS_sd_main = Min_ESS_sd_main,
                                                    ESS_sd_per_sec_samp = ESS_sd_per_sec_samp,
                                                    ESS_sd_per_sec_total = ESS_sd_per_sec_total,
                                                    Min_ess_sd_per_grad_main_samp = Min_ess_sd_per_grad_main_samp,
                                                    ##
                                                    time_burnin = time_burnin, 
                                                    time_sampling = time_sampling, 
                                                    time_summaries = time_summaries,
                                                    time_total_wo_summaries = time_total_wo_summaries, 
                                                    time_total = time_total, 
                                                    ##
                                                    ## End-of-iteration adaptation settings; NULL for older burn-in
                                                    ## objects.
                                                    L_main_during_burnin_vec = burnin_object$L_main_during_burnin_vec,
                                                    L_us_during_burnin_vec = burnin_object$L_us_during_burnin_vec,
                                                    tau_main_during_burnin_vec =
                                                        burnin_object$tau_main_during_burnin_vec,
                                                    eps_main_during_burnin_vec =
                                                        burnin_object$eps_main_during_burnin_vec,
                                                    tau_us_during_burnin_vec = burnin_object$tau_us_during_burnin_vec,
                                                    eps_us_during_burnin_vec = burnin_object$eps_us_during_burnin_vec,
                                                    ChEES_criterion_ema_vec = burnin_object$ChEES_criterion_ema_vec,
                                                    ChEES_per_tau_gradient_vec =
                                                        burnin_object$ChEES_per_tau_gradient_vec,
                                                    tau_adaptation_version = burnin_object$tau_adaptation_version,
                                                    tau_adaptation_iteration_vec =
                                                        burnin_object$tau_adaptation_iteration_vec,
                                                    L_main_during_burnin = L_main_during_burnin,
                                                    L_main_during_sampling = L_main_during_sampling,
                                                    L_us_during_burnin = L_us_during_burnin,
                                                    L_us_during_sampling = L_us_during_sampling,
                                                    ##
                                                    Min_ess_per_grad_samp_weighted = Min_ess_per_grad_samp_weighted,
                                                    grad_evals_per_sec = grad_evals_per_sec,
                                                    ##
                                                    sampling_time_to_Min_ESS = sampling_time_to_Min_ESS,
                                                    sampling_time_to_100_ESS = sampling_time_to_100_ESS,
                                                    sampling_time_to_1000_ESS = sampling_time_to_1000_ESS,
                                                    sampling_time_to_10000_ESS = sampling_time_to_10000_ESS,
                                                    ##
                                                    total_time_to_100_ESS_wo_summaries = total_time_to_100_ESS_wo_summaries,
                                                    total_time_to_1000_ESS_wo_summaries = total_time_to_1000_ESS_wo_summaries,
                                                    total_time_to_10000_ESS_wo_summaries = total_time_to_10000_ESS_wo_summaries,
                                                    ##
                                                    total_time_to_100_ESS_with_summaries = total_time_to_100_ESS_with_summaries,
                                                    total_time_to_1000_ESS_with_summaries = total_time_to_1000_ESS_with_summaries,
                                                    total_time_to_10000_ESS_with_summaries =
                                                          total_time_to_10000_ESS_with_summaries,
                                                    ##
                                                    ## ---- ESS types per sampling gradient; gradient evaluations:
    ##
                                                    Min_ESS_tail_main = Min_ESS_tail_main,
                                                    Min_ess_per_grad_main_samp = Min_ess_per_grad_main_samp,
                                                    Min_ess_tail_per_grad_main_samp = Min_ess_tail_per_grad_main_samp,
                                                    Min_ESS_gq = Min_ESS_gq,
                                                    Min_ESS_tail_gq = Min_ESS_tail_gq,
                                                    Min_ESS_sd_gq = Min_ESS_sd_gq,
                                                    n_gq_with_an_undefined_ESS_left_out =
                                                          n_gq_with_an_undefined_ESS_left_out,
                                                    Min_ess_per_grad_gq_samp = Min_ess_per_grad_gq_samp,
                                                    Min_ess_tail_per_grad_gq_samp = Min_ess_tail_per_grad_gq_samp,
                                                    Min_ess_sd_per_grad_gq_samp = Min_ess_sd_per_grad_gq_samp,
                                                    n_grad_evals_sampling = n_grad_evals_sampling,
                                                    n_grad_evals_main_burnin = n_grad_evals_main_burnin,
                                                    n_grad_evals_pre_burnin = n_grad_evals_pre_burnin,
                                                    n_grad_evals_Hessian_metric_burnin =
                                                          n_grad_evals_Hessian_metric_burnin,
                                                    n_grad_evals_eps_calibration_on_sampling_chains =
                                                          n_grad_evals_eps_calibration_on_sampling_chains,
                                                    n_grad_evals_burnin = n_grad_evals_burnin)
              ##
              ## Final lists to output
              ##
              if (save_log_lik_trace == FALSE) log_lik_trace <- NULL
              ##
              if (save_nuisance_trace == TRUE) { 
                
                    ## ---- the CONSTRAINED nuisance draws (first n_nuisance_names rows of the
                    ## reconstructed output), only if requested:
                    if (n_nuisance_names > 0 && exists("all_param_outs_trace") && !is.null(all_param_outs_trace)) {
                      nuisance_trace <- array(dim = c(n_nuisance_names, n_iter, n_chains_sampling))
                      ##
                      for (kk in 1:n_chains_sampling) {
                        nuisance_trace[1:n_nuisance_names, 1:n_iter, kk] <- all_param_outs_trace[[kk]][1:n_nuisance_names, 1:n_iter]
                      }
                    } else if (!is.null(nuisance_trace) && is.list(nuisance_trace) && length(nuisance_trace) > 0 &&
                               NROW(nuisance_trace[[1]]) > 0) {
                      ## (the nuisance blocks held by NicoStan (nico_reduce_sum) are not in the model's
                      ##  constrained output; they are unconstrained, so NicoStan's own nuisance draws are their
                      ##  values: the blocks in the order of nuisance_params, each in Stan's order of its values)
                      nuisance_draws_of_each_chain <-  nuisance_trace
                      n_values <-  NROW(nuisance_draws_of_each_chain[[1]])
                      n_iter_kept <-  NCOL(nuisance_draws_of_each_chain[[1]])
                      nuisance_trace <-  array(dim = c(n_values, n_iter_kept, length(nuisance_draws_of_each_chain)))
                      for (kk in seq_along(nuisance_draws_of_each_chain)) {
                        nuisance_trace[, , kk] <-  as.matrix(nuisance_draws_of_each_chain[[kk]])
                      }
                      ## (a constrained block (e.g. matrix<lower=-7.5, upper=2.5> C_raw) is held on its unconstrained
                      ##  scale: its draws are put back on its own, constrained scale with Stan's own transforms, as
                      ##  Stan returns them; its rows: the blocks one after the other, each block's size worked out from
                      ##  the data)
                      nuisance_blocks_of_the_model <-  model_results$init_object$nuisance_blocks_held_by_NicoStan
                      if (!is.null(nuisance_blocks_of_the_model$constraint) &&
                          any(nuisance_blocks_of_the_model$constraint != "")) {
                        nuisance_trace <-  fn_nuisance_draws_on_the_constrained_scale(
                                                 nuisance_trace                    = nuisance_trace,
                                                 nuisance_blocks_held_by_NicoStan  = nuisance_blocks_of_the_model,
                                                 Stan_data_list                    =
                                                       model_results$init_object$Stan_data_list)
                      }
                    } else {
                      nuisance_trace <- NULL
                    }
                    
              } else {
                nuisance_trace <- NULL
              }
              ##
              traces <- list(traces_as_arrays = traces_as_arrays,
                             traces_as_tibbles = traces_as_tibbles,
                             log_lik_trace = log_lik_trace,
                             nuisance_trace = nuisance_trace)
              ##
              divergences <- list( n_divs = n_divs, 
                                   pct_divs = pct_divs)
              ##
              summaries <- list(summary_tibbles = summary_tibbles,
                                divergences = divergences,
                                efficiency_info = efficiency_info, 
                                HMC_info = HMC_info)
              ##
              output_list <- list(  summaries = summaries, ### summary info (incl. efficiency info + divergences)
                                    adaptation = model_results[c("burnin_algorithm", "trajectory_adaptation_version",
                                                                 "trajectory_criterion", "trajectory_coordinates",
                                                                 "trajectory_parameter_block",
                                                                 "tau_adaptation_enabled",
                                                                 "randomize_tau_burnin", "randomize_tau_sampling",
                                                                 "bulk_local_tuner", "bulk_local_tuner_metadata")],
                                    traces = traces      ### trace arrays + trace tibbles
                                    ## all_param_outs_trace = all_param_outs_trace
              )
              
              # ### store output (optional)
              # if (store_outputs == TRUE) {
              #   if (is.null(store_outputs_dir)) { 
              #     store_outputs_dir <- getwd() # store in users wd if no dir specified
              #   }
              #   saveRDS(object = output_list, file = paste("BayesMVP_seed_", seed, 
              #                                              "Model_type_", Model_type, 
              #                                              "N_", N, 
              #                                              ))
              #   
              # }
                                                    
              
            ### output 
            return(output_list)
      
        }, finally = {
              options(mc.cores = previous_mc_cores)
              if (is.na(previous_OMP_NUM_THREADS)) Sys.unsetenv("OMP_NUM_THREADS") else
              Sys.setenv(OMP_NUM_THREADS = previous_OMP_NUM_THREADS)
              if (is.na(previous_RcppParallel_num_threads)) {
                    RcppParallel::setThreadOptions(numThreads = "auto")
              } else {
                    RcppParallel::setThreadOptions(numThreads = as.numeric(previous_RcppParallel_num_threads))
              }
        })
}



# Call it with the data:
# summary_table <- create_stan_summary(trace_vector, pars_names_wo_nuisance)
























