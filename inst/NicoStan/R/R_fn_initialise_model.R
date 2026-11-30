

# 
# json$n_thr_per_ord_test
# json$n_cat_per_ord_test
# json$n_ordinal_tests
# 
# 


## R_fn_initialise_model.R               
                       
                       
#' initialise_model
#' @export
initialise_model <- function( Model_type,
                              ##
                              stream = NULL,
                              ##
                              sample_nuisance,
                              n_nuisance_override = NULL,
                              nuisance_params = NULL,
                              names_of_the_nuisance_blocks_of_a_regular_library = NULL,
                              ##
                              model_args_list = NULL, # For internal/hard-coded models 
                              ##
                              Stan_data_list, ## for user-supplied Stan models
                              ##
                              ## (the number of units the chunks cut: reduce_sum's sliced terms, the N given to
                              ##  auto-chunking; NicoStan reads no variable of the data by name, so it is given here)
                              N = NULL,
                              ##
                              compile = TRUE,
                              force_recompile = FALSE,
                              ##
                              cmdstanr_model_fit_obj = NULL,
                              ##
                              Stan_model_file_path,
                              Stan_cpp_user_header = NULL,
                              Stan_cpp_flags = NULL,
                              stanc_args = NULL,
                              make_args = NULL,
                              auto_chunking = FALSE,
                              ##
                              Stan_model_math_functions = "Stan_math",
                              BayesMVP_AVX_headers_folder = NULL
) {
  
        if (!Model_type %in% .nicostan_model_types) {
            stop("This model provider supports: ", paste(.nicostan_model_types, collapse = ", "), ".")
        }
        ##
        ## Generate stream ID if not provided
        ##
        if (is.null(stream)) {
          stream <- sample.int(1e6, 1)  # Random ID to avoid collisions
        }
        ##
        hard_coded_models_vec <- c("LC_MVP", 
                                   "MVP",
                                   "latent_trait",
                                   "LC_MVOP",
                                   "CLC_MVOP",
                                   "CLC-MVOP",
                                   "MVOP")
        ##
        models_vec <- c("Stan", hard_coded_models_vec)
        ##
        if (!(Model_type %in% models_vec)) { 
          stop("Model_type must be set and be one of the following: 'Stan', 'LC_MVP', 'MVP', 'latent_trait', 'LC_MVOP', 'CLC_MVOP', 'CLC-MVOP', 'MVOP'")
        }
        ##
        y <- model_args_list$y
        if (Model_type  %in% hard_coded_models_vec) {
          if (is.null(y)) { 
            stop("input data y (inside 'model_args_list') is needed if using a built-in/hard-coded model
                 (i.e. for Model_type = 'LC_MVP', 'MVP', 'latent_trait', 'LC_MVOP', 'CLC_MVOP', 'CLC-MVOP', 'MVOP')")
          }
          N <- model_args_list$N
          if (is.null(N)) { 
            warning("N not inputted into 'model_args_list' - assuming N is the number of rows of the data (y)")
            N <- nrow(y)
            # print(paste("N = ", N))
          }
        }
        
        if (Model_type != "Stan") {
          if ((is.null(model_args_list$X))) { 
            warning("Assuming intercept-only model - supply X for a model with covariates")
          }
        }
        
        if (Model_type == "Stan") {
          
                if (is.null(Stan_model_file_path)) { 
                  stop("Stan_model_file_path must be supplied if Model_type is 'Stan'")
                }
                if (is.null(Stan_data_list)) { 
                  stop("Stan_data_list must be supplied if Model_type is 'Stan'")
                }
                Stan_model_name <- NULL ## not needed for external Stan models
                ##
                ## ---- cholesky_factor_corr_LDL (NicoStan's own type, R_fn_cholesky_factor_corr_LDL.R): each
                ##      declaration written out in Stan code before stanc reads the model, with the C++ of
                ##      nico_cholesky_corr_LDL() in the user header; a model with none is left as it is:
                ##
                outs_LDL <-  R_fn_cholesky_factor_corr_LDL_of_Stan_model(
                                   Stan_model_file_path  = Stan_model_file_path,
                                   Stan_cpp_user_header  = Stan_cpp_user_header,
                                   stanc_args            = stanc_args,
                                                                         header_of_nico_cholesky_corr_LDL = NULL,
                                   path_of_the_copy = sub("\\.stan$", "_LDL.stan", Stan_model_file_path))
                Stan_model_file_path <-  outs_LDL$Stan_model_file_path
                Stan_cpp_user_header <-  outs_LDL$Stan_cpp_user_header
                stanc_args <-  outs_LDL$stanc_args

        } else {
          
               ##
               ## ---- Get "Stan_model_name" for internal/hard-coded models:
               ##
               if (Model_type == "LC_MVP") { 
                   Stan_model_name <- "LC_MVP_bin_cpp_skeleton.stan"
               } else if (Model_type == "MVP") { 
                   Stan_model_name <- "MVP_bin_cpp_skeleton.stan"
               } else if (Model_type == "latent_trait") { 
                   Stan_model_name <- "latent_trait_bin_cpp_skeleton_10.stan"
               } else if (Model_type == "LC_MVOP") {
                   Stan_model_name <- "LC_MVOP_cpp_skeleton.stan"
               } else if (Model_type %in% c("CLC_MVOP", "CLC-MVOP")) {
                   Stan_model_name <- "CLC_MVOP_cpp_skeleton.stan"
               } else if (Model_type == "MVOP") {
                   Stan_model_name <- "MVOP_cpp_skeleton.stan"
               }
          
        }
        ##
        ## ---- Process internal models:
        ##
        if (Model_type != "Stan") {
                ##
                ## ---- Get final "model_args_list" and "Model_args_as_Rcpp_List" for internal/hard-coded models:
                ##
                outs <- init_hard_coded_model( Model_type = Model_type,
                                               model_args_list = model_args_list)
                ##
                model_args_list <- outs$model_args_list
                Model_args_as_Rcpp_List = outs$Model_args_as_Rcpp_List
                ##
                ## ---- Get "Stan_data_list" for internal/hard-coded models:
                ##
                Stan_data_list <- make_Stan_data_list_for_internal_models( Model_type = Model_type,
                                                                           model_args_list = model_args_list)
        }
        ##
        ## ---- nico_reduce_sum (nuisance_params = c("z", ...), the names of the model's nuisance blocks):
##
        ##      NicoStan writes the version of the Stan model whose nuisance blocks it holds inside the chunks of
        ##      its reduce_sum (R_fn_write_nico_reduce_sum_version_of_Stan_model.R), and its user header; the
        ##      version is compiled against NicoStan's private runtime with the chunk-local bookkeeping and the
        ##      nuisance block (options NicoStan.reduce_sum_lean_slicing and NicoStan.reduce_sum_nuisance_block,
        ##      set here for the session), and the size of its nuisance block is worked out from the data (or
        ##      given with n_nuisance_override). The AVX writer below, when asked for, then works on this version:
        ##
        ## (the writer's record of the nuisance blocks held by NicoStan, which gives their initial values their
        ##  order; NULL when there are none)
        nuisance_blocks_held_by_NicoStan <-  NULL
        if (Model_type == "Stan" && is.character(nuisance_params) && length(nuisance_params) == 0 &&
            is.null(names_of_the_nuisance_blocks_of_a_regular_library)) {
              names_of_the_nuisance_blocks_of_a_regular_library <-  character(0)
        }
        ##
        ## ---- Auto-chunking on, no reduce_sum or map_rect: every other parameter block of more than 48 values is held in the chunks too
        ##
        ## (a parameter block of more than 48 values that is not a named nuisance block is held by NicoStan inside the
        ##  chunks of the gradient, exactly as a nuisance block is, but the sampler samples it as a main parameter, by
        ##  normal HMC, never by the nuisance block's diffusion: these blocks are declared second, after the named
        ##  nuisance blocks, and the gradient's held prefix is the two together. 48 is min(48, chunk_size - 1) at its
        ##  largest: N_chunks, so chunk_size, is not known at the build, and a block of 48 values or fewer is a fixed
        ##  small container anyway; so it is the block's own number of values, never N or one length. Each block's
        ##  number of values: the product of its declared dimensions, worked out from Stan_data_list)
        names_of_the_blocks_held_in_the_chunks_and_sampled_as_main <-  character(0)
        if (Model_type == "Stan" && isTRUE(auto_chunking) && is.list(Stan_data_list) &&
            !R_fn_Stan_model_calls_reduce_sum_or_map_rect(Stan_model_file_path  = Stan_model_file_path,
                                                          stanc_args            = stanc_args)) {
              ## (only the names and sizes of the parameters block's declarations are read, never a statement's shape;
              ##  its // and /* */ comments are taken out first, and a dimension that is not an expression of the data,
              ##  e.g. rows(X), gives NA, so its block is not held)
              code_of_the_model <-  gsub("/\\*.*?\\*/", "",
                                         paste(sub("//.*$", "", readLines(Stan_model_file_path, warn = FALSE)),
                                               collapse = "\n"),
                                         perl = TRUE)
              code_of_the_parameters_block <-  regmatches(code_of_the_model,
                                                          regexec("(^|\n)\\s*parameters\\s*\\{([^}]*)\\}",
                                                                  code_of_the_model))[[1]][3]
              declarations <-  if (is.na(code_of_the_parameters_block)) character(0) else
                                     gsub("^\\s+|\\s+$", "", strsplit(code_of_the_parameters_block, ";", fixed = TRUE)[[1]])
              for (declaration in declarations[nchar(declarations) > 0]) {
                    name_of_the_block <-  sub("^.*?([A-Za-z_][A-Za-z0-9_]*)\\s*$", "\\1", declaration, perl = TRUE)
                    ## (its dimensions: every [ ... ] once the < ... > of its bounds is taken out)
                    declaration_without_its_bounds <-  gsub("<[^>]*>", "", declaration)
                    dimensions <-  unlist(strsplit(gsub("^\\[|\\]$", "",
                                                        regmatches(declaration_without_its_bounds,
                                                                   gregexpr("\\[[^]]*\\]",
                                                                            declaration_without_its_bounds))[[1]]),
                                                   ",", fixed = TRUE))
                    number_of_values <-  1
                    for (dimension in dimensions) {
                          value_of_the_dimension <-  tryCatch(as.numeric(eval(parse(text = dimension),
                                                                              envir = Stan_data_list)),
                                                              error = function(e) NA_real_)
                          number_of_values <-  number_of_values * value_of_the_dimension
                    }
                    if (isTRUE(number_of_values > 48) && !(name_of_the_block %in% nuisance_params)) {
                          names_of_the_blocks_held_in_the_chunks_and_sampled_as_main <-
                                c(names_of_the_blocks_held_in_the_chunks_and_sampled_as_main, name_of_the_block)
                    }
              }
              if (length(names_of_the_blocks_held_in_the_chunks_and_sampled_as_main) > 0 &&
                  !(is.character(nuisance_params) && length(nuisance_params) > 0)) {
                    Stan_model_file_path <-  R_fn_write_Stan_model_with_the_nuisance_blocks_declared_first(Stan_model_file_path  = Stan_model_file_path,
                                                                                                            nuisance_params       = names_of_the_blocks_held_in_the_chunks_and_sampled_as_main)
                    options(NicoStan.reduce_sum_lean_slicing = TRUE, NicoStan.reduce_sum_nuisance_block = TRUE)
              }
              if (length(names_of_the_blocks_held_in_the_chunks_and_sampled_as_main) > 0) {
                    message(colourise(paste0("auto-chunking on: the parameter blocks ",
                                             paste(names_of_the_blocks_held_in_the_chunks_and_sampled_as_main,
                                                   collapse = ", "),
                                             " (more than 48 values each) are held by NicoStan inside the chunks ",
                                             "and sampled as main parameters"),
                                      "cyan",
                                      bg = NULL))
              }
        }
        ##
        ## ---- No reduce_sum or map_rect: the nuisance blocks held by Stan, or by NicoStan when auto-chunking is on ------------------
        ##
        ## (nothing to chunk, so no nico_reduce_sum version: the nuisance blocks stay in the model's own parameters
        ##  block, declared first, as cmdstanr runs it. With auto-chunking on, they are held by NicoStan as its
        ##  nuisance block inside the chunks, the two options switching the build's nuisance mode on; the blocks
        ##  held in the chunks and sampled as main parameters come second, right after them)
        if (Model_type == "Stan" && is.character(nuisance_params) && length(nuisance_params) > 0 &&
            !R_fn_Stan_model_calls_reduce_sum_or_map_rect(Stan_model_file_path  = Stan_model_file_path,
                                                          stanc_args            = stanc_args)) {

              Stan_model_file_path <-  R_fn_write_Stan_model_with_the_nuisance_blocks_declared_first(
                                             Stan_model_file_path  = Stan_model_file_path,
                                             nuisance_params       = c(nuisance_params,
                                                                       names_of_the_blocks_held_in_the_chunks_and_sampled_as_main))
              names_of_the_nuisance_blocks_of_a_regular_library <-  nuisance_params
              sample_nuisance <-  TRUE
              if (isTRUE(auto_chunking)) {
                    options(NicoStan.reduce_sum_lean_slicing = TRUE, NicoStan.reduce_sum_nuisance_block = TRUE)
                    message(colourise(paste0("no reduce_sum or map_rect, auto-chunking on: the nuisance blocks ",
                                             paste(nuisance_params, collapse = ", "),
                                             " are held by NicoStan inside the chunks: ", Stan_model_file_path),
                                      "cyan",
                                      bg = NULL))
              } else {
                    message(colourise(paste0("no reduce_sum or map_rect: the nuisance blocks ",
                                             paste(nuisance_params, collapse = ", "),
                                             " are held by Stan, declared first, and sampled by NicoStan as its ",
                                             "nuisance block: ", Stan_model_file_path),
                                      "cyan",
                                      bg = NULL))
              }
              nuisance_params <-  NULL

        }
        ##
        ## ---- A built-in model's nuisance blocks, named (e.g. CLC_MVOP's c("u_raw", "C_unc_vec")): the first is the block its C++
        ##      holds chunk by chunk, the others are sampled with it as nuisance; get_model_info finds each by its name in the
        ##      skeleton's unconstrained names, as a regular library's
        ##
        if ((Model_type %in% hard_coded_models_vec) && is.character(nuisance_params) && length(nuisance_params) > 0) {
              names_of_the_nuisance_blocks_of_a_regular_library <-  nuisance_params
              sample_nuisance <-  TRUE
              nuisance_params <-  NULL
        }
        if (!is.null(nuisance_params) && (Model_type != "Stan" || !is.character(nuisance_params) ||
                                       length(nuisance_params) > 0)) {
              ##
              if (Model_type != "Stan") {
                    stop("nuisance_params is only for Model_type = \"Stan\".")
              }
              bridgestan_folder <-  R_fn_bundled_bridgestan_path()
              stanc_file_path <-  file.path(
                    bridgestan_folder,
                    "bin",
                    if (identical(x = .Platform$OS.type, y = "windows")) "stanc.exe" else "stanc")
              if (!file.exists(stanc_file_path)) {
                    stop(
                          "NicoStan bundled stanc compiler is missing: ",
                          stanc_file_path)
              }
              stanc_args_as_text <-  as.character(unlist(stanc_args, use.names = FALSE))
              stanc_include_paths_arguments <-  stanc_args_as_text[substr(stanc_args_as_text, 1, 15) == "--include-paths"]
              nico_reduce_sum_version <-  R_fn_write_nico_reduce_sum_version_of_Stan_model(
                                                   Stan_model_file_path           = Stan_model_file_path,
                                                   nuisance_params                = nuisance_params,
                                                   stanc_file_path                = stanc_file_path,
                                                   stanc_include_paths_arguments  = stanc_include_paths_arguments,
                                                   Stan_cpp_user_header           = Stan_cpp_user_header,
                                                                                           nuisance_block_terms = NULL,
                                                   nico_reduce_sum_Stan_model_file_path = fn_path_of_the_nico_reduce_sum_version_of_a_Stan_model(Stan_model_file_path))
              Stan_model_file_path <-  nico_reduce_sum_version$Stan_model_file_path
              Stan_cpp_user_header <-  nico_reduce_sum_version$Stan_cpp_user_header
              nuisance_blocks_held_by_NicoStan <-  nico_reduce_sum_version$nuisance_blocks
              options(NicoStan.reduce_sum_lean_slicing = TRUE, NicoStan.reduce_sum_nuisance_block = TRUE)
              ##
              ## (the size of the nuisance block: each block's number of terms times its values per term, both
              ##  Stan expressions of the data, worked out in R from Stan_data_list)
              # if (is.null(n_nuisance_override)) {
              #       n_nuisance_override <-  fn_size_of_the_nuisance_blocks_held_by_NicoStan_from_the_data(
              #                                     nuisance_blocks  = nico_reduce_sum_version$nuisance_blocks,
              #                                     Stan_data_list   = Stan_data_list)
              # }
              ## (a block whose size the writer could not write in terms of the data, e.g. a size from a flag set
              ##  in a loop of the transformed data: the size is read from the compiled model in get_model_info())
              size_read_from_the_compiled_model <-  isTRUE(any(
                    nico_reduce_sum_version$nuisance_blocks$size_read_from_the_compiled_model))
              if (is.null(n_nuisance_override) && !size_read_from_the_compiled_model) {
                    n_nuisance_override <-  fn_size_of_the_nuisance_blocks_held_by_NicoStan_from_the_data(
                                                  nuisance_blocks  = nico_reduce_sum_version$nuisance_blocks,
                                                  Stan_data_list   = Stan_data_list)
              }
              message(colourise(paste0("nico_reduce_sum: the nuisance blocks ", paste(nuisance_params,
                                                                                         collapse = ", "),
                                       " (", if (is.null(n_nuisance_override)) "their number of values read from "
                                       else n_nuisance_override,
                                       if (is.null(n_nuisance_override)) "the compiled model" else " values",
                                       ") are held by NicoStan inside the chunks: ", Stan_model_file_path),
                                "cyan",
                                bg = NULL))
              ##
        }
        ##
        ##
        ## ---- Write the requested AVX backend from NicoSIMD's nico_ functions:
        ##
        ##
        BayesMVP_AVX_version_of_Stan_model <-  NULL
        ##
        if (!identical(Stan_model_math_functions, "Stan_math")) {
              ##
              if (Model_type != "Stan") {
                    stop(paste0("Stan_model_math_functions = \"",
                                paste(Stan_model_math_functions, collapse = ", "),
                                "\" is only for Model_type = \"Stan\" (the built-in models set their SIMD ",
                                "functions with model_args_list$vect_type)."))
              }
              Stan_model_math_functions_uses_NicoSIMD <-
                    is.character(Stan_model_math_functions) &&
                    length(Stan_model_math_functions) == 1 &&
                    !is.na(Stan_model_math_functions) &&
                    substr(Stan_model_math_functions, 1, 9) == "NicoSIMD_"
              ##
              BayesMVP_AVX_version_of_Stan_model <-
                    R_fn_write_BayesMVP_AVX_version_of_Stan_model_and_user_header(
                          Stan_model_math_functions    = Stan_model_math_functions,
                          Stan_model_file_path         = Stan_model_file_path,
                          Stan_cpp_user_header         = Stan_cpp_user_header,
                          stanc_args                   = stanc_args,
                          make_args                    = make_args,
                          BayesMVP_AVX_headers_folder  = if (Stan_model_math_functions_uses_NicoSIMD) NULL else
                                                              BayesMVP_AVX_headers_folder,
                          NicoSIMD_headers_folder      = if (Stan_model_math_functions_uses_NicoSIMD)
                                                              BayesMVP_AVX_headers_folder else NULL,
                                                                                  calls_without_a_NicoSIMD_route_stay_on_Stan_math = FALSE)
              ##
              Stan_model_file_path <-  BayesMVP_AVX_version_of_Stan_model$Stan_model_file_path
              Stan_cpp_user_header <-  BayesMVP_AVX_version_of_Stan_model$Stan_cpp_user_header
              make_args <-  BayesMVP_AVX_version_of_Stan_model$make_args
              ##
        }
        ##
        ## ---- A user C++ header (external Stan functions, e.g. the BayesMVP AVX kernels exposed
        ## to Stan) is honoured by BridgeStan through TWO things: stanc needs --allow-undefined
        ## (the functions are declared without bodies) and make needs USER_HEADER=<path>
        ## (BridgeStan's Makefile then adds -include <path>). Stan_cpp_user_header used to be
        ## stored on the object but never reached the compile call, so it was silently ignored.
        ##
        if (!is.null(Stan_cpp_user_header)) {
              ##
              if (!file.exists(Stan_cpp_user_header))
                    stop("Stan_cpp_user_header does not exist: ", Stan_cpp_user_header)
              ##
              stanc_args <-  unique(c( as.list(stanc_args),
                                      "--allow-undefined"))
              ##
              # make_args <- c( as.list(make_args),
              #                 paste0( "USER_HEADER=",
              #                         normalizePath(Stan_cpp_user_header)))
              ##
              ## ---- exactly one USER_HEADER: make_args taken from an init_object (e.g. when $sample() rebuilds
              ##      the model, as in the fresh R process) already hold it, and a second copy stopped the compile
              ##      ("Multiple USER_HEADER arguments are ambiguous"). A USER_HEADER for another file is an
              ##      error:
              ##
              make_args <-  as.list(as.character(unlist(make_args)))
              make_arg_is_user_header <-  grepl(pattern = "^USER_HEADER=", x = unlist(make_args))
              user_header_files_given <-  normalizePath(sub(pattern = "^USER_HEADER=", replacement = "",
                                                           x = unlist(make_args)[make_arg_is_user_header]),
                                                       mustWork = FALSE)
              if (any(user_header_files_given != normalizePath(Stan_cpp_user_header))) {
                    stop("make_args hold USER_HEADER=", paste(user_header_files_given, collapse = ", "),
                         ", which differs from Stan_cpp_user_header = ", normalizePath(Stan_cpp_user_header),
                         "; give the user header in one of the two only.")
              }
              make_args <-  c( make_args[!make_arg_is_user_header],
                              paste0( "USER_HEADER=",
                                      normalizePath(Stan_cpp_user_header)))
        }
        ##
        ## ---- Compile using BridgeStan (NEED to have "Stan_data_list" to do this - even for internal models!):
        ##
        outs_model_info <- get_model_info(  Model_type = Model_type,
                                            compile = compile,
                                            force_recompile = force_recompile,
                                            ##
                                            stream = stream,
                                            ##
                                            Stan_model_name = Stan_model_name,
                                            ##
                                            Stan_data_list = Stan_data_list,
                                            Stan_model_file_path = Stan_model_file_path,
                                            stanc_args = stanc_args,
                                            make_args = make_args,
                                            auto_chunking = auto_chunking,
                                            ##
                                            sample_nuisance = sample_nuisance,
                                            n_nuisance_override = n_nuisance_override,
                                            names_of_the_nuisance_blocks_of_a_regular_library =
                                                  names_of_the_nuisance_blocks_of_a_regular_library,
                                            ##
                                            model_args_list = model_args_list)
        ##
        bs_model <- outs_model_info$outs_bs_model$bs_model
        ## (the nuisance blocks as get_model_info resolved them: a built-in skeleton's u_raw first)
        names_of_the_nuisance_blocks_of_a_regular_library <-  outs_model_info$names_of_the_nuisance_blocks_of_a_regular_library
        # print(paste("bs_model = "))
        # print(bs_model)
        ##
        ## ---- The SIMD lanes which the compiled AVX version of the Stan model reports (8 for AVX-512, 4 for
        ##      AVX2):
        ##
        if (!is.null(BayesMVP_AVX_version_of_Stan_model)) {
              ##
              AVX_version <-  BayesMVP_AVX_version_of_Stan_model
              ##
              ## (a model whose nuisance blocks NicoStan holds reads them in its generated quantities: zeros are
              ##  set first, as the SIMD lanes do not depend on them)
              name_of_the_model_library <-  sub("\\.so$", "",
                                                basename(outs_model_info$outs_bs_model$model_so_file))
              if (!is.null(n_nuisance_override) && (n_nuisance_override > 0) &&
                  is.loaded("nicostan_set_the_nuisance_values_used_outside_NicoStan_R",
                            PACKAGE = name_of_the_model_library)) {
                    do.call(".C", list( "nicostan_set_the_nuisance_values_used_outside_NicoStan_R",
                                        as.double(rep(0, n_nuisance_override)),
                                        as.integer(n_nuisance_override),
                                        PACKAGE = name_of_the_model_library))
              }
              ##
              BayesMVP_AVX_version_of_Stan_model$SIMD_lanes_reported_by_compiled_model <-
                    R_fn_check_SIMD_lanes_reported_by_compiled_BayesMVP_AVX_Stan_model(
                          bs_model                        = bs_model,
                          SIMD_lanes_expected             = AVX_version$SIMD_lanes_expected,
                          Stan_model_math_functions_used  = AVX_version$Stan_model_math_functions_used,
                          AVX_Stan_model_file_path        = AVX_version$Stan_model_file_path)
              ##
        }
        ##
        json_file_path <- outs_model_info$outs_bs_model$json_file_path
        json_file_path <- normalizePath(json_file_path)
        # json_file_path <- copy_json_with_worker_id(json_file_path, stream)
        # print(paste("json_file_path = "))  
        # print(json_file_path)
        ##
        model_so_file <- outs_model_info$outs_bs_model$model_so_file
        model_so_file <- normalizePath(model_so_file)
        # model_so_file <- copy_.so_with_worker_id(model_so_file, stream)
        # print(paste("model_so_file = "))
        # print(model_so_file)
        ##
        Stan_model_file_path <- outs_model_info$outs_bs_model$Stan_model_file_path
        Stan_model_file_path <- normalizePath(Stan_model_file_path)
        # print(paste("Stan_model_file_path = "))
        # print(Stan_model_file_path)
        ##
        ##
        if (Model_type == "Stan") { 
            dummy_json_file_path <- NULL
            dummy_model_so_file <- NULL
        } else { 
            dummy_json_file_path <- json_file_path
            ##
            dummy_model_so_file <- model_so_file
        }
        ##
        bs_main_param_names <- outs_model_info$outs_bs_model$bs_model$param_names()
        ## (the unconstrained names, one per coordinate of the sampler: a simplex[K] has K constrained values but
        ##  K - 1 coordinates, so only these names line up with the sampler's main block)
        bs_main_param_unc_names <- outs_model_info$outs_bs_model$bs_model$param_unc_names()
        bs_main_and_tp_param_names <- outs_model_info$outs_bs_model$bs_model$param_names(include_tp = TRUE)
        bs_main_and_tp_and_gq_param_names <- outs_model_info$outs_bs_model$bs_model$param_names(include_tp = TRUE, include_gq = TRUE)
        ##
        stan_main_param_names <- convert_bridgestan_par_names_to_stan(bs_main_param_names)
        stan_main_and_tp_param_names <- convert_bridgestan_par_names_to_stan(bs_main_and_tp_param_names)
        stan_main_and_tp_and_gq_param_names <- convert_bridgestan_par_names_to_stan(bs_main_and_tp_and_gq_param_names)
        ##
        n_nuisance <- outs_model_info$n_nuisance
        ## (the size of a nuisance block held by NicoStan, read from the compiled model: kept as
        ##  n_nuisance_override)
        if (is.null(n_nuisance_override) && !is.null(nuisance_blocks_held_by_NicoStan)) {
              n_nuisance_override <-  n_nuisance
        }
        n_params_main <- outs_model_info$n_params_main
        n_params <- outs_model_info$n_params
        n_nuisance_names_constrained <- outs_model_info$n_nuisance_names_constrained
        nuisance_base_name <- outs_model_info$nuisance_base_name
        ##
        # print(paste("n_params_main = ", n_params_main))
        # print(paste("n_nuisance = ", n_nuisance))
        # print(paste("n_params = ", n_params))
        ##
        ##
        ## ---- Make "Model_args_as_Rcpp_List":
        ##
        if (Model_type %in% hard_coded_models_vec) {

              # Already created above
              # Model_args_as_Rcpp_List already set from init_hard_coded_model
              ##
              ## (the nuisance blocks named: the sampler's sizes, and for the C++ the number of values of its own nuisance block
              ##  and the slot, in its own theta_main order, of each value after it, read from the skeleton's names)
              if (!is.null(names_of_the_nuisance_blocks_of_a_regular_library)) {
                    Model_args_as_Rcpp_List$n_nuisance <-  as.integer(n_nuisance)
                    Model_args_as_Rcpp_List$n_params_main <-  as.integer(n_params_main)
                    Model_args_as_Rcpp_List$n_values_of_the_first_nuisance_block <-
                          as.integer(outs_model_info$n_values_of_the_first_nuisance_block)
                    Model_args_as_Rcpp_List$slot_in_the_model_main_order_of_each_value_after_the_first_nuisance_block <-
                          as.integer(outs_model_info$slot_in_the_model_main_order_of_each_value_after_the_first_nuisance_block)
                    ## (the two buffers the C++ gathers and scatters those values in, one value per slot each, made here once)
                    Model_args_as_Rcpp_List$values_after_the_first_nuisance_block_in_the_model_order <-
                          double(length(Model_args_as_Rcpp_List$slot_in_the_model_main_order_of_each_value_after_the_first_nuisance_block))
                    Model_args_as_Rcpp_List$gradient_after_the_first_nuisance_block_in_the_model_order <-
                          double(length(Model_args_as_Rcpp_List$slot_in_the_model_main_order_of_each_value_after_the_first_nuisance_block))
                    message(colourise(paste0(Model_type, ": the nuisance blocks ",
                                             paste(names_of_the_nuisance_blocks_of_a_regular_library, collapse = ", "),
                                             " (", n_nuisance, " values: ",
                                             paste(lengths(outs_model_info$positions_of_each_nuisance_block), collapse = " + "),
                                             ") are sampled as nuisance; ", n_params_main, " main parameters"),
                                      "cyan",
                                      bg = NULL))
              }

        } else if (Model_type == "Stan") {
          
              Model_args_as_Rcpp_List <- list()
              ##
              Model_args_as_Rcpp_List$n_params_main <- n_params_main
              Model_args_as_Rcpp_List$n_nuisance <- n_nuisance
              ##
              Model_args_as_Rcpp_List$N <- 100 ## dummy
              Model_args_as_Rcpp_List$n_tests <- 5 ## dummy
              Model_args_as_Rcpp_List$n_class <- 2 ## dummy
              Model_args_as_Rcpp_List$y <- array(0, dim = c(100, 5)) ## dummy
              ##
              ## the C++ list->struct conversion reads these unconditionally; for
              ## external Stan models they are unused dummies:
              Model_args_as_Rcpp_List$n_binary_tests <- 0L
              Model_args_as_Rcpp_List$n_ordinal_tests <- 0L
              ##
              ## with auto-chunking on, the sampler's gradient call hands the nuisance blocks to NicoStan's
              ## array through the whole-theta gradient call (auto_chunking = FALSE leaves it off)
              Model_args_as_Rcpp_List$auto_chunking <- auto_chunking
              ## (the number of values of the blocks held in the chunks and sampled as main parameters: their
              ##  unconstrained values, declared right after the nuisance blocks, counted by name from BridgeStan)
              Model_args_as_Rcpp_List$n_held_in_chunks_main <-  as.integer(sum(sub("[.:].*$", "", bs_main_param_unc_names) %in%
                                                                                 names_of_the_blocks_held_in_the_chunks_and_sampled_as_main))

        }
        ##
        Model_args_as_Rcpp_List$json_file_path <- json_file_path
        Model_args_as_Rcpp_List$model_so_file <- model_so_file
        # ##
        # ## ---- Process initial values:
        # ##
        # outs <- R_fn_init_initial_values( Model_type = Model_type,
        #                                   bs_model = bs_model,
        #                                   ##
        #                                   n_chains_burnin = n_chains_burnin,
        #                                   init_lists_per_chain = init_lists_per_chain,
        #                                   ##
        #                                   sample_nuisance = sample_nuisance,
        #                                   n_nuisance = n_nuisance,
        #                                   n_params_main = n_params_main)
        # ##
        # inits_unconstrained_vec_per_chain <- outs$inits_unconstrained_vec_per_chain
        # theta_us_vectors_all_chains_input_from_R <- outs$theta_us_vectors_all_chains_input_from_R
        # theta_main_vectors_all_chains_input_from_R <- outs$theta_main_vectors_all_chains_input_from_R
        # n_chains_burnin <- outs$n_chains_burnin
        # init_lists_per_chain <- outs$init_lists_per_chain
        
 
        
        return(list(   Model_type = Model_type,
                       ##
                       stream = stream,
                       ##
                       cmdstanr_model_fit_obj = NULL,
                       ##
                       sample_nuisance = sample_nuisance,
                       compile = compile,
                       force_recompile = force_recompile,
                       n_nuisance_override = n_nuisance_override,
                       nuisance_blocks_held_by_NicoStan = nuisance_blocks_held_by_NicoStan,
                       names_of_the_nuisance_blocks_of_a_regular_library =
                             names_of_the_nuisance_blocks_of_a_regular_library,
                       positions_of_each_nuisance_block = outs_model_info$positions_of_each_nuisance_block,
                       n_values_of_the_first_nuisance_block = outs_model_info$n_values_of_the_first_nuisance_block,
                       ##
                       n_nuisance = n_nuisance,
                       n_params_main = n_params_main,
                       n_params = n_params,
                       ##
                       n_nuisance_names_constrained = n_nuisance_names_constrained,
                       nuisance_base_name = nuisance_base_name,
                       ##
                       bs_model = bs_model,
                       ##
                       bs_main_param_names = bs_main_param_names,
                       bs_main_param_unc_names = bs_main_param_unc_names,
                       bs_main_and_tp_param_names = bs_main_and_tp_param_names,
                       bs_main_and_tp_and_gq_param_names = bs_main_and_tp_and_gq_param_names,
                       ##
                       stan_main_param_names = stan_main_param_names,
                       stan_main_and_tp_param_names = stan_main_and_tp_param_names,
                       stan_main_and_tp_and_gq_param_names = stan_main_and_tp_and_gq_param_names,
                       ##
                       model_args_list = model_args_list,
                       ##
                       Stan_data_list = Stan_data_list,
                       ##
                       N = N,
                       ##
                       Model_args_as_Rcpp_List = Model_args_as_Rcpp_List,
                       ##
                       Stan_model_file_path = Stan_model_file_path,
                       ##
                       # init_lists_per_chain = init_lists_per_chain,
                       # n_chains_burnin = n_chains_burnin,
                       ##
                       # inits_unconstrained_vec_per_chain = inits_unconstrained_vec_per_chain,
                       # theta_us_vectors_all_chains_input_from_R = theta_us_vectors_all_chains_input_from_R,
                       # theta_main_vectors_all_chains_input_from_R = theta_main_vectors_all_chains_input_from_R, 
                       ##
                       json_file_path = json_file_path,
                       model_so_file = model_so_file,
                       dummy_json_file_path = dummy_json_file_path,
                       dummy_model_so_file = dummy_model_so_file,
                       ##
                       Stan_cpp_user_header = Stan_cpp_user_header,
                       Stan_cpp_flags = Stan_cpp_flags,
                       stanc_args = stanc_args,
                       make_args = make_args,
                       auto_chunking = auto_chunking,
                       ##
                       ## (NULL when this initialisation compiled the given Stan model as it is; with BayesMVP's
                       ##  AVX functions, the AVX version written and compiled by this initialisation)
                       BayesMVP_AVX_version_of_Stan_model = BayesMVP_AVX_version_of_Stan_model))
  
}






















