

##
## ---- R_fn_cholesky_factor_corr_LDL.R --------------------------------------------------------------------------
##
## ---- NicoStan's own parameter type cholesky_factor_corr_LDL: the Cholesky factor of a correlation matrix
##      built by Sean Pinkney's LDL construction (Pinkney, 2024, arXiv:2405.07286), with its log-Jacobian, by
##      NicoStan's C++ function nico_cholesky_corr_LDL() (inst/include/NicoStan/runtime/general_functions/
##      cholesky_corr_LDL.hpp: the C++ of BayesMVP's Pinkney_LDL_bounds_opt(), in NicoStan itself). Stan's own
##      cholesky_factor_corr is never changed. In a parameters block:
##
##            cholesky_factor_corr_LDL[K] L;
##            cholesky_factor_corr_LDL<lb_corr = lb, ub_corr = ub>[K] L;
##
##      with the optional arguments (any subset, each a real or a K x K matrix of the data), those of BayesMVP's
##      Pinkney_LDL_bounds_opt():
##            lb_corr                 the lower bound of each correlation          (default -1)
##            ub_corr                 the upper bound of each correlation          (default  1)
##            known_values_indicator  1 for a correlation fixed at a known value   (default  0: none)
##            known_values            the known values of those correlations       (default  0)
##      Left out, they give the plain Cholesky factor of a correlation matrix.
##
##      Before stanc reads the model, each such declaration is written out in Stan code:
##        - the declaration of the C++ function nico_cholesky_corr_LDL(), the function
##          cholesky_corr_LDL_jacobian() (which adds the log-Jacobian with jacobian +=, so only when the
##          Jacobian is on) and corr_LDL_matrix() are added to the functions block once (each only when the
##          model does not define it already);
##        - the declaration becomes vector[K * (K - 1) %/% 2] L_raw; in its place in the parameters block (the raw
##          values of the correlations below the diagonal, row by row; that of a known correlation is not read by
##          the construction and has a standard normal density, as in BayesMVP);
##        - matrix[K, K] L = cholesky_corr_LDL_jacobian(L_raw, ...); is declared first in the transformed
##          parameters block (made after the parameters block when the model has none).
##      A model with no cholesky_factor_corr_LDL declaration is left as it is (the same file).
##

## (the names of the optional arguments of the type, in the order of nico_cholesky_corr_LDL(), and their defaults)
default_arguments_of_cholesky_factor_corr_LDL <-  c( lb_corr                 = "-1.0",
                                                     ub_corr                 = "1.0",
                                                     known_values_indicator  = "0.0",
                                                     known_values            = "0.0")

##
## ---- The Stan functions added to the functions block, each with the name that tells whether the model has it
##
Stan_functions_of_cholesky_factor_corr_LDL <-  list(
      nico_cholesky_corr_LDL = c(
"      ////",
"      //// NicoStan's C++ (cholesky_corr_LDL.hpp): row 1 holds the log-Jacobian in its first column,",
"      //// rows 2 to K + 1 the Cholesky factor:",
"      ////",
"      matrix nico_cholesky_corr_LDL(vector L_raw,",
"                                    data matrix lb_corr,",
"                                    data matrix ub_corr,",
"                                    data matrix known_values_indicator,",
"                                    data matrix known_values);"),
      corr_LDL_matrix = c(
"      ////",
"      //// An argument of cholesky_factor_corr_LDL as the K x K matrix of nico_cholesky_corr_LDL():",
"      ////",
"      matrix corr_LDL_matrix(data real x, int K) {",
"            return rep_matrix(x, K, K);",
"      }",
"      matrix corr_LDL_matrix(data matrix x, int K) {",
"            if (rows(x) != K || cols(x) != K)",
"                  reject(\"cholesky_factor_corr_LDL: an argument is a \", rows(x), \" x \", cols(x),",
"                         \" matrix, not \", K, \" x \", K);",
"            return x;",
"      }"),
      cholesky_corr_LDL_jacobian = c(
"      ////",
"      //// The Cholesky factor of cholesky_factor_corr_LDL, its log-Jacobian added when the Jacobian is on:",
"      ////",
"      matrix cholesky_corr_LDL_jacobian(vector L_raw,",
"                                        data matrix lb_corr,",
"                                        data matrix ub_corr,",
"                                        data matrix known_values_indicator,",
"                                        data matrix known_values) {",
"            int K = rows(lb_corr);",
"            matrix[K + 1, K] log_jacobian_and_L = nico_cholesky_corr_LDL(L_raw, lb_corr, ub_corr,",
"                                                                         known_values_indicator, known_values);",
"            jacobian += log_jacobian_and_L[1, 1];",
"            return log_jacobian_and_L[2:(K + 1), 1:K];",
"      }"))

##
## ---- The code of a Stan model with its comments blanked out (each character of a comment a space, newlines
##      kept), so that every position in it is the same position in the code -----------------------------------
##
fn_Stan_code_with_the_comments_blanked_out <-  function(text) {

        characters <-  strsplit(text, "")[[1]]
        n_characters <-  length(characters)
        inside <-  "code"
        position <-  1L
        while (position <= n_characters) {

              character_here <-  characters[position]
              next_character <-  if (position < n_characters) characters[position + 1L] else ""
              ## (the quote that opens a string does not close it)
              started_here <-  FALSE
              if (inside == "code") {
                    if (character_here == "/" && next_character == "/") {
                          inside <-  "line_comment"
                    } else if (character_here == "/" && next_character == "*") {
                          inside <-  "block_comment"
                          characters[position:(position + 1L)] <-  " "
                          position <-  position + 2L
                          next
                    } else if (character_here == "\"") {
                          inside <-  "string"
                          started_here <-  TRUE
                    }
              }
              if (inside == "line_comment") {
                    if (character_here == "\n") {
                          inside <-  "code"
                    } else {
                          characters[position] <-  " "
                    }
              } else if (inside == "block_comment") {
                    if (character_here == "*" && next_character == "/") {
                          characters[position:(position + 1L)] <-  " "
                          inside <-  "code"
                          position <-  position + 2L
                          next
                    }
                    if (character_here != "\n") characters[position] <-  " "
              } else if (inside == "string" && character_here == "\"" && !started_here &&
                         !identical(characters[position - 1L], "\\")) {
                    inside <-  "code"
              }
              position <-  position + 1L

        }
        return(paste(characters, collapse = ""))

}

##
## ---- The position of the bracket that closes the one at a position (of "(", "[", "{" or "<"), in the code
##      with its comments blanked out ----------------------------------------------------------------------------
##
fn_position_of_the_closing_bracket <-  function(code,
                                                position_of_the_opening) {

        characters <-  strsplit(code, "")[[1]]
        opening <-  characters[position_of_the_opening]
        closing <-  c("(" = ")", "[" = "]", "{" = "}", "<" = ">")[[opening]]
        depth <-  0L
        for (position in seq(from = position_of_the_opening, to = length(characters))) {

              ## (inside <...>, only the round, square and curly brackets nest: a comparison inside an argument
              ##  must be in round brackets)
              if (characters[position] %in% c("(", "[", "{") ||
                  (opening == "<" && position == position_of_the_opening)) {
                    depth <-  depth + 1L
              } else if (characters[position] %in% c(")", "]", "}") ||
                         (opening == "<" && characters[position] == ">" && depth == 1L)) {
                    depth <-  depth - 1L
                    if (depth == 0L) {
                          if (characters[position] != closing) {
                                stop(paste0("cholesky_factor_corr_LDL: \"", opening, "\" closed by \"",
                                            characters[position], "\""))
                          }
                          return(position)
                    }
              }

        }
        stop(paste0("cholesky_factor_corr_LDL: \"", opening, "\" never closed"))

}

##
## ---- The opening and closing positions of a block of a Stan model ("functions", "parameters", ...); NULL
##      when it has none -----------------------------------------------------------------------------------------
##
fn_positions_of_the_Stan_block <-  function(code,
                                            name_of_the_block) {

        pattern <-  paste0("(?<![A-Za-z0-9_])", gsub(" ", "\\\\s+", name_of_the_block), "\\s*\\{")
        matches <-  gregexpr(pattern, code, perl = TRUE)[[1]]
        if (matches[1] < 0) return(NULL)
        ## ("parameters" also ends "transformed parameters", and "data" "transformed data": the word before it
        ##  must not be "transformed")
        not_after_transformed <-  !unlist(sapply(matches,
                                                 function(match) grepl("(?<![A-Za-z0-9_])transformed\\s+$",
                                                                       substr(code, 1L, match - 1L), perl = TRUE)))
        if (!grepl("^transformed", name_of_the_block)) matches <-  matches[not_after_transformed]
        if (length(matches) == 0) return(NULL)
        match_length <-  attr(regexpr(pattern, substring(code, matches[1]), perl = TRUE), "match.length")
        opening <-  matches[1] + match_length - 1L
        return(c(opening = opening,
                 closing = fn_position_of_the_closing_bracket(code = code,
                                                              position_of_the_opening = opening)))

}

##
## ---- The arguments in <...> of a cholesky_factor_corr_LDL declaration, as a named character vector of Stan
##      expressions ----------------------------------------------------------------------------------------------
##
fn_arguments_of_cholesky_factor_corr_LDL <-  function(text_of_the_arguments) {

        arguments <-  default_arguments_of_cholesky_factor_corr_LDL
        if (!grepl("\\S", text_of_the_arguments)) return(arguments)
        ## (the arguments split at the commas outside brackets)
        characters <-  strsplit(text_of_the_arguments, "")[[1]]
        depth <-  cumsum(characters %in% c("(", "[", "{")) - cumsum(characters %in% c(")", "]", "}"))
        commas <-  which(characters == "," & depth == 0L)
        starts <-  c(1L, commas + 1L)
        ends <-  c(commas - 1L, length(characters))
        for (argument in mapply(function(start,
                                         end) substr(text_of_the_arguments, start, end), starts, ends)) {

              name <-  gsub("^\\s+|\\s+$", "", sub("=.*$", "", argument))
              expression <-  gsub("^\\s+|\\s+$", "", sub("^[^=]*=", "", argument))
              ##
              ## ---- An argument with no "name = expression", or a name that is not an argument, stops here
              ##
              if (!grepl("=", argument) || !(name %in% names(arguments)) || !grepl("\\S", expression)) {
                    stop(paste0("cholesky_factor_corr_LDL: \"", gsub("^\\s+|\\s+$", "", argument), "\" is not one of ",
                                paste0(names(arguments), " = ...", collapse = ", ")))
              }
              arguments[[name]] <-  expression

        }
        return(arguments)

}

##
## ---- The code of a Stan model (one text) with each cholesky_factor_corr_LDL declaration written out; the same
##      text when it has none ------------------------------------------------------------------------------------
##
R_fn_Stan_code_with_cholesky_factor_corr_LDL_written_out <-  function(text) {

        code <-  fn_Stan_code_with_the_comments_blanked_out(text)
        if (!grepl("\\bcholesky_factor_corr_LDL\\b", code, perl = TRUE)) return(text)
        lines_of_the_transformed_parameters <-  character(0)
        names_declared <-  character(0)
        ##
        ## ---- Each declaration, from the last to the first, so that the positions before it stay where they are
        ##
        repeat {

              matches <-  gregexpr("\\bcholesky_factor_corr_LDL\\b", code, perl = TRUE)[[1]]
              if (matches[1] < 0) break
              start <-  matches[length(matches)]
              parameters_block <-  fn_positions_of_the_Stan_block(code = code,
                                                                  name_of_the_block = "parameters")
              ##
              ## ---- A declaration outside the parameters block stops here --------------------------------------
              ##
              if (is.null(parameters_block) || start < parameters_block[["opening"]] ||
                  start > parameters_block[["closing"]]) {
                    stop("cholesky_factor_corr_LDL is a type of the parameters block only.")
              }
              ## (an array of them is not written out: the statement must start with the type)
              text_before <-  substr(code, parameters_block[["opening"]] + 1L, start - 1L)
              if (!grepl("(^|[;{}])\\s*$", text_before, perl = TRUE)) {
                    stop(paste0("cholesky_factor_corr_LDL: an array of it, or a declaration that does not start ",
                                "with it, is not written out: \"", gsub("^\\s+|\\s+$", "", sub("^.*;", "", text_before)),
                                "cholesky_factor_corr_LDL ...\""))
              }
              position <-  start + nchar("cholesky_factor_corr_LDL")
              fn_skip_spaces <-  function(position) {
                    while (grepl("\\s", substr(code, position, position))) position <-  position + 1L
                    return(position)
              }
              position <-  fn_skip_spaces(position)
              text_of_the_arguments <-  ""
              if (substr(code, position, position) == "<") {
                    closing <-  fn_position_of_the_closing_bracket(code                     = code,
                                                                   position_of_the_opening  = position)
                    text_of_the_arguments <-  substr(code, position + 1L, closing - 1L)
                    position <-  fn_skip_spaces(closing + 1L)
              }
              if (substr(code, position, position) != "[") {
                    stop("cholesky_factor_corr_LDL: its size, [K], must follow the type (and its <...>).")
              }
              closing <-  fn_position_of_the_closing_bracket(code = code,
                                                             position_of_the_opening = position)
              K <-  gsub("^\\s+|\\s+$", "", substr(code, position + 1L, closing - 1L))
              rest <-  regmatches(substring(code, closing + 1L),
                                  regexec("^\\s*([A-Za-z][A-Za-z0-9_]*)\\s*;", substring(code, closing + 1L),
                                          perl = TRUE))[[1]]
              if (length(rest) == 0) {
                    stop(paste0("cholesky_factor_corr_LDL[", K, "]: its name and \";\" must follow its size."))
              }
              name <-  rest[2]
              end <-  closing + nchar(rest[1])
              name_of_the_raw_values <-  paste0(name, "_raw")
              ##
              ## ---- A name of the raw values already used in the model stops here ------------------------------
              ##
              if (grepl(paste0("\\b", name_of_the_raw_values, "\\b"), code, perl = TRUE)) {
                    stop(paste0("cholesky_factor_corr_LDL ", name, ": the model already uses the name ",
                                name_of_the_raw_values, " of its raw values."))
              }
              arguments <-  fn_arguments_of_cholesky_factor_corr_LDL(text_of_the_arguments)
              K_in_brackets <-  if (grepl("^[A-Za-z0-9_]+$", K)) K else paste0("(", K, ")")
              matrix_of_each_argument <-  paste0("corr_LDL_matrix(", arguments, ", ", K, ")")
              n_raw_values <-  paste0("(", K_in_brackets, " * (", K_in_brackets, " - 1)) %/% 2")
              ##
              ## ---- The declaration becomes the vector of its raw values ---------------------------------------
              ##
              replacement <-  paste0("vector[", n_raw_values, "] ", name_of_the_raw_values, ";")
              text <-  paste0(substr(text, 1L, start - 1L), replacement, substring(text, end + 1L))
              code <-  paste0(substr(code, 1L, start - 1L), replacement, substring(code, end + 1L))
              lines_of_the_transformed_parameters <-  c(
                    paste0("    matrix[", K, ", ", K, "] ", name, " = cholesky_corr_LDL_jacobian(",
                           name_of_the_raw_values, ","),
                    paste0("        ", matrix_of_each_argument, c(",", ",", ",", ");")),
                    lines_of_the_transformed_parameters)
              names_declared <-  c(name, names_declared)

        }
        lines_of_the_transformed_parameters <-  c(
              paste0("    //// ", paste(names_declared, collapse = ", "), ": cholesky_factor_corr_LDL, by ",
                     "nico_cholesky_corr_LDL() (Pinkney's LDL construction)"),
              lines_of_the_transformed_parameters)
        ##
        ## ---- Matrix L first in the transformed parameters block (a new block after the parameters block when
        ##      it has none)
        ##
        transformed_parameters_block <-  fn_positions_of_the_Stan_block(
                                               code               = code,
                                               name_of_the_block  = "transformed parameters")
        if (is.null(transformed_parameters_block)) {
              parameters_block <-  fn_positions_of_the_Stan_block(code = code,
                                                                  name_of_the_block = "parameters")
              insertion <-  paste0("\ntransformed parameters {\n",
                                   paste(lines_of_the_transformed_parameters, collapse = "\n"), "\n}")
              position <-  parameters_block[["closing"]]
        } else {
              insertion <-  paste0("\n", paste(lines_of_the_transformed_parameters, collapse = "\n"))
              position <-  transformed_parameters_block[["opening"]]
        }
        text <-  paste0(substr(text, 1L, position), insertion, substring(text, position + 1L))
        code <-  paste0(substr(code, 1L, position), insertion, substring(code, position + 1L))
        ##
        ## ---- The functions, each added once (only when the model does not define it), first in the functions
        ##      block
        ##
        names_defined <-  unlist(sapply(names(Stan_functions_of_cholesky_factor_corr_LDL),
                                        function(name) grepl(paste0("\\b(real|matrix|int)\\s+", name, "\\s*\\("), code,
                                                             perl = TRUE)))
        lines_of_the_functions <-  unlist(Stan_functions_of_cholesky_factor_corr_LDL[!names_defined],
                                          use.names = FALSE)
        if (any(!names_defined)) {
              functions_block <-  fn_positions_of_the_Stan_block(code = code,
                                                                 name_of_the_block = "functions")
              if (is.null(functions_block)) {
                    ## (a new functions block at the start of the model)
                    position <-  0L
                    insertion <-  paste0("functions {\n", paste(lines_of_the_functions, collapse = "\n"), "\n}\n")
              } else {
                    position <-  functions_block[["opening"]]
                    insertion <-  paste0("\n", paste(lines_of_the_functions, collapse = "\n"))
              }
              text <-  paste0(substr(text, 1L, position), insertion, substring(text, position + 1L))
        }
        return(text)

}

##
## ---- The Stan model file with each cholesky_factor_corr_LDL declaration written out (<name>_LDL.stan beside
##      it, written only when its text changes); the same file when it has none ---------------------------------
##
R_fn_write_Stan_model_with_cholesky_factor_corr_LDL_written_out <-  function(Stan_model_file_path,
                                                                             path_of_the_copy) {

        text_of_the_model <-  readChar(con = Stan_model_file_path, nchars = file.info(Stan_model_file_path)$size,
                                       useBytes = TRUE)
        text_of_the_copy <-  R_fn_Stan_code_with_cholesky_factor_corr_LDL_written_out(text_of_the_model)
        if (identical(text_of_the_copy, text_of_the_model)) return(Stan_model_file_path)
        text_of_the_copy <-  paste0("// ", basename(Stan_model_file_path), " with each cholesky_factor_corr_LDL ",
                                    "declaration written out by NicoStan (source model md5 ",
                                    unname(tools::md5sum(Stan_model_file_path)), ")\n", text_of_the_copy)
        if (!(file.exists(path_of_the_copy) &&
              identical(readChar(con = path_of_the_copy, nchars = file.info(path_of_the_copy)$size,
                                 useBytes = TRUE), text_of_the_copy))) {
              writeChar(object = text_of_the_copy, con = path_of_the_copy, eos = NULL, useBytes = TRUE)
        }
        message(paste0("cholesky_factor_corr_LDL written out in Stan code (Pinkney's LDL construction): ",
                       path_of_the_copy))
        return(path_of_the_copy)

}

##
## ---- The build inputs of a Stan model with cholesky_factor_corr_LDL: its copy with each declaration written out, a
##      user header that includes NicoStan's C++ of nico_cholesky_corr_LDL() (and the model's own user header, if
##      it has one) and stanc's --allow-undefined; the inputs as they are for a model with no such declaration ---
##
R_fn_cholesky_factor_corr_LDL_of_Stan_model <-  function(Stan_model_file_path,
                                                         Stan_cpp_user_header,
                                                         stanc_args,
                                                         path_of_the_copy,
                                                         header_of_nico_cholesky_corr_LDL) {

        text_of_the_model <-  readChar(con = Stan_model_file_path, nchars = file.info(Stan_model_file_path)$size,
                                       useBytes = TRUE)
        if (!grepl("\\bcholesky_factor_corr_LDL\\b", fn_Stan_code_with_the_comments_blanked_out(text_of_the_model),
                   perl = TRUE)) {
              return(list( Stan_model_file_path  = Stan_model_file_path,
                           Stan_cpp_user_header  = Stan_cpp_user_header,
                           stanc_args            = stanc_args))
        }
        path_of_the_copy <-  R_fn_write_Stan_model_with_cholesky_factor_corr_LDL_written_out(
                                   Stan_model_file_path  = Stan_model_file_path,
                                   path_of_the_copy      = path_of_the_copy)
        ## (the header of the one NicoStan install, or the one given, e.g. of the source)
        if (is.null(header_of_nico_cholesky_corr_LDL)) {
              header_of_nico_cholesky_corr_LDL <-  fn_file_of_the_one_NicoStan_install(
                    "include", "NicoStan", "runtime", "general_functions", "cholesky_corr_LDL.hpp",
                    package = "NicoStan", mustWork = TRUE)
        }
        lines_of_the_user_header <-  c(
              "#pragma once",
              paste0("#include ", encodeString(normalizePath(header_of_nico_cholesky_corr_LDL, mustWork = TRUE),
                                               quote = '"')),
              if (!is.null(Stan_cpp_user_header))
                    paste0("#include ", encodeString(normalizePath(Stan_cpp_user_header, mustWork = TRUE),
                                                     quote = '"')))
        user_header <-  sub("(_LDL)?\\.stan$", "_LDL_user_header.hpp", path_of_the_copy)
        if (!file.exists(user_header) ||
            !identical(readLines(user_header, warn = FALSE), lines_of_the_user_header)) {
              writeLines(text = lines_of_the_user_header, con = user_header)
        }
        return(list( Stan_model_file_path  = path_of_the_copy,
                     Stan_cpp_user_header  = user_header,
                     stanc_args            = unique(c(as.list(stanc_args), "--allow-undefined"))))

}






















