##
## ---- R_fn_auto_chunking_overlay_of_Stan_Math.R -------------------------------------------------------------------------------------
##
## auto-chunking's copies of the Stan Math headers whose functions it can take over (add, subtract, divide,
## elt_multiply, elt_divide, multiply, sum and the elementwise functions of apply_scalar_unary). Each named
## function's body starts with the auto-chunking hook, under #ifdef NICOSTAN_AUTO_CHUNKING; the rest of every file
## is Stan's own. The copies are made from the Stan Math of the BridgeStan runtime the model is built with, and
## put first on the include path of an auto-chunking build only.
##
##
## ---- The text of a C++ file with its comments and string literals blanked (same length) --------------------------------------------
##
fn_blank_comments_and_strings_of_cpp <-  function(text) {

        chars <-  strsplit(x = text, split = "", fixed = TRUE)[[1]]
        n <-  length(chars)
        i <-  1L
        ##
        ## ---- Walk the text once ----------------------------------------------------------------------------------------------------
        ##
        while (i <= n) {

                two <-  if (i < n) paste0(chars[i], chars[i + 1L]) else ""
                if (two == "//") {

                        j <-  i
                        while (j <= n && chars[j] != "\n") j <-  j + 1L
                        chars[i:(j - 1L)] <-  " "
                        i <-  j

                } else if (two == "/*") {

                        j <-  i + 2L
                        while (j < n && !(chars[j] == "*" && chars[j + 1L] == "/")) j <-  j + 1L
                        j <-  min(j + 1L, n)
                        span <-  i:j
                        chars[span[chars[span] != "\n"]] <-  " "
                        i <-  j + 1L

                } else if (chars[i] == "\"") {

                        j <-  i + 1L
                        while (j <= n && chars[j] != "\"") j <-  j + if (chars[j] == "\\") 2L else 1L
                        if (j > i + 1L) chars[(i + 1L):min(j - 1L, n)] <-  " "
                        i <-  j + 1L

                } else {

                        i <-  i + 1L

                }

        }
        return(paste(chars, collapse = ""))

}
##
## ---- The position of the bracket that closes the one at open_position --------------------------------------------------------------
##
fn_position_of_closing_bracket <-  function(chars,
                                            open_position,
                                            open_char,
                                            close_char) {

        depth <-  0L
        for (k in open_position:length(chars)) {
                if (chars[k] == open_char) depth <-  depth + 1L
                if (chars[k] == close_char) {
                        depth <-  depth - 1L
                        if (depth == 0L) return(k)
                }
        }
        return(NA_integer_)

}
##
## ---- The parameter names of a parameter list (top-level commas only) ---------------------------------------------------------------
##
fn_parameter_names_of_cpp_parameter_list <-  function(parameter_list) {

        chars <-  strsplit(x = parameter_list, split = "", fixed = TRUE)[[1]]
        depth <-  0L
        parts <-  character(0)
        current <-  ""
        for (ch in chars) {
                if (ch %in% c("<", "(", "[")) depth <-  depth + 1L
                if (ch %in% c(">", ")", "]")) depth <-  depth - 1L
                if (ch == "," && depth == 0L) {
                        parts <-  c(parts, current)
                        current <-  ""
                } else {
                        current <-  paste0(current, ch)
                }
        }
        if (gsub("^\\s+|\\s+$", "", current) != "") parts <-  c(parts, current)
        names_found <-  unlist(sapply(X = parts, USE.NAMES = FALSE, FUN = function(part) {

                       part <-  gsub("^\\s+|\\s+$", "", strsplit(x = part, split = "=", fixed = TRUE)[[1]][1])
                       found <-  regmatches(x = part, m = regexpr(pattern = "[A-Za-z_][A-Za-z_0-9]*$", text = part))
                       if (length(found) == 0) NA_character_ else found

               }))
        return(names_found)

}
##
## ---- Every definition of function_name in text, its body starting with the hook of tag ---------------------------------------------
##
fn_put_auto_chunking_hook_in_definitions <-  function(text,
                                                     function_name,
                                                     tag) {

        mask <-  fn_blank_comments_and_strings_of_cpp(text = text)
        mask_chars <-  strsplit(x = mask, split = "", fixed = TRUE)[[1]]
        matches <-  gregexpr(pattern = paste0("\\b", function_name, "\\s*\\("), text = mask, perl = TRUE)[[1]]
        if (matches[1] == -1) return(list(text = text, count = 0L))
        pieces <-  character(0)
        position <-  1L
        count <-  0L
        ##
        ## ---- Each call or definition of the name -----------------------------------------------------------------------------------
        ##
        for (m in seq_along(matches)) {

                start <-  matches[m]
                open_paren <-  start + attr(matches, "match.length")[m] - 1L
                line_start <-  max(c(0L, which(mask_chars[seq_len(start - 1L)] == "\n"))) + 1L
                head <-  substr(x = mask, start = line_start, stop = start - 1L)
                ## (a definition whose return type is on the line above: that line is its head)
                if (gsub("^\\s+|\\s+$", "", head) == "" && line_start > 2L) {
                        newlines_before <-  which(mask_chars[seq_len(line_start - 2L)] == "\n")
                        previous_line_start <-  max(c(0L, newlines_before)) + 1L
                        head <-  substr(x = mask, start = previous_line_start, stop = line_start - 2L)
                }
                ## (a definition: inline / auto / var / static, or only a return type, before the name; never a
                ##  statement: return_type_t<...> is a type, the word return is a statement)
                is_type_only <-  gsub("^\\s+|\\s+$", "", head) != "" &&
                                 grepl(pattern = "^[[:space:][:alnum:]_:<>,*&]*$", x = head)
                is_declaration <-  grepl(pattern = "\\b(inline|auto|var|static)\\b", x = head) || is_type_only
                is_statement <-  grepl(pattern = "\\b(return|if|while|for|switch|case|else)\\b", x = head) ||
                                 grepl("=", head, fixed = TRUE)
                if (!is_declaration || is_statement) next
                close_paren <-  fn_position_of_closing_bracket(chars = mask_chars,
                                                               open_position = open_paren,
                                                               open_char = "(",
                                                               close_char = ")")
                if (is.na(close_paren)) next
                k <-  close_paren + 1L
                while (k <= length(mask_chars) && !(mask_chars[k] %in% c("{", ";"))) k <-  k + 1L
                if (k > length(mask_chars) || mask_chars[k] != "{") next
                body_open <-  k
                body_close <-  fn_position_of_closing_bracket(chars = mask_chars,
                                                              open_position = body_open,
                                                              open_char = "{",
                                                              close_char = "}")
                parameter_names <-  fn_parameter_names_of_cpp_parameter_list(
                      parameter_list = substr(x = text, start = open_paren + 1L, stop = close_paren - 1L))
                if (length(parameter_names) == 0 || anyNA(parameter_names) || is.na(body_close)) next
                types <-  paste0("decltype(", parameter_names, ")", collapse = ", ")
                hook <-  paste0("::nico::chunked_var::hook<::nico::chunked_var::", tag, ", ", types, ">")
                head_code <-  paste0("\n#ifdef NICOSTAN_AUTO_CHUNKING\n",
                                     "  if constexpr (", hook, "::takes_over) {\n",
                                     "    return ", hook, "::apply(", paste(parameter_names, collapse = ", "),
                                     ");\n",
                                     "  } else {\n#endif\n")
                tail_code <-  "\n#ifdef NICOSTAN_AUTO_CHUNKING\n  }\n#endif\n"
                pieces <-  c(pieces,
                             substr(x = text, start = position, stop = body_open),
                             head_code,
                             substr(x = text, start = body_open + 1L, stop = body_close - 1L),
                             tail_code)
                position <-  body_close
                count <-  count + 1L

        }
        pieces <-  c(pieces, substr(x = text, start = position, stop = nchar(text)))
        return(list(text = paste(pieces, collapse = ""), count = count))

}
##
## ---- The include of the hooks, after the file's own include guard ------------------------------------------------------------------
##
fn_add_include_of_auto_chunking_hooks <-  function(text) {

        include_line <-  "#include <NicoStan/auto_chunking_in_var/hooks.hpp>\n"
        guard <-  regexpr(pattern = "#define [A-Z0-9_]+_HPP\n", text = text)
        if (guard == -1) return(paste0(include_line, text))
        guard_end <-  guard + attr(guard, "match.length") - 1L
        return(paste0(substr(text, 1L, guard_end), include_line, substr(text, guard_end + 1L, nchar(text))))

}
##
## ---- The overlay: patched copies of the Stan Math headers, made from stan_math_path into overlay_path ------------------------------
##
#' auto-chunking's patched copies of Stan Math headers
#'
#' Copies the Stan Math headers that hold add, subtract, divide, elt_multiply, elt_divide, multiply, sum and the
#' Eigen form of apply_scalar_unary into overlay_path, each named function's body starting with the
#' auto-chunking hook (under #ifdef NICOSTAN_AUTO_CHUNKING only). overlay_path goes first on the include path of
#' an auto-chunking build; every other Stan Math header is the runtime's own.
#'
#' @param stan_math_path The stan_math folder of the BridgeStan runtime the model is built with.
#' @param overlay_path The folder the patched copies are written into (as overlay_path/stan/math/...).
#' @param plan_files Files of further definitions to patch, one row each: relative_file, function_name and tag,
#'   tab-separated, with a header row (character(0): none).
#' @return The number of definitions patched, invisibly.
#' @keywords internal
R_fn_auto_chunking_overlay_of_Stan_Math <-  function(stan_math_path,
                                                     overlay_path,
                                                     plan_files) {

        plan <-  list("stan/math/rev/core/operator_addition.hpp" = c(add = "tag_add"),
                      "stan/math/rev/core/operator_subtraction.hpp" = c(subtract = "tag_subtract"),
                      "stan/math/rev/core/operator_division.hpp" = c(divide = "tag_divide"),
                      "stan/math/rev/fun/elt_multiply.hpp" = c(elt_multiply = "tag_elt_multiply"),
                      "stan/math/rev/fun/elt_divide.hpp" = c(elt_divide = "tag_elt_divide"),
                      "stan/math/rev/fun/multiply.hpp" = c(multiply = "tag_multiply"),
                      "stan/math/rev/fun/sum.hpp" = c(sum = "tag_sum"))
        ## (the further definitions of each plan file, added to their file's own list)
        for (plan_file in plan_files) {

                rows <-  utils::read.delim(file = plan_file, colClasses = "character")
                for (row in seq_len(nrow(rows))) {
                        tags <-  plan[[rows$relative_file[row]]]
                        tags[[rows$function_name[row]]] <-  rows$tag[row]
                        plan[[rows$relative_file[row]]] <-  tags
                }

        }
        total <-  0L
        ##
        ## ---- The named functions ---------------------------------------------------------------------------------------------------
        ##
        for (relative_file in names(plan)) {

                text <-  paste(readLines(con = file.path(stan_math_path, relative_file), warn = FALSE),
                               collapse = "\n")
                text <-  paste0(text, "\n")
                tags <-  plan[[relative_file]]
                for (function_name in names(tags)) {
                        patched <-  fn_put_auto_chunking_hook_in_definitions(text = text,
                                                                             function_name = function_name,
                                                                             tag = tags[[function_name]])
                        text <-  patched$text
                        total <-  total + patched$count
                }
                destination <-  file.path(overlay_path, relative_file)
                dir.create(path = dirname(destination), recursive = TRUE, showWarnings = FALSE)
                writeLines(text = fn_add_include_of_auto_chunking_hooks(text = text), con = destination, sep = "")

        }
        ##
        ## ---- apply_scalar_unary: the Eigen specialisation's apply ------------------------------------------------------------------
        ##
        relative_file <-  "stan/math/prim/functor/apply_scalar_unary.hpp"
        text <-  paste0(paste(readLines(con = file.path(stan_math_path, relative_file), warn = FALSE),
                              collapse = "\n"), "\n")
        old <-  paste0("  static inline auto apply(const T& x) {\n",
                       "    return x.unaryExpr([](auto&& x) {\n",
                       "      return apply_scalar_unary<F, std::decay_t<decltype(x)>>::apply(x);\n",
                       "    });\n",
                       "  }")
        new <-  paste0("  static inline auto apply(const T& x) {\n",
                       "#ifdef NICOSTAN_AUTO_CHUNKING\n",
                       "    if constexpr (::nico::chunked_var::unary_hook<F, T>::takes_over) {\n",
                       "      return ::nico::chunked_var::unary_hook<F, T>::apply(x);\n",
                       "    } else {\n",
                       "#endif\n",
                       "    return x.unaryExpr([](auto&& x) {\n",
                       "      return apply_scalar_unary<F, std::decay_t<decltype(x)>>::apply(x);\n",
                       "    });\n",
                       "#ifdef NICOSTAN_AUTO_CHUNKING\n",
                       "    }\n",
                       "#endif\n",
                       "  }")
        n_found <-  lengths(regmatches(x = text, m = gregexpr(pattern = old, text = text, fixed = TRUE)))
        if (n_found != 1) stop("apply_scalar_unary.hpp: the Eigen apply was found ", n_found, " times, not once.")
        text <-  sub(pattern = old, replacement = new, x = text, fixed = TRUE)
        destination <-  file.path(overlay_path, relative_file)
        dir.create(path = dirname(destination), recursive = TRUE, showWarnings = FALSE)
        writeLines(text = fn_add_include_of_auto_chunking_hooks(text = text), con = destination, sep = "")
        total <-  total + 1L
        return(value_not_printed <- total)

}
##
## ---- Bundled BridgeStan runtime resolution for auto-chunking builds -----------------------------------------------------------------
##
#' Resolves the bundled BridgeStan directory used for auto-chunking compilation
#'
#' Returns either NicoStan's bundled BridgeStan runtime inside the installed package or a verified
#' NicoStan page-release runtime copy created inside NicoStan's own user cache from that bundle.
#' External BridgeStan or CmdStan paths are never accepted.
#'
#' @return Normalized path to the verified BridgeStan runtime directory.
#' @keywords internal
R_fn_resolve_auto_chunking_bridgestan_path <-  function() {

        bundled_dir <-  R_fn_bundled_bridgestan_path()
        cache_root <-  normalizePath(
              path = tools::R_user_dir(
                    package = "NicoStan",
                    which = "cache"),
              mustWork = FALSE)
        current_bs <-  tryCatch(
              utils::getFromNamespace(
                    x = "get_bridgestan_path",
                    ns = "bridgestan")(download = FALSE),
              error = function(condition) "")
        if (is.character(current_bs) && length(current_bs) == 1L && current_bs != "" && dir.exists(current_bs)) {

                current_norm <-  normalizePath(
                      path = current_bs,
                      mustWork = TRUE)
                cache_prefix <-  paste0(cache_root, "/")
                if (substr(current_norm, 1, nchar(cache_prefix)) == cache_prefix) {

                        bs_cpp <-  file.path(
                              current_norm,
                              "src",
                              "bridgestan.cpp")
                        if (file.exists(bs_cpp)) {

                                bs_lines <-  readLines(
                                      con = bs_cpp,
                                      warn = FALSE)
                                if (any(grepl(
                                          pattern = "NICOSTAN_BUNDLED_BRIDGESTAN_ABI",
                                          x = bs_lines,
                                          fixed = TRUE))) {

                                        return(current_norm)

                                }

                        }

                }

        }
        return(bundled_dir)

}


##
## ---- Compiler dependency file verification (Lock 3) ---------------------------------------------------------------------------------
##
#' Verifies that every Stan and BridgeStan header in a compiler depfile lies inside NicoStan
#'
#' Parses a GNU Make dependency file produced by -MMD and stops immediately if any included
#' stan/, bridgestan, or NicoStan header path resolves outside allowed_roots.
#'
#' @param dep_file Path to the generated .d dependency file.
#' @param allowed_roots Character vector of normalized root directories belonging to NicoStan.
#' @return Character vector of verified dependency paths, invisibly.
#' @keywords internal
R_fn_verify_auto_chunking_depfile <-  function(dep_file,
                                               allowed_roots,
                                               build_dir) {

        if (!file.exists(dep_file)) {
                stop(
                      "Auto-chunking include verification failed: compiler dependency file missing: ",
                      dep_file)
        }
        raw_lines <-  readLines(
              con = dep_file,
              warn = FALSE)
        joined <-  paste(
              raw_lines,
              collapse = "\n")
        joined <-  gsub(
              pattern = "\\\\\n",
              replacement = " ",
              x = joined,
              perl = TRUE)
        colon_pos <-  regexpr(
              pattern = ":[[:space:]]*",
              text = joined,
              perl = TRUE)
        if (colon_pos == -1L) {
                stop(
                      "Auto-chunking include verification failed: malformed dependency file: ",
                      dep_file)
        }
        deps_text <-  substr(
              x = joined,
              start = colon_pos + attr(colon_pos, "match.length"),
              stop = nchar(joined))
        tokens <-  strsplit(
              x = gsub("^\\s+|\\s+$", "", deps_text),
              split = "[[:space:]]+",
              perl = TRUE)[[1]]
        tokens <-  tokens[tokens != ""]
        if (length(tokens) == 0L) {
                stop(
                      "Auto-chunking include verification failed: empty dependency list in ",
                      dep_file)
        }
        normalized_roots <-  unique(unlist(sapply(
                     X = allowed_roots,
                     USE.NAMES = FALSE,
                     FUN = function(root_dir) {

                           root_norm <-  normalizePath(
                                 path = root_dir,
                                 mustWork = TRUE)
                           if (!endsWith(x = root_norm, suffix = "/")) {
                                 root_norm <-  paste0(root_norm, "/")
                           }
                           return(root_norm)

                     })))
        stan_or_bs_pattern <-  "(^|/)(stan|bridgestan|NicoStan)(/|$)|bridgestan[.](h|cpp)$|model_rng[.](hpp|cpp)$"
        violations <-  character(0)
        verified_paths <-  character(0)
        for (token in tokens) {

                resolved_token <-  if (substr(token, 1, 1) == "/") {
                      token
                } else {
                      file.path(build_dir, token)
                }
                dep_path <-  normalizePath(
                      path = resolved_token,
                      mustWork = FALSE)
                verified_paths <-  c(verified_paths, dep_path)
                if (!grepl(
                          pattern = stan_or_bs_pattern,
                          x = dep_path,
                          perl = TRUE)) {
                        next
                }
                inside_allowed <-  any(unlist(sapply(
                             X = normalized_roots,
                             USE.NAMES = FALSE,
                             FUN = function(prefix) {

                                   return(substr(dep_path, 1, nchar(prefix)) == prefix)

                             })))
                if (!inside_allowed) {
                        violations <-  c(violations, dep_path)
                }

        }
        if (length(violations) > 0L) {
                stop(
                      "Auto-chunking include verification blocked external Stan or BridgeStan headers outside NicoStan: ",
                      paste(
                            unique(violations),
                            collapse = ", "))
        }
        return(value_not_printed <- verified_paths)

}


##
## ---- Runtime shared library symbol and ABI check (Lock 4) ---------------------------------------------------------------------------
##
#' Verifies custom NicoStan symbols and ABI version on a compiled auto-chunking shared library
#'
#' Checks that required auto-chunking and bundled BridgeStan exports are present in the loaded
#' shared library and that both math and BridgeStan ABI version tags match expected_abi_version.
#' Stops immediately on any missing symbol or mismatch.
#'
#' @param model_so_file Path to the compiled model shared library (.so).
#' @param expected_abi_version Integer ABI version expected by this NicoStan package build.
#' @return The loaded DLLInfo object, invisibly.
#' @keywords internal
R_fn_verify_auto_chunking_library_abi <-  function(model_so_file,
                                                   expected_abi_version) {

        library_path <-  normalizePath(
              path = model_so_file,
              mustWork = TRUE)
        library_loaded <-  Filter(
              f = function(library_info) {

                    return(identical(
                          x = normalizePath(
                                path = library_info[["path"]],
                                mustWork = FALSE),
                          y = library_path))

              },
              x = getLoadedDLLs())
        ##
        ## ---- Before the library is loaded: every read of Stan's tape in it must go through a TLS descriptor, as in every
        ##      model library this package builds now. A library kept from an earlier build may have been made without
        ##      -mtls-dialect=gnu2, and each read of its tape is then a function call. On Linux x86-64 only, where the
        ##      build adds the flag. The file is read at every call, whether it is loaded already or not. The option holds
        ##      the size and the times of each file that passed, named by its path, only to stop where a library still
        ##      loaded has had its file replaced ---------------------------------------------------------------------------------
        ##
        libraries_that_passed <-  getOption("NicoStan.libraries_whose_tape_was_checked")
        information_of_the_file <-  file.info(library_path, extra_cols = FALSE)
        this_library <-  paste(sprintf("%.0f", information_of_the_file$size),
                               sprintf("%.9f", as.numeric(information_of_the_file$mtime)),
                               sprintf("%.9f", as.numeric(information_of_the_file$ctime)))
        names(this_library) <-  library_path
        is_an_entry_of_this_path <-  names(libraries_that_passed) == library_path
        if (length(library_loaded) > 0L && any(is_an_entry_of_this_path) &&
            !any(libraries_that_passed[is_an_entry_of_this_path] == this_library)) {
                stop("Auto-chunking library check: ", library_path,
                     " is no longer the file this R session loaded. Restart R, so that the new file is loaded.")
        }
        if (Sys.info()[["sysname"]] == "Linux" && Sys.info()[["machine"]] == "x86_64") {

                name_of_the_tape <-  "AutodiffStackSingleton[^[:space:]]*9instance_E"
                relocations <-  system2(command = "readelf",
                                        args = c("-Wr", shQuote(library_path)),
                                        stdout = TRUE)
                symbols <-  system2(command = "readelf",
                                    args = c("-Ws", shQuote(library_path)),
                                    stdout = TRUE)
                symbols_of_the_tape <-  grep(pattern = paste0("[[:space:]]TLS[[:space:]].*", name_of_the_tape, "$"),
                                             x = symbols,
                                             value = TRUE)
                if (!is.null(attr(relocations, "status")) || !is.null(attr(symbols, "status")) ||
                    length(symbols_of_the_tape) == 0L) {
                        stop("Auto-chunking library check: the thread-local symbol of Stan's tape could not be read in ",
                             library_path, ".")
                }
                fields <-  do.call(what = rbind,
                                   args = strsplit(x = gsub(pattern = "^[[:space:]]+",
                                                            replacement = "",
                                                            x = symbols_of_the_tape),
                                                   split = "[[:space:]]+"))
                ## (a tape bound inside the library has no name in its relocation, only its thread-local offset, in hex)
                offsets_of_the_tape <-  sub(pattern = "^0+([[:xdigit:]])",
                                            replacement = "\\1",
                                            x = tolower(fields[, 2L]))
                is_bound_in_the_library <-  fields[, 7L] != "UND"
                offsets_without_a_name <-  list()
                for (kind_of_relocation in c("R_X86_64_TLSDESC", "R_X86_64_TPOFF64")) {

                        lines_of_the_kind <-  grep(pattern = paste0("[[:space:]]", kind_of_relocation,
                                                                    "[[:space:]]+[[:xdigit:]]+[[:space:]]*$"),
                                                   x = relocations,
                                                   value = TRUE)
                        last_fields <-  sub(pattern = "^.*[[:space:]]([[:xdigit:]]+)[[:space:]]*$",
                                            replacement = "\\1",
                                            x = tolower(lines_of_the_kind))
                        offsets_without_a_name[[kind_of_relocation]] <-  sub(pattern = "^0+([[:xdigit:]])",
                                                                             replacement = "\\1",
                                                                             x = last_fields)

                }
                lines_that_name_the_tape <-  grep(pattern = name_of_the_tape,
                                                  x = relocations,
                                                  value = TRUE)
                lines_with_a_descriptor <-  grep(pattern = "[[:space:]]R_X86_64_TLSDESC[[:space:]]",
                                                 x = lines_that_name_the_tape,
                                                 value = TRUE)
                has_a_descriptor <-  is_bound_in_the_library &
                      offsets_of_the_tape %in% offsets_without_a_name[["R_X86_64_TLSDESC"]]
                for (s in seq_len(nrow(fields))) {

                        named_in_a_line <-  grepl(pattern = paste0(" ", fields[s, 8L], " "),
                                                  x = paste0(lines_with_a_descriptor, " "),
                                                  fixed = TRUE)
                        has_a_descriptor[s] <-  has_a_descriptor[s] || any(named_in_a_line)

                }
                if (length(lines_that_name_the_tape) != length(lines_with_a_descriptor) ||
                    any(is_bound_in_the_library &
                        offsets_of_the_tape %in% offsets_without_a_name[["R_X86_64_TPOFF64"]]) ||
                    !all(has_a_descriptor)) {
                        stop("Auto-chunking library check: ", library_path,
                             " does not read Stan's tape as a library built with -mtls-dialect=gnu2 does, the thread-local flag ",
                             "of the model libraries NicoStan builds. Keep a copy of this file if it is needed, then remove it and ",
                             "build the model again.")
                }
                options(NicoStan.libraries_whose_tape_was_checked = c(libraries_that_passed[!is_an_entry_of_this_path],
                                                                      this_library))

        }
        library_info <-  if (length(library_loaded) > 0L) {
              library_loaded[[1]]
        } else {
              dyn.load(x = library_path)
        }
        required_symbols <-  c(
              "nico_chunked_var_set",
              "nicostan_set_auto_chunking",
              "nicostan_bs_log_density_gradient_with_the_nuisance_block_first",
              "nicostan_bs_log_density_gradient_with_the_nuisance_block_first_R",
              "nicostan_bundled_math_abi_version_R",
              "nicostan_bundled_bridgestan_abi_version_R")
        for (symbol_name in required_symbols) {

                symbol_info <-  tryCatch(
                      getNativeSymbolInfo(
                            name = symbol_name,
                            PACKAGE = library_info),
                      error = function(condition) NULL)
                if (is.null(symbol_info)) {
                        stop(
                              "Auto-chunking ABI check failed for ",
                              library_path,
                              ": missing required symbol '",
                              symbol_name,
                              "'. Recompile the model using NicoStan's bundled Stan Math and BridgeStan.")
                }

        }
        math_abi_res <-  .C(
              getNativeSymbolInfo(
                    name = "nicostan_bundled_math_abi_version_R",
                    PACKAGE = library_info),
              abi_version = integer(1L))
        if (!identical(
                  x = as.integer(math_abi_res$abi_version),
                  y = as.integer(expected_abi_version))) {
                stop(
                      "Auto-chunking math ABI mismatch for ",
                      library_path,
                      ": expected version ",
                      as.integer(expected_abi_version),
                      ", got ",
                      paste(math_abi_res$abi_version, collapse = ", "),
                      ".")
        }
        bs_abi_res <-  .C(
              getNativeSymbolInfo(
                    name = "nicostan_bundled_bridgestan_abi_version_R",
                    PACKAGE = library_info),
              abi_version = integer(1L))
        if (!identical(
                  x = as.integer(bs_abi_res$abi_version),
                  y = as.integer(expected_abi_version))) {
                stop(
                      "Auto-chunking BridgeStan ABI mismatch for ",
                      library_path,
                      ": expected version ",
                      as.integer(expected_abi_version),
                      ", got ",
                      paste(bs_abi_res$abi_version, collapse = ", "),
                      ".")
        }
        return(value_not_printed <- library_info)

}


##
## ---- The make arguments of an auto-chunking build, for the BridgeStan runtime at bridgestan_path -----------------------------------
##
#' The make arguments that switch auto-chunking on in a BridgeStan build
#'
#' The make arguments given, with one INC_FIRST (NicoStan's bundled Stan Math tree first, then
#' NicoStan's headers, the INC_FIRST given and bundled BridgeStan's Stan headers) and one CPPFLAGS
#' (-DNICOSTAN_AUTO_CHUNKING, -DNICOSTAN_CHUNK_FORMULAS, -DNICOSTAN_NUISANCE_INPUT_ENABLED when
#' NicoStan holds the nuisance blocks, the forced include of storage_of_a_vector_of_var.hpp, then
#' the CPPFLAGS given): make keeps only the last of each.
#'
#' @param bridgestan_path The BridgeStan runtime the model is built with.
#' @param make_args The make arguments of the build.
#' @param nuisance_input TRUE when NicoStan holds the nuisance blocks (their values read from its own array).
#' @return A character vector of make arguments.
#' @keywords internal
R_fn_auto_chunking_make_args <-  function(bridgestan_path,
                                          make_args,
                                          nuisance_input) {

        headers_of_auto_chunking <-  fn_file_of_the_one_NicoStan_install(
              "include_of_auto_chunking",
              package = "NicoStan",
              mustWork = TRUE)
        bundled_tree <-  normalizePath(
              path = file.path(
                    headers_of_auto_chunking,
                    "tree"),
              mustWork = TRUE)
        ##
        ## ---- No library is built from a tree whose engine makes a container fresh during sampling: an arena_matrix or a
        ##      std::vector made with a run-time size, or a new_vars_of_a_chunk / new_row_vars_of_a_chunk made. The whole
        ##      tree is read at every build, whoever wrote a line and by whatever route, comments left out; the build stops
        ##      naming every line.
        ##
        files_of_the_engine <-  c(list.files(path = file.path(bundled_tree, "NicoStan", "auto_chunking_in_var"),
                                             pattern = "[.]hpp$",
                                             full.names = TRUE),
                                  list.files(path = file.path(bundled_tree, "NicoStan", "auto_chunking_in_var", "functions"),
                                             pattern = "[.]hpp$",
                                             full.names = TRUE))
        forms_made_fresh_during_sampling <-  c("\\barena_matrix<[^;{}]*?>\\s+\\w+\\s*\\((?!\\s*\\))[^;{}]*\\)\\s*;",
                                               "\\bstd::vector<[^;{}]*?>\\s+\\w+\\s*\\((?!\\s*\\))(?![^;{}]*\\b(?:const|typename)\\b)[^;{}]*\\)\\s*;",
                                               "\\bnew_(?:row_)?vars_of_a_chunk\\s+\\w+\\s*\\((?!\\s*\\))")
        lines_made_fresh_during_sampling <-  character(0)
        for (file_of_the_engine in files_of_the_engine) {
              lines_of_the_file <-  readLines(con = file_of_the_engine,
                                              warn = FALSE)
              text_of_the_file <-  paste(lines_of_the_file,
                                         collapse = "\n")
              ## (comments blanked, their newlines kept, so every line number stays the file's own; one pattern, so a
              ##  "/*" inside a "//" comment, or a "//" inside a "/* */" comment, is read as the comment it sits in)
              comments <-  gregexpr(pattern = "(?s)//[^\n]*|/\\*.*?\\*/",
                                    text = text_of_the_file,
                                    perl = TRUE)
              regmatches(text_of_the_file, comments) <-  lapply(regmatches(text_of_the_file, comments),
                                                                function(comment) gsub("[^\n]", " ", comment))
              for (form in forms_made_fresh_during_sampling) {
                    found <-  gregexpr(pattern = form,
                                       text = text_of_the_file,
                                       perl = TRUE)[[1]]
                    if (found[1] < 0) next
                    for (start in as.integer(found)) {
                          text_before <-  substr(text_of_the_file, 1, start)
                          number_of_the_line <-  1 + lengths(regmatches(text_before, gregexpr("\n", text_before)))
                          lines_made_fresh_during_sampling <-  c(lines_made_fresh_during_sampling,
                                                                 paste0(basename(file_of_the_engine), ":", number_of_the_line, ": ",
                                                                        sub("^\\s+", "", lines_of_the_file[number_of_the_line])))
                    }
              }
        }
        if (length(lines_made_fresh_during_sampling) > 0) {
              stop(paste0("This auto-chunking tree (", bundled_tree, ") makes ",
                          length(lines_made_fresh_during_sampling),
                          " container(s) fresh during sampling, so no library is built from it. Each must be carved from ",
                          "the workspace made once before sampling (or stopped by name):\n",
                          paste(lines_made_fresh_during_sampling, collapse = "\n")))
        }
        NicoStan_include <-  normalizePath(
              path = fn_file_of_the_one_NicoStan_install(
                    "include",
                    package = "NicoStan",
                    mustWork = TRUE),
              mustWork = TRUE)
        bundled_math_version_file <-  file.path(
              bundled_tree,
              "stan",
              "math",
              "version.hpp")
        if (!file.exists(bundled_math_version_file)) {
                stop(
                      "Bundled NicoStan Stan Math version sentinel missing: ",
                      bundled_math_version_file)
        }
        bundled_math_version_lines <-  readLines(
              con = bundled_math_version_file,
              warn = FALSE)
        if (!any(grepl(
                  pattern = "#define NICOSTAN_BUNDLED_MATH_ABI 1",
                  x = bundled_math_version_lines,
                  fixed = TRUE))) {
                stop(
                      "Bundled Stan Math header lacks NICOSTAN_BUNDLED_MATH_ABI sentinel: ",
                      bundled_math_version_file)
        }
        bundled_bs_cpp <-  file.path(
              bridgestan_path,
              "src",
              "bridgestan.cpp")
        if (!file.exists(bundled_bs_cpp) ||
            !any(grepl(
                  pattern = "NICOSTAN_BUNDLED_BRIDGESTAN_ABI",
                  x = readLines(
                        con = bundled_bs_cpp,
                        warn = FALSE),
                  fixed = TRUE))) {
                stop(
                      "BridgeStan source is not NicoStan's bundled bridgestan.cpp: ",
                      bundled_bs_cpp)
        }
        versions_of_the_runtime <-  c(
              grep(
                    pattern = "^#define STAN_(MAJOR|MINOR|PATCH) ",
                    value = TRUE,
                    x = readLines(
                          con = file.path(
                                bridgestan_path,
                                "stan",
                                "src",
                                "stan",
                                "version.hpp"),
                          warn = FALSE)),
              grep(
                    pattern = "^#define STAN_MATH_(MAJOR|MINOR|PATCH) ",
                    value = TRUE,
                    x = bundled_math_version_lines))
        versions_of_the_headers <-  readLines(
              con = file.path(
                    headers_of_auto_chunking,
                    "versions_of_Stan_and_Stan_Math.txt"),
              warn = FALSE)
        if (!identical(
                  x = versions_of_the_runtime,
                  y = versions_of_the_headers)) {
                stop(
                      "The headers of auto-chunking are made for ",
                      paste(versions_of_the_headers, collapse = "; "),
                      "; the runtime ",
                      bridgestan_path,
                      " has ",
                      paste(versions_of_the_runtime, collapse = "; "))
        }
        ##
        ## ---- One INC_FIRST and one CPPFLAGS: bundled NicoStan Stan Math first, then those given ------------------------------------
        ##
        arguments <-  as.character(unlist(make_args))
        value_given <-  function(key) {

                given <-  sub(
                      pattern = paste0("^", key, "="),
                      replacement = "",
                      x = grep(
                            pattern = paste0("^", key, "="),
                            x = arguments,
                            value = TRUE))
                return(sub(
                      pattern = "^(['\"])(.*)\\1$",
                      replacement = "\\2",
                      x = given,
                      perl = TRUE))

        }
        ##
        ## ---- The flags of every build on this CPU, the same as real stock's (fn_compiler_flags_of_every_build_on_this_CPU,
        ##      R_fn_build_library_of_Stan_model_for_layout_timings.R:41-50: -fno-math-errno -fno-signed-zeros
        ##      -fno-trapping-math -DNDEBUG -DBOOST_DISABLE_ASSERTS with the instruction-set flags). This build runs in
        ##      NicoStan's bundled BridgeStan, which has no make/local, so the CXXFLAGS_OPTIM given are the whole of its
        ##      flags: a build record written before those flags were recorded (-O3 -march=native alone) left every
        ##      assert and errno check in the engine's chunk loops (160 __assert_fail call sites in one function
        ##      library, none in its stock library). Whenever -DNDEBUG is missing, this CPU's flags are added after
        ##      the flags given, which are kept (the thread-local flag of the tape among them) -----------------------
        ##
        flags_given <-  value_given(key = "CXXFLAGS_OPTIM")
        if (!any(grepl(pattern = "-DNDEBUG", x = flags_given, fixed = TRUE))) {
              arguments <-  c(arguments[!grepl(pattern = "^CXXFLAGS_OPTIM=", x = arguments)],
                              paste0("CXXFLAGS_OPTIM='",
                                     paste(c(flags_given, fn_compiler_flags_of_every_build_on_this_CPU()$compiler_flags),
                                           collapse = " "),
                                     "'"))
        }
        ##
        ## ---- The thread-local flag of the tape, as in every stock library (R_fn_bridge_memory.R:25-56). A builder that calls
        ##      this function with the make arguments of a saved record never passes through
        ##      R_fn_bridge_memory_compile_options(), which adds it to the others, and its libraries were built without
        ##      it. Arguments that hold a thread-local flag already are left as they are --------------------------
        ##
        arguments <-  R_fn_bridge_memory_add_the_thread_local_flag_of_the_tape(make_args = arguments)
        inc_first <-  paste(
              c(
                    "-I", bundled_tree,
                    "-I", NicoStan_include,
                    value_given(key = "INC_FIRST"),
                    "-I", normalizePath(
                          path = file.path(bridgestan_path, "stan", "src"),
                          mustWork = TRUE),
                    "-I", normalizePath(
                          path = file.path(bridgestan_path, "stan", "lib", "rapidjson_1.1.0"),
                          mustWork = TRUE)),
              collapse = " ")
        cppflags <-  paste(
              c(
                    "-DNICOSTAN_AUTO_CHUNKING",
                    "-DNICOSTAN_CHUNK_FORMULAS",
                    if (nuisance_input) "-DNICOSTAN_NUISANCE_INPUT_ENABLED",
                    "-include NicoStan/auto_chunking_in_var/storage_of_a_vector_of_var.hpp",
                    value_given(key = "CPPFLAGS")),
              collapse = " ")
        return(c(
              "STAN_THREADS=true",
              arguments[!grepl(
                    pattern = "^(STAN_THREADS|INC_FIRST|CPPFLAGS|NICOSTAN_AUTO_CHUNKING)=",
                    x = arguments)],
              "NICOSTAN_AUTO_CHUNKING=true",
              paste0("INC_FIRST='", inc_first, "'"),
              paste0("CPPFLAGS='", cppflags, "'")))

}
##
## ---- The auto-chunking library of a Stan file: stanc's own C++ of the file, built with auto-chunking on ----------------------------
##
#' Builds the auto-chunking library of a Stan model file
#'
#' Translates the Stan model with NicoStan's bundled stanc, compiles with external Stan environment
#' variables cleared and -MMD dependency generation enabled, verifies every included Stan and
#' BridgeStan header lies inside NicoStan, and verifies runtime ABI exports on the resulting .so.
#'
#' @param model_file The model's Stan file.
#' @param stanc_args The stanc arguments of the build.
#' @param make_args The make arguments of the build.
#' @param bridgestan_path The BridgeStan runtime the model is built with.
#' @return The path of the library.
#' @keywords internal
R_fn_build_auto_chunking_library <-  function(model_file,
                                              stanc_args,
                                              make_args,
                                              bridgestan_path) {

        library_file <-  R_fn_library_of_Stan_model_file(
              model_file = model_file,
              auto_chunking = TRUE)
        if (file.exists(library_file)) {
                R_fn_verify_auto_chunking_library_abi(
                      model_so_file = library_file,
                      expected_abi_version = 2L)
                return(library_file)
        }
        bridgestan_norm <-  normalizePath(
              path = bridgestan_path,
              mustWork = TRUE)
        bundled_stanc <-  normalizePath(
              path = file.path(
                    R_fn_bundled_bridgestan_path(),
                    "bin",
                    if (identical(x = .Platform$OS.type, y = "windows")) "stanc.exe" else "stanc"),
              mustWork = TRUE)
        pkg_root <-  normalizePath(
              path = fn_file_of_the_one_NicoStan_install(
                    package = "NicoStan",
                    mustWork = TRUE),
              mustWork = TRUE)
        ##
        ## ---- Clear external Stan and compiler include environment variables during compilation -------------------------------------
        ##
        cleared_env_vars <-  c(
              "CMDSTAN",
              "BRIDGESTAN",
              "STAN_MATH",
              "STAN_SRC",
              "STANC",
              "CPATH",
              "CPLUS_INCLUDE_PATH",
              "C_INCLUDE_PATH",
              "OBJC_INCLUDE_PATH")
        saved_env_vals <-  Sys.getenv(
              x = cleared_env_vars,
              unset = NA_character_)
        tryCatch({
            Sys.unsetenv(x = cleared_env_vars)
            stanc_flags <-  paste0(
                  "STANCFLAGS=\"",
                  paste(
                        "--include-paths=.",
                        paste(
                              unlist(stanc_args),
                              collapse = " ")),
                  "\"")
            stanc_make_arg <-  paste0("STANC=", bundled_stanc)
            args_vec <-  as.character(unlist(make_args))
            args_vec <-  c("STAN_THREADS=true", args_vec[!grepl(pattern = "^STAN_THREADS=", x = args_vec)])
            ##
            ## ---- Inject -MMD into CPPFLAGS so the compiler emits exact .d header lists -------------------------------------------------
            ##
            cppflags_idx <-  grep(
                  pattern = "^CPPFLAGS=",
                  x = args_vec)
            if (length(cppflags_idx) > 0L) {
                    last_idx <-  cppflags_idx[length(cppflags_idx)]
                    val <-  sub(
                          pattern = "^CPPFLAGS=",
                          replacement = "",
                          x = args_vec[last_idx])
                    val <-  sub(
                          pattern = "^(['\"])(.*)\\1$",
                          replacement = "\\2",
                          x = val,
                          perl = TRUE)
                    if (!grepl(
                              pattern = "(^|[[:space:]])-MMD($|[[:space:]])",
                              x = val,
                              perl = TRUE)) {
                            val <-  paste(val, "-MMD")
                    }
                    args_vec[last_idx] <-  paste0("CPPFLAGS='", val, "'")
            } else {
                    args_vec <-  c(args_vec, "CPPFLAGS='-MMD'")
            }
            ##
            ## ---- The BridgeStan object of the engine installed now: its name carries the engine's fingerprint, so an object
            ##      compiled from an older engine (make tracks only BridgeStan's own .cpp and .h files) is never linked -------
            ##
            if (!grepl(pattern = "_auto_chunking_on_engine_[0-9a-f]+_model[.]so$", x = library_file)) {
                    stop(paste0("The auto-chunked library ", library_file, " has no fingerprint of its engine in its ",
                                "name (R_fn_library_of_Stan_model_file gives <stem>_auto_chunking_on_engine_<hex>",
                                "_model.so)."))
            }
            fingerprint_of_the_engine <-  sub(pattern = "^.*_auto_chunking_on_engine_([0-9a-f]+)_model[.]so$",
                                              replacement = "\\1",
                                              x = library_file)
            ## (a held build, -DNICOSTAN_NUISANCE_INPUT_ENABLED, compiles BridgeStan's own code another way
            ##  (bridgestan.cpp :629-671: the block's gradient straight into grad), so its object has a name of its own
            ##  and is never linked into a build that is not held, nor the other way round)
            name_of_a_held_object <-  ""
            if (any(grepl(pattern = "NICOSTAN_NUISANCE_INPUT_ENABLED", x = args_vec, fixed = TRUE))) {
                    name_of_a_held_object <-  "_nuisance_input"
            }
            args_vec <-  c(args_vec, paste0("STAN_FLAG_AUTO_CHUNKING=_auto_chunking_engine_",
                                            fingerprint_of_the_engine,
                                            name_of_a_held_object))
            model_cpp_file <-  paste0(
                  tools::file_path_sans_ext(normalizePath(
                        path = model_file,
                        mustWork = TRUE)),
                  ".hpp")
            stanc_status <-  system2(
                  command = "make",
                  args = c(
                        "-C", bridgestan_norm,
                        stanc_make_arg,
                        args_vec,
                        stanc_flags,
                        model_cpp_file))
            if (stanc_status != 0L || !file.exists(model_cpp_file)) {
                    stop("stanc failed on ", model_file)
            }
            cpp_file <-  sub(
                  pattern = "_model[.]so$",
                  replacement = ".hpp",
                  x = library_file)
            if (!all(file.copy(
                  from = model_cpp_file,
                  to = cpp_file,
                  overwrite = TRUE))) stop("file.copy( from = model_cpp_file, to = cpp_file, overwrite = TRUE) is not TRUE")
            dep_file <-  sub(
                  pattern = "_model[.]so$",
                  replacement = ".d",
                  x = library_file)
            make_status <-  system2(
                  command = "make",
                  args = c(
                        "-C", bridgestan_norm,
                        stanc_make_arg,
                        args_vec,
                        stanc_flags,
                        library_file))
            if (make_status != 0L || !file.exists(library_file)) {
                    stop("make failed for ", library_file)
            }
            ##
            ## ---- Lock 3: verify every Stan and BridgeStan header in the .d file belongs to NicoStan ------------------------------------
            ##
            allowed_roots <-  unique(c(
                  pkg_root,
                  bridgestan_norm))
            R_fn_verify_auto_chunking_depfile(
                  dep_file = dep_file,
                  allowed_roots = allowed_roots,
                  build_dir = bridgestan_norm)
            ##
            ## ---- Lock 4: verify custom symbols and ABI versions on the compiled shared library -----------------------------------------
            ##
            R_fn_verify_auto_chunking_library_abi(
                  model_so_file = library_file,
                  expected_abi_version = 2L)
            return(library_file)
        }, finally = {
                for (var_name in cleared_env_vars) {
                        prev_val <-  saved_env_vals[[var_name]]
                        if (is.na(prev_val)) {
                                Sys.unsetenv(x = var_name)
                        } else {
                                restore_list <-  list(prev_val)
                                names(restore_list) <-  var_name
                                do.call(
                                      what = Sys.setenv,
                                      args = restore_list)
                        }
                }
        })
}
##
## ---- N and N_chunks of auto-chunking, for one phase --------------------------------------------------------------------------------
##
#' Gives auto-chunking its N and N_chunks for the coming phase
#'
#' Calls the library's nicostan_set_auto_chunking(N, N_chunks) once after verifying runtime ABI
#' exports, before a phase starts and whilst no chain runs.
#'
#' @param model_so_file The auto-chunking library of the model.
#' @param N The model's N (the data's N).
#' @param N_chunks The phase's number of chunks, as NicoStan has it for that phase.
#' @param bytes_of_one_chunk The bytes of one chunk from the calculator, M_bytes_per_chain / N_chunks; Inf only at one
#'   chunk before M is measured.
#' @return NULL, invisibly.
#' @keywords internal
R_fn_set_N_and_N_chunks_of_auto_chunking <-  function(model_so_file,
                                                      N,
                                                      N_chunks,
                                                      bytes_of_one_chunk) {

        if (!is.numeric(N) || length(N) != 1L || !is.finite(N) || N < 0 || N != round(N)) {
                stop("auto-chunking: N must be one whole number, not ", paste(N, collapse = ", "), ".")
        }
        if (!is.numeric(N_chunks) || length(N_chunks) != 1L || !is.finite(N_chunks) || N_chunks < 1 ||
            N_chunks != round(N_chunks)) {
                stop("auto-chunking: N_chunks must be one positive whole number, not ",
                     paste(N_chunks, collapse = ", "),
                     " (the phase's chunk count NicoStan holds).")
        }
        ## (the bytes of one chunk from the calculator, M_bytes_per_chain / N_chunks (R_fn_compute_initial_N_chunks.R :620,
        ##  bytes_per_chunk_at_N_chunks): every chunk of every function is cut from them, never from N. Inf only at one
        ##  chunk, before M is measured: the one chunk is the whole vector there, and the engine counts Inf as not set)
        if (!(is.numeric(bytes_of_one_chunk) && length(bytes_of_one_chunk) == 1L && !is.na(bytes_of_one_chunk) &&
              bytes_of_one_chunk > 0 && (is.finite(bytes_of_one_chunk) || N_chunks == 1))) {
                stop("auto-chunking: the bytes of one chunk (M_bytes_per_chain / N_chunks) must be one positive finite number at more than one chunk, not ",
                     paste(bytes_of_one_chunk, collapse = ", "), " at N_chunks = ", N_chunks, ".")
        }
        library_info <-  R_fn_verify_auto_chunking_library_abi(
              model_so_file = model_so_file,
              expected_abi_version = 2L)
        ## (NAOK = TRUE: the Inf sent at one chunk before M is measured passes to the setter, which counts it as not set)
        .C(getNativeSymbolInfo(name = "nicostan_set_chunk_budget_bytes", PACKAGE = library_info),
           as.double(bytes_of_one_chunk),
           NAOK = TRUE)
        ## (nico_chunked_var_set: N and N_chunks, and auto-chunking on whatever N is; nicostan_set_auto_chunking is the
        ##  on and off switch of the check of every derivative alone)
        .C(
              getNativeSymbolInfo(
                    name = "nico_chunked_var_set",
                    PACKAGE = library_info),
              as.integer(N),
              as.integer(N_chunks))
        return(value_not_printed <- NULL)

}




##
## ---- N and N_chunks of auto-chunking, for one timed candidate of the chunk count pickers -------------------------------------------
##
#' Gives an auto-chunking library the N and N_chunks of one timed candidate
#'
#' Nothing is done when the library of init_object is not built with auto_chunking = TRUE.
#'
#' @param init_object The model's initialisation object.
#' @param N The model's N (the data's N).
#' @param N_chunks The candidate's number of chunks.
#' @return TRUE when the library is an auto-chunking library, FALSE otherwise, invisibly.
#' @keywords internal
fn_set_the_chunks_of_auto_chunking_of_the_library <-  function(init_object,
                                                               N,
                                                               N_chunks) {

        if (!isTRUE(init_object$auto_chunking)) return(value_not_printed <- FALSE)
        ## (M_bytes_per_chain of this library and N, set on init_object where it is measured; NULL before that, at one
        ##  chunk only: the bytes are then Inf, not set)
        M_bytes_per_chain <-  init_object$M_bytes_per_chain_of_auto_chunking
        R_fn_set_N_and_N_chunks_of_auto_chunking(model_so_file       = init_object$model_so_file,
                                                 N                   = N,
                                                 N_chunks            = N_chunks,
                                                 bytes_of_one_chunk  = if (is.null(M_bytes_per_chain)) Inf else
                                                                             M_bytes_per_chain / N_chunks)
        return(value_not_printed <- TRUE)

}




##
## ---- N and N_chunks of auto-chunking for a measurement in a fresh process ----------------------------------------------------------
##
#' N and N_chunks of an auto-chunking library, for a child process to set itself
#'
#' A process-wide setting made in this process is not seen by a fresh child process, so the child is given N and
#' N_chunks and sets them before its gradient.
#'
#' @param init_object The model's initialisation object (NULL: not known).
#' @param N The model's N (the data's N).
#' @param N_chunks The number of chunks of the child's data (1 for the data as one piece).
#' @return c(N, N_chunks) when the library is built with auto_chunking = TRUE, NULL otherwise.
#' @keywords internal
fn_N_and_N_chunks_of_auto_chunking_or_NULL <-  function(init_object,
                                                        N,
                                                        N_chunks) {

        if (!isTRUE(init_object$auto_chunking)) return(NULL)
        return(c(N, N_chunks))

}




##
## ---- The size of the nuisance block of an auto-chunking library, for the gradient call with the nuisance block first ---------------
##
#' The n_nuisance of the gradient call of an auto-chunking library with its nuisance block first
#'
#' A library built with auto_chunking = TRUE whose nuisance blocks are its first unconstrained values takes the
#' whole theta in nicostan_bs_log_density_gradient_with_the_nuisance_block_first_R(), as NicoStan's sampler calls
#' it; every timing and memory measurement of the library calls it the same way.
#'
#' @param init_object The model's initialisation object (NULL: not known).
#' @return init_object$n_nuisance when the library is built with auto_chunking = TRUE, 0 otherwise, and 0 for a
#'   library in NicoStan's nuisance-block form or one that holds no nuisance block (as NicoStan's sampler).
#' @keywords internal
fn_n_nuisance_of_a_regular_library_of_auto_chunking_or_0 <-  function(init_object) {

        if (!isTRUE(init_object$auto_chunking) || is.null(init_object$n_nuisance)) return(0)
        ## (a library that holds no nuisance block has its nuisance values as ordinary nodes, and a library in
        ##  NicoStan's nuisance-block form reads them from NicoStan, so its own unconstrained size has no
        ##  nuisance block in it (every auto-chunked library also exports the gradient call of that form):
        ##  neither takes the call with the nuisance block first, as in NicoStan's sampler)
        if (R_fn_model_library_holds_no_nuisance_block(model_library = init_object$model_so_file)) return(0)
        ## (the main blocks of more than 48 values that auto-chunking holds in chunks, declared right after the
        ##  nuisance blocks, are held in the same gradient call: its held values are both, as lp_grad_model_selector.hpp
        ##  gives the sampler's gradient call n_nuisance + n_held_in_chunks_main)
        n_held_in_chunks_main <-  init_object$Model_args_as_Rcpp_List$n_held_in_chunks_main
        if (is.null(n_held_in_chunks_main)) n_held_in_chunks_main <-  0
        # if (init_object$bs_model$param_unc_num() == init_object$n_params_main) return(0)
        # return(init_object$n_nuisance)
        bs_tok <-  paste(Sys.getpid(), tempdir(), sep = "|")
        bs_cand <-  init_object$bs_model
        bs_lib <-  if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$lib_name, error = function(e) NULL) else NULL
        bs_ptr <-  if (inherits(bs_cand, "StanModel")) tryCatch(bs_cand$.__enclos_env__$private$model, error = function(e) NULL) else NULL
        bs_live_ok <-  inherits(bs_cand, "StanModel") &&
                       identical(attr(bs_cand, ".nicostan_session_token", exact = TRUE), bs_tok) &&
                       is.raw(bs_ptr) && (length(bs_ptr) == 8L) && !all(bs_ptr == as.raw(0L)) &&
                       is.character(bs_lib) && (length(bs_lib) == 1L) && is.loaded("bs_model_construct_R", PACKAGE = bs_lib)
        bs_model_live <-  if (bs_live_ok) {
              bs_cand
        } else {
              bs_json_fp <-  init_object$json_file_path
              if (is.null(bs_json_fp) || identical(bs_json_fp, "")) bs_json_fp <-  init_object$Model_args_as_Rcpp_List$json_file_path
              bs_so_fp <-  init_object$model_so_file
              if (is.null(bs_so_fp) || identical(bs_so_fp, "")) bs_so_fp <-  init_object$Model_args_as_Rcpp_List$model_so_file
              bs_rebuilt <-  R_fn_create_BridgeStan_model(lib = bs_so_fp,
                                                          data = bs_json_fp,
                                                          seed = 123L,
                                                          stanc_args = NULL,
                                                          make_args = NULL,
                                                          auto_chunking = isTRUE(init_object$auto_chunking))
              attr(bs_rebuilt, ".nicostan_session_token") <-  bs_tok
              bs_rebuilt
        }
        n_unc_bs <-  bs_model_live$param_unc_num()
        if ((n_unc_bs == init_object$n_params_main) && (n_held_in_chunks_main == 0)) return(0)
        if (n_unc_bs == init_object$n_params_main) return(n_held_in_chunks_main)
        return(init_object$n_nuisance + n_held_in_chunks_main)

}
