# Q3a: how far each reader's written text diverges from the text they read.
# The text a reader writes is the next reader's stimulus in the same chain, so
# divergence = 1 - cosine(read, written) is defined for chain positions 1-6.
# Embeddings: Tanay's BAAI/bge-small-en-v1.5 embeddings of every stimulus
# (Mega-Analysis/participant_embeddings.rds, rows = rbind of the four
# meta_analysis CSVs, exactly as in "Mediation Analyses.R").
# Usage (from the R/ folder):
#   Rscript q3a_divergence.R <Tanay-Data-dir> <out-dir> [embeddings.csv]
# The optional CSV (one row per text, 384 columns) replaces the .rds if given.
suppressMessages({library(sandwich); library(lmtest)})
args <- commandArgs(TRUE)
tanay <- if (length(args) > 0) args[1] else "../../../Tanay Data"
out_dir <- if (length(args) > 1) args[2] else "."

# --- embeddings, aligned with the meta-analysis rows ---
meta <- do.call(rbind, lapply(c("study1", "study2", "study3", "Study4"), function(s)
  read.csv(file.path(tanay, "Mega-Analysis", sprintf("meta_analysis_%sdata.csv", s)))[,
    c("study_num", "chain", "chain_position")]))
if (length(args) > 2) {
  E <- as.matrix(read.csv(args[3], header = FALSE))
} else {
  emb <- readRDS(file.path(tanay, "Mega-Analysis", "participant_embeddings.rds"))
  tib <- emb$texts[[1]]
  E <- as.matrix(tib[, grep("^Dim", names(tib))])
}
stopifnot(nrow(E) == nrow(meta))
E <- E / sqrt(rowSums(E^2))
meta$key <- paste(meta$study_num, meta$chain, meta$chain_position)

# --- participant data (same corrections as src/preprocess.py) ---
read_study <- function(s) {
  d <- read.csv(file.path(tanay, "data", sprintf("Study%d_Data.csv", s)))
  if (s == 2) d <- d[d$chain != 119, ]
  age <- suppressWarnings(as.numeric(d$Age.Screener)); age[age == 300] <- 30
  yes <- function(x) as.numeric(x %in% c("Strongly agree", "Somewhat agree"))
  data.frame(study = s, chain = d$chain, gen = d$gen,
             cond = if (s == 2) d$prompt else d$motivation,
             age = age, past_dx = as.numeric(d$Past_MH_diagnosis == "Yes"),
             V = yes(d$Other.Diagnosis.Qs_1), S = yes(d$Self.Diagnosis.Q_1),
             P = suppressWarnings(as.numeric(d$Q_Prevalence.Rate)))
}
x <- rbind(read_study(2), read_study(3))
x$age_group <- cut(x$age, c(0, 34, 49, 200), labels = c("18-34", "35-49", "50+"))
row_in  <- match(paste0("exp", x$study, " ", x$chain, " ", x$gen), meta$key)
row_out <- match(paste0("exp", x$study, " ", x$chain, " ", x$gen + 1), meta$key)
stopifnot(!anyNA(row_in))
x$sim <- NA_real_; ok <- !is.na(row_out)
x$sim[ok] <- rowSums(E[row_in[ok], ] * E[row_out[ok], ])
x$div <- 1 - x$sim
x$chain_id <- paste(x$study, x$chain)
write.csv(x, file.path(out_dir, "q3_divergence_by_reader.csv"), row.names = FALSE)

# --- do subgroups diverge differently? (chain-clustered standard errors) ---
w <- x[!is.na(x$div), ]
w$age_group <- relevel(w$age_group, ref = "35-49")
fit_one <- function(data, with_gen) {
  f <- if (with_gen) div ~ age_group + past_dx + factor(gen) + interaction(study, cond)
       else div ~ age_group + past_dx + interaction(study, cond)
  m <- lm(f, data)
  ct <- coeftest(m, vcov = vcovCL(m, cluster = ~chain_id))
  ct[grep("age_group|past_dx", rownames(ct)), , drop = FALSE]
}
cat("Divergence by subgroup, all positions (n =", nrow(w), ")\n"); print(fit_one(w, TRUE), digits = 3)
cat("\nPosition 1 only (n =", sum(w$gen == 1), ")\n"); print(fit_one(w[w$gen == 1, ], FALSE), digits = 3)
grp <- rbind(
  data.frame(group = "All", w[, c("gen", "div")]),
  data.frame(group = as.character(w$age_group), w[, c("gen", "div")]),
  data.frame(group = ifelse(w$past_dx == 1, "Past diagnosis", "No past diagnosis"), w[, c("gen", "div")]))
grp$position <- ifelse(grp$gen == 1, "Position 1", "Positions 2-6")
summ <- aggregate(div ~ group + position, grp, function(v) c(mean = mean(v), se = sd(v) / sqrt(length(v)), n = length(v)))
summ <- do.call(data.frame, summ)
write.csv(summ, file.path(out_dir, "q3_divergence_summary.csv"), row.names = FALSE)
print(summ, digits = 3)
