args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript independent_checks.R predictions.csv.gz output.csv")
pred <- read.csv(gzfile(args[[1]]), stringsAsFactors = FALSE)
pred <- subset(pred, model == "logistic_regression")
auc_rank <- function(y, p) {
  n1 <- sum(y == 1); n0 <- sum(y == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  (sum(rank(p)[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
groups <- split(pred, pred$split)
out <- do.call(rbind, lapply(names(groups), function(nm) {
  d <- groups[[nm]]
  data.frame(split = nm, n = nrow(d), defaults = sum(d$actual), observed_rate = mean(d$actual),
             mean_pd = mean(d$pd), auc = auc_rank(d$actual, d$pd),
             gini = 2 * auc_rank(d$actual, d$pd) - 1,
             brier = mean((d$actual - d$pd)^2), ecl_predicted = sum(d$ecl),
             ecl_realised_proxy = sum(d$actual * d$lgd * d$ead))
}))
write.csv(out, args[[2]], row.names = FALSE)
cat("Independent R rank-AUC, Gini, Brier, and ECL summaries written.\n")
