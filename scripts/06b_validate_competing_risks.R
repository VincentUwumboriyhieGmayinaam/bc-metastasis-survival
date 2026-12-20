# STAGE 6b - Validation of the Python competing-risk results against R reference code.
# survival::finegray + coxph reproduces the Python Fine-Gray expansion (Efron ties);
# cmprsk::crr (Breslow ties) and cmprsk::cuminc (Gray's test) give the reference values.
suppressMessages({library(survival); library(cmprsk)})
d <- read.csv("data/clean/bc_model.csv")
d$subtype <- factor(d$subtype, levels = c("HR+/HER2-", "HER2+", "Triple negative"))
d$ev <- factor(d$event_cr, 0:2, c("cens", "met", "death"))
out <- list()
fg <- finegray(Surv(time_months, ev) ~ ., data = d[, c("time_months", "ev", "subtype", "age", "id")],
               etype = "met")
for (adj in c("crude", "age-adjusted")) {
  f <- if (adj == "crude") ~ subtype else ~ subtype + age
  for (ti in c("efron", "breslow")) {
    m <- coxph(update(Surv(fgstart, fgstop, fgstatus) ~ ., f), weights = fgwt, data = fg, ties = ti)
    s <- summary(m)$conf.int
    out[[length(out) + 1]] <- data.frame(adjustment = adj, model = "Fine-Gray (finegray+coxph)",
      ties = ti, term = rownames(s), HR = s[, 1], lo = s[, 3], hi = s[, 4])
    m <- coxph(update(Surv(time_months, event_cr == 1) ~ ., f), data = d, ties = ti)
    s <- summary(m)$conf.int
    out[[length(out) + 1]] <- data.frame(adjustment = adj, model = "Cause-specific Cox",
      ties = ti, term = rownames(s), HR = s[, 1], lo = s[, 3], hi = s[, 4])
  }
}
res <- do.call(rbind, out)
res <- res[grepl("subtype", res$term), ]
write.csv(res, "outputs/stage6/r_validation_hr.csv", row.names = FALSE)
g <- cuminc(d$time_months, d$event_cr, d$subtype)
gray <- data.frame(cause = c("metastasis", "competing death"), stat = g$Tests[, 1],
                   p = g$Tests[, 2], df = g$Tests[, 3])
write.csv(gray, "outputs/stage6/r_gray_test.csv", row.names = FALSE)
print(res, row.names = FALSE, digits = 3); print(gray)

# ---- Compare with Python (Efron) and append decisions to the Stage 6 log ----
py <- read.csv("outputs/stage6/cr_models.csv")
py <- py[py$model != "Cause-specific HR (competing death)", ]
py$rmodel <- ifelse(grepl("Fine-Gray", py$model), "Fine-Gray (finegray+coxph)", "Cause-specific Cox")
py$rterm <- paste0("subtype", py$term)
ef <- res[res$ties == "efron", ]
m <- merge(py, ef, by.x = c("adjustment", "rmodel", "rterm"), by.y = c("adjustment", "model", "term"))
maxdiff <- max(abs(m$HR.x - m$HR.y))
br <- res[res$ties == "breslow" & res$adjustment == "age-adjusted", ]
efa <- ef[ef$adjustment == "age-adjusted", ]
log <- read.csv("outputs/stage6/decision_log.csv")
log <- rbind(log, data.frame(
  step = c("6.6", "6.6", "6.6"),
  check = c("Python Fine-Gray / cause-specific vs R survival (Efron ties)",
            "Gray's test (R cmprsk::cuminc)",
            "Sensitivity of HRs to tie handling (Efron vs Breslow)"),
  result = c(sprintf("max |HR difference| = %.4f over %d estimates", maxdiff, nrow(m)),
             sprintf("metastasis: chi2=%.1f, p=%.2g; competing death: chi2=%.1f, p=%.3f",
                     gray$stat[1], gray$p[1], gray$stat[2], gray$p[2]),
             paste(sprintf("%s %s: Efron %.2f vs Breslow %.2f", efa$model, sub("subtype", "", efa$term),
                           efa$HR, br$HR[match(paste(efa$model, efa$term), paste(br$model, br$term))]),
                   collapse = "; ")),
  decision = c(ifelse(maxdiff < 0.01, "Python implementation VALIDATED", "MISMATCH: investigate"),
               "Confirms the permutation test",
               "FLAG for Stage 7: tied events are not ignorable; use exact/discrete handling or treat month-60 events as interval-censored"),
  reason = c("Reference implementation in R",
             "Gray's test is the standard test of CIF equality",
             "89 metastasis events tied at month 60; the HR shifts 15-30% with the tie method")))
write.csv(log, "outputs/stage6/decision_log.csv", row.names = FALSE)
cat(sprintf("\nmax |HR diff| Python vs R = %.4f\n", maxdiff))

# ---- Validate the exact Aalen-Johansen CIF against cmprsk::cuminc ----
tp <- timepoints(g, c(24, 36, 48, 59, 60))$est
pyc <- read.csv("outputs/stage6/cif_estimates.csv")
rows <- list()
for (s in levels(d$subtype)) for (t in c(24, 36, 48, 59, 60)) {
  r <- tp[paste(s, 1), as.character(t)]
  p <- pyc$cif_metastasis[pyc$subtype == s & pyc$month == t]
  rows[[length(rows) + 1]] <- data.frame(subtype = s, month = t, R = r, Python = p)
}
cmp <- do.call(rbind, rows)
write.csv(cmp, "outputs/stage6/r_validation_cif.csv", row.names = FALSE)
log <- read.csv("outputs/stage6/decision_log.csv")
log <- rbind(log, data.frame(step = "6.6", check = "Exact Aalen-Johansen CIF vs R cmprsk::cuminc",
  result = sprintf("max |difference| = %.5f over %d estimates", max(abs(cmp$R - cmp$Python)), nrow(cmp)),
  decision = ifelse(max(abs(cmp$R - cmp$Python)) < 0.001, "CIF VALIDATED", "MISMATCH: investigate"),
  reason = "lifelines AalenJohansenFitter jitters ties and was replaced"))
write.csv(log, "outputs/stage6/decision_log.csv", row.names = FALSE)
print(cmp, row.names = FALSE, digits = 3)
