# Stage 17 — Survival nomogram for HCC and LUAD (R + rms)
#
# Reads: composition parquet + survival.tsv + clinical.tsv
# Outputs: PNG/PDF of nomogram for 1/3/5-year survival prediction
#
# Run:  Rscript scripts/17_nomogram.R hcc
#       Rscript scripts/17_nomogram.R luad

suppressPackageStartupMessages({
  library(rms)
  library(survival)
})

args <- commandArgs(trailingOnly = TRUE)
cancer <- if (length(args) > 0) args[1] else "hcc"

if (cancer == "hcc") {
  proj <- "/media/z/data_Ext4/sc_RNA"
  tcga_key <- "tcga_lihc"
} else {
  proj <- "/media/z/data_Ext4/sc_RNA_luad"
  tcga_key <- "tcga_luad"
}

# Read parquet via arrow (install if needed)
if (!requireNamespace("arrow", quietly = TRUE)) {
  install.packages("arrow", repos = "https://cloud.r-project.org")
}
suppressMessages(library(arrow))

cat("Reading composition parquet ...\n")
comp <- arrow::read_parquet(file.path(proj, "data/processed/bulk_compositions.parquet"))
comp_tcga <- comp[comp$cohort == tcga_key, ]

cat("Reading survival ...\n")
surv <- read.table(file.path(proj, "data/bulk", tcga_key, "survival.tsv"),
                   sep = "\t", header = TRUE, stringsAsFactors = FALSE)
names(surv)[names(surv) == "OS"] <- "event"
names(surv)[names(surv) == "OS.time"] <- "time"
surv <- surv[, c("sample","time","event")]
surv <- surv[complete.cases(surv), ]

cat("Reading clinical ...\n")
clin <- read.table(file.path(proj, "data/bulk", tcga_key, "clinical.tsv"),
                   sep = "\t", header = TRUE, stringsAsFactors = FALSE,
                   fill = TRUE, quote = "")
sample_col <- if ("sampleID" %in% names(clin)) "sampleID" else names(clin)[1]
clin[["sample"]] <- clin[[sample_col]]
# Find age & stage
age_col <- grep("age.*(diag|init|year)", names(clin), value = TRUE, ignore.case = TRUE)[1]
stage_col <- grep("(ajcc|pathologic).*stage", names(clin), value = TRUE, ignore.case = TRUE)[1]
cat("age_col=", age_col, "  stage_col=", stage_col, "\n")

clin_sub <- clin[, c("sample", age_col, stage_col)]
names(clin_sub) <- c("sample", "age", "stage")
clin_sub$age <- suppressWarnings(as.numeric(clin_sub$age))
to_stage_num <- function(s) {
  s <- as.character(s)
  ifelse(grepl("IV", s), 4,
    ifelse(grepl("III", s), 3,
      ifelse(grepl("II", s), 2,
        ifelse(grepl("I",  s), 1, NA))))
}
clin_sub$stage_n <- to_stage_num(clin_sub$stage)
clin_sub <- clin_sub[complete.cases(clin_sub[, c("age","stage_n")]), c("sample","age","stage_n")]

# Pick top-5 star subpops from meta
meta <- read.csv(file.path(proj, "results/survival/meta_analysis.csv"))
meta$abs_z <- abs(meta$z)
meta <- meta[order(-meta$abs_z), ]
star_props <- as.character(meta$feature[1:5])  # e.g., prop__4

cat("Star subpops:", star_props, "\n")

# Merge
merged <- merge(comp_tcga, surv, by = "sample")
merged <- merge(merged, clin_sub, by = "sample")
keep_cols <- c(star_props, "age", "stage_n", "time", "event")
merged <- merged[, keep_cols]
merged <- merged[complete.cases(merged), ]
cat("Final dataset:", nrow(merged), "patients,", ncol(merged), "columns\n")

# Cox fit
dd <- datadist(merged)
options(datadist = "dd")
# Build formula
fmla <- as.formula(paste("Surv(time, event) ~",
                          paste(c(star_props, "age", "stage_n"), collapse = " + ")))
cat("Fitting Cox model:", deparse(fmla), "\n")
fit <- cph(fmla, data = merged, x = TRUE, y = TRUE, surv = TRUE,
           time.inc = 365)
print(fit)

# Time grid for nomogram (in days; TCGA is days)
surv_func <- Survival(fit)
t1 <- function(x) surv_func(365, x)
t3 <- function(x) surv_func(1095, x)
t5 <- function(x) surv_func(1825, x)

nom <- nomogram(fit, fun = list(t1, t3, t5),
                funlabel = c("1-yr OS", "3-yr OS", "5-yr OS"),
                lp = TRUE)

out_dir <- file.path(proj, "results/publication")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
png_out <- file.path(out_dir, sprintf("figS18_nomogram_%s.png", cancer))
pdf_out <- file.path(out_dir, sprintf("figS18_nomogram_%s.pdf", cancer))

png(png_out, width = 1800, height = 1200, res = 200)
par(mar = c(4, 4, 3, 2))
plot(nom, xfrac = 0.4, cex.axis = 0.7, cex.var = 0.8)
title(main = sprintf("Supp Fig S18 | %s survival nomogram (rms, multivariate)", toupper(cancer)),
      cex.main = 1.0)
dev.off()
cat("Saved:", png_out, "\n")

pdf(pdf_out, width = 10, height = 7)
par(mar = c(4, 4, 3, 2))
plot(nom, xfrac = 0.4, cex.axis = 0.7, cex.var = 0.8)
title(main = sprintf("Supp Fig S18 | %s survival nomogram (rms, multivariate)", toupper(cancer)))
dev.off()
cat("Saved:", pdf_out, "\n")

# Calibration plot (3-year)
cal <- calibrate(fit, cmethod = "KM", method = "boot", u = 1095, m = floor(nrow(merged)/4), B = 200)
png(file.path(out_dir, sprintf("figS18b_calibration_%s.png", cancer)),
    width = 1200, height = 1200, res = 200)
par(mar = c(5, 5, 3, 2))
plot(cal, lwd = 2, lty = 1, errbar.col = "black",
     xlab = "Predicted 3-yr OS probability", ylab = "Observed 3-yr OS probability",
     main = sprintf("%s 3-year calibration (n=%d, bootstrap=200)", toupper(cancer), nrow(merged)))
abline(0, 1, col = "grey", lty = 2)
dev.off()
cat("Calibration saved\n")

cat("== DONE", cancer, "==\n")
