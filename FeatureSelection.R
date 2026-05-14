library(dplyr)
library(tidyverse)
library(MASS)

## =========================
## 1. LOAD & CLEAN
## =========================
df <- read.csv("SpotifyFeatures.csv")

df_clean <- df %>%
  select(
    popularity,
    acousticness, danceability, duration_ms, energy,
    instrumentalness, liveness, loudness, speechiness,
    tempo, valence,
    key, mode, time_signature, genre
  ) %>%
  mutate(
    key = as.factor(key),
    mode = as.factor(mode),
    time_signature = as.factor(time_signature),
    genre = as.factor(genre)
  ) %>%
  drop_na()


## =========================
## 2. TRAIN/VALID/TEST SPLIT
## =========================
set.seed(42)

form <- as.formula("popularity ~ .")

# Convert to dummy matrix
mm <- model.matrix(form, data = df_clean)
X <- mm[, -1]         # remove intercept column
Y <- df_clean$popularity

n <- nrow(X)

train_idx <- sample(1:n, size = 0.6*n)
remaining <- setdiff(1:n, train_idx)
valid_idx <- sample(remaining, size = 0.5 * length(remaining))
test_idx  <- setdiff(remaining, valid_idx)

X_train <- X[train_idx, ]
X_valid <- X[valid_idx, ]
X_test  <- X[test_idx, ]

Y_train <- Y[train_idx]
Y_valid <- Y[valid_idx]
Y_test  <- Y[test_idx]

# Convert back to dataframe for lm()
df_train <- data.frame(popularity = Y_train, X_train)
df_valid <- data.frame(popularity = Y_valid, X_valid)
df_test  <- data.frame(popularity = Y_test, X_test)

## =========================
## 3. FULL MODEL SEARCH (STEPWISE)
## =========================

null_model <- lm(popularity ~ 1, data = df_train)
full_model <- lm(popularity ~ ., data = df_train)

step_model <- stepAIC(
  null_model,
  scope = list(lower = null_model, upper = full_model),
  direction = "both",
  trace = FALSE
)

cat("==== Final Selected Model ====\n")
print(summary(step_model))

## =========================
## 4. RMSE (TRAIN + VALIDATION)
## =========================

# Training RMSE
pred_train <- predict(step_model, df_train)
rmse_train <- sqrt(mean((pred_train - Y_train)^2))

# Validation RMSE
pred_valid <- predict(step_model, df_valid)
rmse_valid <- sqrt(mean((pred_valid - Y_valid)^2))

cat("\n==== RMSE Results ====\n")
cat("Train RMSE: ", rmse_train, "\n")
cat("Valid RMSE: ", rmse_valid, "\n")
