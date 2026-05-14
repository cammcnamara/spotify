library(dplyr)
library(lubridate)
library(tidyverse)

#Load in Data
df <- read.csv("T_ONTIME_REPORTING.csv")
head(df, 20)
names(df)
cat(paste("Data Size Before Cleaning:", nrow(df), "by", ncol(df)))

## DATA CLEANING ##

df_clean <- df

#Remove if flight was cancelled or diverted
df_clean <- df_clean %>%
  filter(CANCELLED == 0, DIVERTED == 0)

#Outliers
df_clean <- df_clean %>%
  filter(DEP_DELAY > -60, ARR_DELAY > -60)

#Data leakage vars
leak_vars <- c(
  "ARR_DELAY_NEW", "ARR_DELAY_GROUP",
  "ARR_TIME", "WHEELS_ON", "TAXI_IN",
  "WHEELS_OFF", "AIR_TIME", "ACTUAL_ELAPSED_TIME",
  "CARRIER_DELAY", "WEATHER_DELAY", "NAS_DELAY",
  "SECURITY_DELAY", "LATE_AIRCRAFT_DELAY"
)
df_clean <- df_clean %>% select(-any_of(leak_vars))


convert_hhmm <- function(x) {
  hour <- floor(x / 100)
  minute <- x %% 100
  hour + minute / 60
}
df_clean$DEP_HOUR     <- convert_hhmm(df_clean$DEP_TIME)
df_clean$CRS_DEP_HOUR <- convert_hhmm(df_clean$CRS_DEP_TIME)
df_clean$CRS_ARR_HOUR <- convert_hhmm(df_clean$CRS_ARR_TIME)
df_clean$FL_DATE <- as.Date(df_clean$FL_DATE)
df_clean <- df_clean %>%
  select(
    ARR_DELAY,   # Regression Y
    ARR_DEL15,   # Classification Y
    # Time-based predictors
    YEAR, QUARTER, MONTH, DAY_OF_MONTH, DAY_OF_WEEK, FL_DATE,
    CRS_DEP_TIME, CRS_ARR_TIME,
    DEP_HOUR, CRS_DEP_HOUR, CRS_ARR_HOUR,
    CRS_ELAPSED_TIME,
    # Airline info
    OP_UNIQUE_CARRIER, OP_CARRIER, OP_CARRIER_FL_NUM,
    # Origin/Destination
    ORIGIN, ORIGIN_STATE_ABR,
    DEST, DEST_STATE_ABR,
    # Departure delay predictors
    DEP_DELAY, DEP_DELAY_NEW, DEP_DEL15, DEP_DELAY_GROUP,
    # Distance
    DISTANCE, DISTANCE_GROUP
  )

#Drop NA in Predictor Columns 
df_clean <- df_clean %>% drop_na()

cat("FINAL CLEANED SIZE:", nrow(df_clean), "rows,", ncol(df_clean), "columns\n")


## PARTITIONING ##
Y_reg <- df_clean$ARR_DELAY
X_reg <- df_clean %>% select(-ARR_DELAY, -ARR_DEL15)

set.seed(42)  # <-- Your group should all use this seed
n <- nrow(df_clean)

# Indexes
train_idx <- sample(1:n, size = 0.6*n)
remaining_idx <- setdiff(1:n, train_idx)
valid_idx <- sample(remaining_idx, size = 0.5 * length(remaining_idx))
test_idx <- setdiff(remaining_idx, valid_idx)

# Partitions
X_train <- X_reg[train_idx, ]
Y_train <- Y_reg[train_idx]
X_valid <- X_reg[valid_idx, ]
Y_valid <- Y_reg[valid_idx]
X_test <- X_reg[test_idx, ]
Y_test <- Y_reg[test_idx]

cat("Training Set:", nrow(X_train), "\n")
cat("Validation Set:", nrow(X_valid), "\n")
cat("Test Set:", nrow(X_test), "\n")
write.csv(cbind(Y_train, X_train), "reg_train.csv", row.names = FALSE)
write.csv(cbind(Y_valid, X_valid), "reg_valid.csv", row.names = FALSE)
write.csv(cbind(Y_test, X_test), "reg_test.csv", row.names = FALSE)



## BIVARIATE REGRESSION ##
df_reg <- cbind(ARR_DELAY = Y_reg, X_reg)
num_vars <- df_reg %>% select(where(is.numeric))
cor_matrix <- cor(num_vars, use = "pairwise.complete.obs")

# Sort correlations with ARR_DELAY
best_predictors <- sort(cor_matrix[,"ARR_DELAY"], decreasing = TRUE)
best_predictors

df_biv <- df_clean %>%
  select(ARR_DELAY, DEP_DELAY) %>%
  mutate(DEP_DELAY2 = DEP_DELAY^2)

# Extract validation Y specifically from THIS dataset
Y_valid_biv <- df_biv$ARR_DELAY[valid_idx]

# Simple Linear
model_lin <- lm(ARR_DELAY ~ DEP_DELAY, data = df_biv[train_idx, ])
summary(model_lin)

pred_lin <- predict(model_lin, newdata = df_biv[valid_idx, ])
rmse_lin <- sqrt(mean((pred_lin - Y_valid_biv)^2))
rmse_lin
#16.3865

#non-linear transformation
model_poly <- lm(ARR_DELAY ~ DEP_DELAY + DEP_DELAY2, data = df_biv[train_idx, ])

pred_poly <- predict(model_poly, newdata = df_biv[valid_idx, ])
rmse_poly <- sqrt(mean((pred_poly - Y_valid_biv)^2))
rmse_poly
# 16.37353

#RIDGE Regularization
df_biv <- df_clean %>%
  select(ARR_DELAY, DEP_DELAY)

Y_valid_biv <- df_biv$ARR_DELAY[valid_idx]

library(lmridge)

k_grid <- seq(0, 0.07, 0.01)

ridge_mod <- lmridge(
  ARR_DELAY ~ DEP_DELAY + I(DEP_DELAY^2),
  data = df_biv[train_idx, ],
  K = k_grid
)

rmse_vec <- numeric(length(k_grid))

for (i in seq_along(k_grid)) {
  
  pred_k <- predict(
    ridge_mod,
    newdata = df_biv[valid_idx, ],
    K = k_grid[i]
  )
  
  rmse_vec[i] <- sqrt(mean((pred_k - Y_valid_biv)^2))
}

best_k <- k_grid[which.min(rmse_vec)]
best_k


ridge_pred <- predict(
  ridge_mod,
  newdata = df_biv[valid_idx, ],
  K = best_k
)

rmse_ridge <- sqrt(mean((ridge_pred - Y_valid_biv)^2))
rmse_ridge
#16.765


## Additive. Models
library(mgcv)

gam_mod <- gam(ARR_DELAY ~ s(DEP_DELAY, bs = "cs"),
               data = df_biv[train_idx, ])

pred_gam <- predict(gam_mod, newdata = df_biv[valid_idx, ])
rmse_gam <- sqrt(mean((pred_gam - Y_valid_biv)^2))
rmse_gam
#16.36


##Plots
library(ggplot2)
library(tidyr)

plot_df <- data.frame(
  DEP_DELAY = df_biv$DEP_DELAY[valid_idx],
  ARR_DELAY = Y_valid_biv,
  Linear = pred_lin,
  Quadratic = pred_poly,
  Ridge = ridge_pred,
  GAM = pred_gam
)

plot_long <- plot_df %>%
  pivot_longer(cols = -c(DEP_DELAY, ARR_DELAY),
               names_to = "Model",
               values_to = "Prediction")

ggplot() +
  geom_line(data = plot_long,
            aes(x = DEP_DELAY, y = Prediction, color = Model),
            linewidth = 1.1) +
  scale_color_manual(values = c(
    "Linear" = "red",
    "Quadratic" = "blue",
    "Ridge" = "purple",
    "GAM" = "forestgreen"
  )) +
  labs(
    title = "Bivariate Model Fits (Validation Set)",
    x = "Departure Delay (Minutes)",
    y = "Arrival Delay (Minutes)",
    color = "Model"
  ) +
  theme_minimal(base_size = 14)

