library(dplyr)
library(ggplot2)
library(mgcv)
library(lmridge)

# Use only loudness 
df_biv <- data.frame(
  popularity = Y_train,
  loudness   = X_train[,"loudness"]
)

df_valid_biv <- data.frame(
  popularity = Y_valid,
  loudness   = X_valid[,"loudness"]
)


## Simple Linear Regression
model_lin <- lm(popularity ~ loudness, data = df_biv)
summary(model_lin)

pred_valid_lin <- predict(model_lin, df_valid_biv)
rmse_valid_lin <- sqrt(mean((pred_valid_lin - df_valid_biv$popularity)^2))
rmse_valid_lin
#16.90

# Non Linear Transformation
df_biv$loudness2 <- df_biv$loudness^2
df_valid_biv$loudness2 <- df_valid_biv$loudness^2

model_poly <- lm(popularity ~ loudness + loudness2, data = df_biv)
summary(model_poly)

pred_test_poly <- predict(model_poly, df_biv)
rmse_test_poly <- sqrt(mean((pred_test_poly - df_biv$popularity)^2))
rmse_test_poly

pred_valid_poly <- predict(model_poly, df_valid_biv)
rmse_valid_poly <- sqrt(mean((pred_valid_poly - df_valid_biv$popularity)^2))
rmse_valid_poly
#16.835

# Ridge Regularization
k_grid <- seq(0, 5, by = 0.5)

ridge_mod <- lmridge(popularity ~ loudness + loudness2,
                     data = df_biv,
                     K = k_grid)
ridge_rmse <- c()

for (k in k_grid) {
  pred_ridge <- predict(ridge_mod, df_valid_biv, K = k)
  ridge_rmse <- c(ridge_rmse,
                  sqrt(mean((pred_ridge - df_valid_biv$popularity)^2)))
}

best_k <- k_grid[which.min(ridge_rmse)]
best_k

ridge_pred_train <- predict(ridge_mod, df_biv, K = best_k)
rmse_ridge_train <- sqrt(mean((ridge_pred_train - df_biv$popularity)^2))
rmse_ridge_train

ridge_pred <- predict(ridge_mod, df_valid_biv, K = best_k)
rmse_ridge <- sqrt(mean((ridge_pred - df_valid_biv$popularity)^2))
rmse_ridge
#17.368

#Additive Model (SPLINE)
gam_mod <- gam(popularity ~ s(loudness, bs="cs"), data = df_biv)

pred_test_gam <- predict(gam_mod, df_biv)
rmse_test_gam <- sqrt(mean((pred_test_gam - df_biv$popularity)^2))
rmse_test_gam

pred_valid_gam <- predict(gam_mod, df_valid_biv)
rmse_valid_gam <- sqrt(mean((pred_valid_gam - df_valid_biv$popularity)^2))
rmse_valid_gam
#16.588


#####################
## Plots
grid <- data.frame(
  loudness = seq(
    min(df_valid_biv$loudness, na.rm = TRUE),
    max(df_valid_biv$loudness, na.rm = TRUE),
    length.out = 200
  )
)
str(grid)

grid <- grid[order(grid$loudness), , drop = FALSE]
grid$loudness2 <- grid$loudness^2


grid$Linear    <- as.numeric(predict(model_lin, newdata = grid))
grid$Quadratic <- as.numeric(predict(model_poly, newdata = grid))
ridge_matrix <- predict(ridge_mod, newdata = grid, K = 0.5)
col_index <- which(k_grid == 0.5)
grid$Ridge <- as.numeric(ridge_matrix[, col_index])
grid$GAM <- as.numeric(predict(gam_mod,  newdata = grid))

sapply(grid[, c("Linear","Quadratic","Ridge","GAM")], length)
grid_long <- grid %>%
  tidyr::pivot_longer(cols = c("Linear","Quadratic","Ridge","GAM"),
                      names_to = "Model",
                      values_to = "Prediction")

#Plot
ggplot() +
  geom_point(data = df_valid_biv,
             aes(x = loudness, y = popularity),
             alpha = 0.08, color = "gray40") +
  
  geom_line(data = grid_long,
            aes(x = loudness, y = Prediction, color = Model),
            linewidth = 1.3) +
  
  scale_color_manual(values = c(
    "Linear" = "red",
    "Quadratic" = "blue",
    "Ridge" = "purple",
    "GAM" = "forestgreen"
  )) +
  
  labs(
    title = "Bivariate Regression Model Fits (Validation Set)",
    x = "Loudness",
    y = "Popularity",
    color = "Model"
  ) +
  
  theme_minimal(base_size = 16)



#Table
library(dplyr)


rmse_train_lin  <- sqrt(mean((predict(model_lin,  df_biv) - df_biv$popularity)^2))
rmse_train_poly <- sqrt(mean((predict(model_poly, df_biv) - df_biv$popularity)^2))
rmse_train_ridge <- sqrt(mean((predict(ridge_mod, df_biv, K = best_k) - df_biv$popularity)^2))
rmse_train_gam <- sqrt(mean((predict(gam_mod,df_biv) - df_biv$popularity)^2))
rmse_valid_lin
rmse_valid_poly
rmse_ridge
rmse_valid_gam

test_df_biv <- data.frame(
  loudness = X_test[,"loudness"],
  popularity = Y_test
)

pred_test_gam <- predict(gam_mod, test_df_biv)
rmse_test_gam <- sqrt(mean((pred_test_gam - test_df_biv$popularity)^2))

rmse_test_gam


results_table <- data.frame(
  Model = c("Linear", "Quadratic", "Ridge", "GAM (SPLINE)"),
  RMSE_Train = c(rmse_train_lin, rmse_train_poly, rmse_train_ridge, rmse_train_gam),
  RMSE_Validation = c(rmse_valid_lin, rmse_valid_poly, rmse_ridge, rmse_valid_gam),
  Selected = c(FALSE, FALSE, FALSE, TRUE),
  RMSE_Test_Uncontaminated = c(NA, NA, NA, rmse_test_gam)
)
print(results_table)

