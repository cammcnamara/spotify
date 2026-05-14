df_train <- data.frame(popularity = Y_train, X_train)
df_valid <- data.frame(popularity = Y_valid, X_valid)


# Full Linear Model
lin_mod <- lm(popularity ~ ., data = df_train)
summary(lin_mod)

pred_train_lin <- predict(lin_mod, df_train)
pred_valid_lin <- predict(lin_mod, df_valid)

rmse_train_lin <- sqrt(mean((pred_train_lin - Y_train)^2))
rmse_valid_lin <- sqrt(mean((pred_valid_lin - Y_valid)^2))
rmse_train_lin
#9.575825
rmse_valid_lin
#9.491893
summary(lin_mod)



## Regularization (LASSO)
# Ridge Reg gave k = 0
library(glmnet)
Xtr <- as.matrix(X_train)
Xva <- as.matrix(X_valid)

lasso_cv <- cv.glmnet(
  Xtr, Y_train,
  alpha = 1,             # LASSO
  nfolds = 5,            # 5-fold CV
  standardize = TRUE
)

best_lambda_lasso <- lasso_cv$lambda.min
best_lambda_lasso
#0.00851

pred_train_lasso <- predict(lasso_cv, Xtr, s = "lambda.min")
pred_valid_lasso <- predict(lasso_cv, Xva, s = "lambda.min")

rmse_train_lasso <- sqrt(mean((pred_train_lasso - Y_train)^2))
rmse_valid_lasso <- sqrt(mean((pred_valid_lasso - Y_valid)^2))

rmse_train_lasso
#9.596661
rmse_valid_lasso
#9.518305


# Non linear (SPLINE) Model
library(mgcv)

gam_mod_multivar <- gam(
  Y_train ~ 
    s(loudness) +
    s(acousticness) +
    s(danceability) +
    s(energy) +
    s(valence) +
    s(speechiness),
  data = as.data.frame(X_train)
)
summary(gam_mod_multivar)

pred_train_gam_multi <- predict(gam_mod_multivar, as.data.frame(X_train))
pred_valid_gam_multi <- predict(gam_mod_multivar, as.data.frame(X_valid))
rmse_train_gam_multi <- sqrt(mean((pred_train_gam_multi - Y_train)^2))
rmse_valid_gam_multi <- sqrt(mean((pred_valid_gam_multi - Y_valid)^2))

rmse_train_gam_multi
#15.49292
rmse_valid_gam_multi
#15.44186
summary(gam_mod_multivar)



##SVM
library(e1071)

#smaller sample size to save compute power/time
set.seed(42)
sample_idx <- sample(1:nrow(X_train), size = 10000)

Xtr_small <- X_train[sample_idx, ]
ytr_small <- Y_train[sample_idx]

Xva_small <- X_valid[1:5000, ]  
yva_small <- Y_valid[1:5000]


svm_model <- svm(
  x = Xtr_small,
  y = ytr_small,
  type = "eps-regression",
  kernel = "radial",         
  cost = 1,                 
  gamma = 1/ncol(Xtr),       
  scale = TRUE
)

pred_train <- predict(svm_model, Xtr_small)
rmse_train_svm <- sqrt(mean((pred_train - ytr_small)^2))
pred_valid <- predict(svm_model, Xva_small)
rmse_valid_svm <- sqrt(mean((pred_valid - yva_small)^2))

rmse_train_svm
#8.5891
rmse_valid_svm
#9.8700

# Tune SVM with Grid Search
set.seed(123)
TUNE <- tune.svm(
  x = Xtr_small,
  y = ytr_small,
  type = "eps-regression",
  kernel = "radial",
  cost = c(0.1, 1, 5),
  gamma = c(1/ncol(Xtr), 0.1, 0.01),
  epsilon = c(0.1, 0.01),
  tunecontrol = tune.control(cross = 2)
)

print(TUNE$best.parameters)
#gamma cost epsilon
# 0.01    1     0.1

svm_tuned <- svm(
  x = Xtr_small,
  y = ytr_small,
  type = "eps-regression",
  kernel = "radial",
  cost = TUNE$best.parameters$cost,
  gamma = TUNE$best.parameters$gamma,
  epsilon = TUNE$best.parameters$epsilon,
  scale = TRUE
)
pred_train_tuned <- predict(svm_tuned, Xtr_small)
rmse_train_svm_tuned <- sqrt(mean((pred_train_tuned - ytr_small)^2))
pred_valid_tuned <- predict(svm_tuned, Xva_small)
rmse_valid_svm_tuned <- sqrt(mean((pred_valid_tuned - yva_small)^2))

rmse_train_svm_tuned
#9.060134
rmse_valid_svm_tuned
#9.756284



