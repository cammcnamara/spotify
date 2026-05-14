library(rpart)
library(rpart.plot)

df_full <- df_clean 


train_df <- df_full[train_idx, ]
valid_df <- df_full[valid_idx, ]
test_df  <- df_full[test_idx, ]


#  baseline regression tree
tree_base <- rpart(
  popularity ~ .,
  data = train_df,
  method = "anova",
  control = rpart.control(cp = 0.01)   
)

# predictions
pred_train_tree <- predict(tree_base, newdata = train_df)
pred_valid_tree <- predict(tree_base, newdata = valid_df)

rmse_train_tree <- sqrt(mean((pred_train_tree - Y_train)^2))
rmse_valid_tree <- sqrt(mean((pred_valid_tree - Y_valid)^2))

rmse_train_tree
#10.00301
rmse_valid_tree
#9.942157


# TUNE TREE
library(tidymodels)
fmla <- popularity ~ .

tree_spec <- decision_tree(
  min_n = tune(),
  tree_depth = tune(),
  cost_complexity = tune()) %>%
  set_engine("rpart") %>%
  set_mode("regression")


tree_grid <- grid_regular(
  parameters(tree_spec),
  levels = 3)

train_tbl <- as_tibble(train_df)
cv_folds <- vfold_cv(train_tbl, v = 3)

# Build workflow for tuning
tree_wf <- workflow() %>%
  add_model(tree_spec) %>%
  add_formula(fmla)

tune_results <- tune_grid(
  tree_wf,
  resamples = cv_folds,
  grid = tree_grid,
  metrics = metric_set(rmse)
)

best_params <- select_best(tune_results, metric = "rmse")
best_params
# depth 8, min_n 40, cost 0.00003

final_tree_spec <- finalize_model(tree_spec, best_params)
final_tree_fit <- final_tree_spec %>% 
  fit(fmla, data = train_df)

pred_train_tune_tree <- predict(final_tree_fit, new_data = train_df)$.pred
pred_valid_tune_tree <- predict(final_tree_fit, new_data = valid_df)$.pred

rmse_train_tune_tree <- sqrt(mean((pred_train_tune_tree - train_df$popularity)^2))
rmse_valid_tune_tree <- sqrt(mean((pred_valid_tune_tree - valid_df$popularity)^2))

rmse_train_tune_tree
#9.36377
rmse_valid_tune_tree
#9.405969


## Ensemmble Tree (untuned) (XGBoosted Forrest)
library(tidymodels)

fmla <- popularity ~ .

boosted_forest <- boost_tree(
  trees = 1000,           
  tree_depth = 6,        
  learn_rate = 0.05,     
  mtry = 10,             
  sample_size = 0.8,     
  loss_reduction = 0,    
  min_n = 10             
) %>%
  set_engine("xgboost") %>%
  set_mode("regression") %>%
  fit(fmla, data = train_df)

boosted_forest

pred_train_boost <- predict(boosted_forest, train_df)$.pred
pred_valid_boost <- predict(boosted_forest, valid_df)$.pred
rmse_train_boost <- sqrt(mean((pred_train_boost - train_df$popularity)^2))
rmse_valid_boost <- sqrt(mean((pred_valid_boost - valid_df$popularity)^2))

rmse_train_boost
#8.67771
rmse_valid_boost
#9.175752


## Tuned Boosted Forrest 
library(tidymodels)
library(xgboost)

fmla <- popularity ~ .

boosted_spec <- boost_tree(
  trees = tune(),          
  tree_depth = tune(),     
  learn_rate = tune(),     
  mtry = tune(),           
  min_n = tune(),          
  sample_size = tune()     
) %>%
  set_engine("xgboost") %>%
  set_mode("regression")

params_final <- finalize(parameters(boosted_spec), train_df)


xgb_grid <- grid_space_filling(
  params_final,
  size = 20
)

set.seed(42)
cv_folds <- vfold_cv(train_df, v = 3)

set.seed(42)
boosted_tuned <- tune_grid(
  boosted_spec,
  fmla,
  resamples = cv_folds,
  grid = xgb_grid,
  metrics = metric_set(rmse)
)

best_xgb <- select_best(boosted_tuned, metric = "rmse")
best_xgb
#  mtry trees min_n tree_depth  learn_rate  sample_size .config              
#.  7    947     2         13    0.0207       0.242      Preprocessor1_Model12

final_xgb_spec <- finalize_model(boosted_spec, best_xgb)

final_xgb_fit <- final_xgb_spec %>%
  fit(fmla, data = train_df)

pred_train_boost_tune <- predict(final_xgb_fit, train_df)$.pred
pred_valid_boost_tune <- predict(final_xgb_fit, valid_df)$.pred

rmse_train_boost_tune <- sqrt(mean((pred_train_boost_tune - train_df$popularity)^2))
rmse_valid_boost_tune <- sqrt(mean((pred_valid_boost_tune - valid_df$popularity)^2))

rmse_train_boost_tune
#7.396269
rmse_valid_boost_tune
#9.087835

pred_test_boost_tune <- predict(final_xgb_fit, test_df)$.pred
rmse_test_boost_tune <- sqrt(mean((pred_test_boost_tune - test_df$popularity)^2))
rmse_test_boost_tune
#9.276713


y_train <- test_df$popularity
rsq_train_boost <- 1 - sum((y_train - pred_test_boost_tune)^2) /
  sum((y_train - mean(y_train))^2)
rsq_train_boost


results_table <- data.frame(
  Model = c(
    "Full Linear",
    "LASSO",
    "Spline (GAM)",
    "SVM",
    "Tuned SVM",
    "CART",
    "Tuned CART",
    "Boosted Forest",
    "Tuned Boosted Forest"
  ),
  
  RMSE_Train = c(
    rmse_train_lin,
    rmse_train_lasso,
    rmse_train_gam_multi,
    rmse_train_svm,
    rmse_train_svm_tuned,
    rmse_train_tree,
    rmse_train_tune_tree,
    rmse_train_boost,
    rmse_train_boost_tune
  ),
  
  RMSE_Validation = c(
    rmse_valid_lin,
    rmse_valid_lasso,
    rmse_valid_gam_multi,
    rmse_valid_svm,
    rmse_valid_svm_tuned,
    rmse_valid_tree,
    rmse_valid_tune_tree,
    rmse_valid_boost,
    rmse_valid_boost_tune
  ),
  
  Selected = c(
    FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, TRUE  
  ),
  
  RMSE_Test = c(
    NA, NA, NA, NA, NA, NA, NA, NA, rmse_test_boost_tune  # replace with your chosen model
  )
)

# table
print(results_table)

xgb_model <- final_xgb_fit$fit$fit
xgb_engine <- extract_fit_engine(final_xgb_fit)
xgb_imp <- xgb.importance(model = xgb_engine)
xgb_imp[1:10, ]   # top 10 rows
