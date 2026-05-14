
#MULTI-CLASS PREDICTION 

library(tidymodels)
library(e1071)
library(rpart)
library(rpart.plot)

df_multi <- df_clean

df_multi$pop_class <- cut(
  df_multi$popularity,
  breaks = c(-Inf, 30, 70, Inf),
  labels = c("flop", "moderate", "popular")
)

df_multi$pop_class <- factor(df_multi$pop_class,
                             levels = c("flop","moderate","popular"))

#50,000-row subset for computational purposes(specifcally in tuning)
set.seed(42)
df_multi_small <- df_multi[sample(1:nrow(df_multi), 50000), ]

#test train split (stratified)
set.seed(42)
split1 <- initial_split(df_multi_small, prop = 0.80, strata = pop_class)
train_mc <- training(split1)
temp_mc  <- testing(split1)

set.seed(42)
split2 <- initial_split(temp_mc, prop = 0.50, strata = pop_class)
valid_mc <- training(split2)
test_mc  <- testing(split2)

train_mc <- subset(train_mc, select = -popularity)
valid_mc <- subset(valid_mc, select = -popularity)
test_mc  <- subset(test_mc, select = -popularity)

# 5. BASELINE SVM

X_train_svm <- model.matrix(pop_class ~ ., data = train_mc)[, -1]
X_valid_svm <- model.matrix(pop_class ~ ., data = valid_mc)[, -1]
X_test_svm  <- model.matrix(pop_class ~ ., data = test_mc)[, -1]
y_train_svm <- train_mc$pop_class
y_valid_svm <- valid_mc$pop_class
y_test_svm  <- test_mc$pop_class

set.seed(42)
svm_mc <- svm(
  x = X_train_svm,
  y = y_train_svm,
  kernel = "linear",
  type = "C-classification"
)

pred_train_svm_mc <- predict(svm_mc, X_train_svm)
pred_valid_svm_mc <- predict(svm_mc, X_valid_svm)

acc_train_svm_mc <- mean(pred_train_svm_mc == y_train_svm)
acc_valid_svm_mc <- mean(pred_valid_svm_mc == y_valid_svm)

acc_train_svm_mc
#0.8311
acc_valid_svm_mc
#0.8326


#TUNED SVM
set.seed(123)
svm_tune_mc <- tune.svm(
  x = X_train_svm,
  y = y_train_svm,
  kernel = "linear",
  cost = c(0.1, 1),
  gamma = c(0.001, 0.01, 0.1),
  tunecontrol = tune.control(cross = 2)
)

svm_tune_mc$best.parameters
svm_best_mc <- svm_tune_mc$best.model

pred_train_svm_tune_mc <- predict(svm_best_mc, X_train_svm)
pred_valid_svm_tune_mc <- predict(svm_best_mc, X_valid_svm)

acc_train_svm_tune_mc <- mean(pred_train_svm_tune_mc == y_train_svm)
acc_valid_svm_tune_mc <- mean(pred_valid_svm_tune_mc == y_valid_svm)

acc_train_svm_tune_mc
#0.8311708
acc_valid_svm_tune_mc
#0.8326

#BASELINE CLASSIFICATION TREE
tree_mc <- rpart(
  pop_class ~ ., 
  data = train_mc, 
  method = "class",
  control = rpart.control(cp = 0.01)
)

pred_train_tree_mc <- predict(tree_mc, type = "class")
pred_valid_tree_mc <- predict(tree_mc, newdata = valid_mc, type = "class")
acc_train_tree_mc <- mean(pred_train_tree_mc == train_mc$pop_class)
acc_valid_tree_mc <- mean(pred_valid_tree_mc == valid_mc$pop_class)

acc_train_tree_mc
#0.8311708
acc_valid_tree_mc
#0.8326

# Plot baseline tree
rpart.plot(tree_mc, main = "Baseline Multi-Class Tree")


#TUNED CLASSIFICATION TREE

set.seed(42)
tree_spec_mc <- decision_tree(
  cost_complexity = tune(),
  tree_depth = tune(),
  min_n = tune()
) %>%
  set_engine("rpart") %>%
  set_mode("classification")

tree_wf_mc <- workflow() %>%
  add_model(tree_spec_mc) %>%
  add_formula(pop_class ~ .)

folds_mc <- vfold_cv(train_mc, v = 3)

tree_grid_mc <- grid_regular(parameters(tree_spec_mc), levels = 3)

tree_tuned_mc <- tune_grid(
  tree_wf_mc,
  resamples = folds_mc,
  grid = tree_grid_mc,
  metrics = metric_set(accuracy)
)

best_tree_mc <- select_best(tree_tuned_mc, metric = "accuracy")
best_tree_mc

final_tree_mc <- finalize_workflow(tree_wf_mc, best_tree_mc) %>%
  fit(data = train_mc)

pred_train_tree_tune_mc <- predict(final_tree_mc, new_data = train_mc)$.pred_class
pred_valid_tree_tune_mc <- predict(final_tree_mc, new_data = valid_mc)$.pred_class

acc_train_tree_tune_mc <- mean(pred_train_tree_tune_mc == train_mc$pop_class)
acc_valid_tree_tune_mc <- mean(pred_valid_tree_tune_mc == valid_mc$pop_class)

acc_train_tree_tune_mc
#0.8311708
acc_valid_tree_tune_mc
#0.8326

## Tree Based Ensemble - Random Forrest Baseline

library(randomForest)

set.seed(42)
rf_mc <- randomForest(
  pop_class ~ .,
  data = train_mc,
  ntree = 500,
  mtry = floor(sqrt(ncol(train_mc) - 1))
)

pred_train_rf_mc <- predict(rf_mc, train_mc)
pred_valid_rf_mc <- predict(rf_mc, valid_mc)
acc_train_rf_mc <- mean(pred_train_rf_mc == train_mc$pop_class)
acc_valid_rf_mc <- mean(pred_valid_rf_mc == valid_mc$pop_class)

acc_train_rf_mc
#0.999825
acc_valid_rf_mc
#0.8344

#Tuned Random Forrest
library(caret)
library(randomForest)

set.seed(42)

rf_grid <- expand.grid(
  mtry = c(2, 4, 6, 8, 10, 12)   # you can expand this
)

ctrl <- trainControl(
  method = "cv",
  number = 3
)

rf_tuned <- train(
  pop_class ~ .,
  data = train_mc,
  method = "rf",
  metric = "Accuracy",
  tuneGrid = rf_grid,
  trControl = ctrl,
  ntree = 500            
)

rf_tuned
rf_best_mc <- rf_tuned$finalModel
rf

pred_train_rf_tuned_mc <- predict(rf_tuned, train_mc)
pred_valid_rf_tuned_mc <- predict(rf_tuned, valid_mc)
acc_train_rf_tuned_mc <- mean(pred_train_rf_tuned_mc == train_mc$pop_class)
acc_valid_rf_tuned_mc <- mean(pred_valid_rf_tuned_mc == valid_mc$pop_class)

acc_train_rf_tuned_mc
#0.9675742
acc_valid_rf_tuned_mc
#0.8366

pred_test_rf_tuned_mc <- predict(rf_tuned, test_mc)
acc_test_rf_tuned_mc <- mean(pred_test_rf_tuned_mc == test_mc$pop_class)
acc_test_rf_tuned_mc
#0.826


