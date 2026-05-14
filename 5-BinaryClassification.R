library(pROC)
library(dplyr)
library(tidymodels)

df_class <- df_clean
df_class$popular <- ifelse(df_class$popularity > 70, 1, 0)

hits <- df_class %>% filter(popular == 1)
nonhits <- df_class %>% filter(popular == 0)
set.seed(42)
##Bootstrapped
nonhits_balanced <- nonhits %>% sample_n(nrow(hits), replace = TRUE)

#50/50 dataset
df_balanced <- bind_rows(hits, nonhits_balanced)
# Shuffle rows
df_balanced <- df_balanced %>% sample_frac(1)
shape(df_balanced)

set.seed(42)
split <- initial_split(df_balanced, prop = 0.80, strata = popular)
train_class <- training(split)
test_temp <- testing(split)

set.seed(42)
split2 <- initial_split(test_temp, prop = 0.50, strata = popular)
valid_class <- training(split2)
test_class  <- testing(split2)

train_class <- subset(train_class, select = -popularity)
valid_class <- subset(valid_class, select = -popularity)
test_class  <- subset(test_class,  select = -popularity)

X_train_cls <- subset(train_class, select = -popular)
y_train_cls <- train_class$popular
X_valid_cls <- subset(valid_class, select = -popular)
y_valid_cls <- valid_class$popular
X_test_cls  <- subset(test_class, select = -popular)
y_test_cls  <- test_class$popular

df_class <- df_balanced



# LOGIT Model


logit_mod <- glm(popular ~ ., data = train_class, family = binomial)
summary(logit_mod) 

p_train_logit <- predict(logit_mod, newdata = train_class, type = "response")
pred_train_logit <- ifelse(p_train_logit > 0.5, 1, 0)
p_valid_logit <- predict(logit_mod, newdata = valid_class, type = "response")
pred_valid_logit <- ifelse(p_valid_logit > 0.5, 1, 0)

y_logit_train_num <- as.numeric(as.character(y_train_cls))
y_logit_valid_num <- as.numeric(as.character(y_valid_cls))
acc_train_logit <- mean(pred_train_logit == y_logit_train_num)
acc_valid_logit <- mean(pred_valid_logit == y_logit_valid_num)
auc_train_logit <- auc(y_train_cls, p_train_logit)
auc_valid_logit <- auc(y_valid_cls, p_valid_logit)

acc_train_logit
#0.8214
acc_valid_logit
#0.8082011

confusionMatrix(factor(pred_valid_logit), factor(valid_class$popular))
auc_train_logit
#.8964
auc_valid_logit
#.8869

# PROBIT Model
probit_mod <- glm(popular ~ ., data = train_class, family = binomial(link = "probit"))
summary(probit_mod)
p_train_probit <- predict(probit_mod, newdata = train_class, type = "response")
pred_train_probit <- ifelse(p_train_probit > 0.5, 1, 0)

p_valid_probit <- predict(probit_mod, newdata = valid_class, type = "response")
pred_valid_probit <- ifelse(p_valid_probit > 0.5, 1, 0)

y_probit_train_num <- as.numeric(as.character(y_train_cls))
y_probit_valid_num <- as.numeric(as.character(y_valid_cls))
acc_train_probit <- mean(pred_train_probit == y_probit_train_num)
acc_valid_probit <- mean(pred_valid_probit == y_probit_valid_num)
auc_train_probit <- auc(y_train_cls, p_train_probit)
auc_valid_probit <- auc(y_valid_cls, p_valid_probit)

acc_train_probit
#0.8214895
acc_valid_probit
#0.8088624
auc_train_probit
#0.8963
auc_valid_probit
#0.8867

cor(p_train_logit, p_train_probit)



