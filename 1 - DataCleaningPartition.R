library(dplyr)
library(tidyverse)

df <- read.csv("SpotifyFeatures.csv")

total <- df %>%
  group_by(genre) %>%
  summarise(total = n())
print(total, n = 20)
df$popularity <- as.numeric(as.character(df$popularity))
mean(df$popularity)

# View the result

# Clean dataset (get rid of song name and artist )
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

# One-hot encode
mm <- model.matrix(popularity ~ . , data = df_clean)
X <- mm[, -1]
Y <- df_clean$popularity

# Partitioning
set.seed(42)
n <- nrow(X)
train_idx <- sample(1:n, 0.6*n)
remaining <- setdiff(1:n, train_idx)
valid_idx <- sample(remaining, 0.5*length(remaining))
test_idx  <- setdiff(remaining, valid_idx)

X_train <- X[train_idx, ]
Y_train <- Y[train_idx]
X_valid <- X[valid_idx, ]
Y_valid <- Y[valid_idx]
X_test  <- X[test_idx, ]
Y_test  <- Y[test_idx]

# Correlations
numeric_vars <- df_clean %>%
  select(popularity, acousticness, danceability, duration_ms, energy,
         instrumentalness, liveness, loudness, speechiness, tempo, valence)

cor_matrix <- cor(numeric_vars)
sorted_corr <- sort(cor_matrix[,"popularity"], decreasing = TRUE)
round(sorted_corr, 3)


# 
# # Exploration 
# #Popularity histogram
# library(ggplot2)
# ggplot(df_clean, aes(x = popularity)) +
#   geom_histogram(
#     bins = 40,
#     fill = "darkgreen",
#     color = "white",
#     alpha = 0.85
#   ) +
#   labs(
#     title = "Distribution of Song Popularity on Spotify",
#     x = "Popularity Score (0–100)",
#     y = "Count of Songs"
#   ) +
#   theme_minimal(base_size = 14)
# 
# 
# ##Correlation matrix
# library(ggplot2)
# library(reshape2)
# library(RColorBrewer)
# 
# numeric_vars <- df_clean %>%
#   select(popularity, acousticness, danceability, duration_ms, energy,
#          instrumentalness, liveness, loudness, speechiness, tempo, valence)
# 
# corr_mat <- round(cor(numeric_vars), 2)
# corr_melt <- melt(corr_mat)
# ggplot(corr_melt, aes(x = Var1, y = Var2, fill = value)) +
#   geom_tile(color = "white") +
#   geom_text(aes(label = value), color = "black", size = 3.5)+
#   scale_fill_gradient2(
#     low = "#4575B4",
#     mid = "white",
#     high = "#D73027",
#     midpoint = 0,
#     limits = c(-1, 1),
#     name = "Correlation"
#   ) +
#   labs(
#     title = "Correlation Heatmap of Spotify Audio Features",
#     x = "",
#     y = ""
#   ) +
#   theme_minimal(base_size = 13) +
#   theme(
#     axis.text.x = element_text(angle = 45, hjust = 1),
#     panel.grid = element_blank()
#   )
# 
# #music mode box and whisker (not used)
# library(ggplot2)
# 
# ggplot(df_clean, aes(x = mode, y = popularity, fill = mode)) +
#   geom_boxplot(alpha = 0.8, outlier.alpha = 0.3) +
#   scale_fill_manual(values = c("#6AAED6", "#F28E2B")) +
#   labs(
#     title = "Popularity Distribution by Musical Mode",
#     x = "Mode (0 = Minor, 1 = Major)",
#     y = "Popularity Score"
#   ) +
#   theme_minimal(base_size = 14) +
#   theme(legend.position = "none")
# 
# ## Top 10 genre box adn whisker
# library(dplyr)
# library(ggplot2)
# 
# top_genres <- df_clean %>%
#   count(genre) %>%
#   top_n(10, n) %>%
#   pull(genre)
# 
# df_top <- df_clean %>%
#   filter(genre %in% top_genres)
# 
# ggplot(df_top, aes(x = genre, y = popularity, fill = genre)) +
#   geom_boxplot(alpha = 0.8, outlier.alpha = 0.25) +
#   labs(
#     title = "Popularity Distribution Across Top 10 Genres",
#     x = "Genre",
#     y = "Popularity Score"
#   ) +
#   theme_minimal(base_size = 13) +
#   theme(
#     axis.text.x = element_text(angle = 45, hjust = 1),
#     legend.position = "none"
#   )
# 
# ## loudness vs popularity
# df_trim <- df_clean %>%
#   filter(loudness < -4)
# 
# ggplot(df_trim, aes(x = loudness, y = popularity)) +
#   geom_point(alpha = 0.08, color = "gray40") +
#   geom_smooth(
#     method = "gam",
#     formula = y ~ s(x, bs = "cs"),
#     color = "steelblue",
#     linewidth = 1.3,
#     se = TRUE
#   ) +
#   labs(
#     title = "Relationship Between Loudness and Popularity",
#     x = "Loudness (dB)",
#     y = "Popularity Score (0–100)"
#   ) +
#   theme_minimal(base_size = 14)
