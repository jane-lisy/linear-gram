source("src/utils.R")

p20 <- -117.93909454345705
p80 <- -69.045068359375

read.csv("aux/results/example.csv") %>%
  # convert count to density
  mutate(count = count / sum(count)) %>%
  mutate(cond_filter = (model_p_bin_start >= p80 & gram == "False") | (model_p_bin_start <= p20 & gram == "True")) %>%
  filter(cond_filter) %>%
  ggplot(aes(x = model_p_bin_start, y = count,
             colour = gram, fill = gram)) +
  # geom_density(stat = "identity", alpha = 0.5, linewidth = 0.3) +
  geom_histogram(stat = "identity", position = "dodge",
                 alpha = 1, linewidth = 0) +
  labs(x = "Sentence p", y = "Density", fill = "gram") +
  # remove y axis ticks and labels
  theme_minimal() +
  theme(axis.ticks.y = element_blank(),
        axis.text.y = element_blank()) -> p

ggsave("aux/example.pdf", plot = p, width = 3.5, height = 2)
