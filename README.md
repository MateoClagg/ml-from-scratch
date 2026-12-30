# Machine learning from scratch

I wrote these models by hand in NumPy to understand the math behind them. I started with two ways to fit a line and ended up deriving a text classifier on paper. The notebooks show my original training loops, plots and evaluation results.

**[Start with pose estimation](notebooks/03-pose-and-lda.ipynb)** if you’re interested in computer vision. I used a set of reference views to estimate a boat’s orientation. Each image had 16,384 pixels. After centering, I kept 17 principal components and matched each test image to the closest reference in that smaller space.

Across 64 test views, the mean error was **0.645°**. That's for a single object rotating about one axis. The second half of the notebook explores a different question using clothing images. How much does it help to know the class labels when choosing a projection?

## The original notebooks

| Notebook | What I tried | What happened |
| --- | --- | --- |
| [1 · Regression](notebooks/01-regression.ipynb) | Fit movie scores with gradient descent and the normal equation, then change the features in a housing model. | The movie slopes agreed within 0.00022. The more complicated housing features increased training error. |
| [2 · Classification](notebooks/02-classification.ipynb) | Extend my binary logistic classifier to three classes using softmax. | Five random splits averaged 87.20% on student outcomes and 97.33% on Iris. |
| [3 · Pose estimation and LDA](notebooks/03-pose-and-lda.ipynb) | Compare nearest-view matching with a classifier based on class centroids. | Fashion-MNIST accuracy was 77.7% overall, but only 40.5% for class 6. |
| [4 · Decision trees](notebooks/04-trees.ipynb) | Implement entropy, recursively split the data and combine 25 bootstrapped trees. | Voting got three more passengers right out of 418. |
| [5 · Review classification](notebooks/05-review-classifier.ipynb) | Compare word presence, counts and TF-IDF with multinomial Naive Bayes. | The two simpler encodings both beat the one I expected to win. |

The [original regression plot](figures/regression.png) shows why I compared the coefficients numerically. The two fitted lines almost completely overlap.

## When my prediction was wrong

I expected TF-IDF to help by downweighting common words. On the 400 synthetic reviews, raw counts classified every review correctly across the original folds. TF-IDF missed 17. The mistakes went in a surprising direction: one- and two-star reviews came back as four or five stars.

![Original confusion matrices for bag of words and TF-IDF](figures/sentiment.png)

I thought length might explain the mistakes. The missed reviews averaged 13.0 words, compared with 11.8 for the others. That was weak evidence. I also noticed that my first comparison reshuffled the folds for each method. In a [later rerun with fixed folds](experiments/README.md), the gap narrowed. Those are separate experiments.

## From notebook to package

The notebooks preserve my original implementations, including their limitations. I removed assignment prompts, raw data previews and long output logs. I used AI for conceptual hints, debugging and some plots. The later refactor and comparison experiments were AI-assisted.

- [Math behind the models](MATH.md) walks through the gradients, projections and probability calculations.
- [NumPy package](scratchml/) contains the revised implementations. For example, the original tree ensemble sampled rows. The package also samples features at each split.
- [Runnable lab](experiments/lab.ipynb) uses generated data when you don’t have the original course files.
- [Package examples and benchmarks](experiments/package.md) compare the revised models against scikit-learn.

The first five notebooks are for reading with saved outputs. Rerunning them requires the datasets named in each notebook and the packages imported there. The original CSV files and course images are excluded.
