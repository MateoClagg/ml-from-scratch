# Machine learning from scratch

I implemented the original models by hand in NumPy, starting from the math behind each algorithm. The part that took me the longest was multinomial Naive Bayes. I wrote the derivation on paper before I could see how the probability calculation turned into a matrix product.

[Follow the derivations](MATH.md) · [Read the equation tests](test_math.py) · [Compare against scikit-learn](compare.py)

The estimators use NumPy for array operations and linear algebra. I wrote the loss gradients, split criteria, projections and probability calculations directly. Scikit-learn supplies the Wine data and reference models for the comparison. I used AI for conceptual hints, debugging, visualization and the later package refactor.

## What can you lose by keeping 99.75% of the variance?

![PCA projects both classes onto overlapping ranges, while the supervised LDA projection separates them.](projection.png)

The first principal component retained **99.75% of the variance**, yet logistic regression got only **97 of 200** test labels right. With a single LDA component, the same classifier got **200 of 200** right.

One feature is high-variance Gaussian noise. The other is a noisy copy of the class label. I deliberately left the inputs on different scales. PCA favors the noisy axis because it explains most of the spread. LDA uses labels to find separation relative to within-class scatter. Both projections were fitted on training rows and scaled after projection. This synthetic example isolates a failure mode. Try standardizing the inputs first and checking how many axes PCA retains.

## A question from my review classifier

I expected TF-IDF to beat raw counts because it downweights common words. In my original synthetic review experiment, binary features and raw counts both scored perfectly across the folds. TF-IDF made mistakes in a surprising direction. Some one- and two-star reviews got four or five stars.

My first guess was review length. The misclassified reviews averaged 13.0 words and the correctly classified ones averaged 11.8. That didn't give me much evidence for the explanation. A better next test would hold the folds and vocabulary fixed and compare each word's contribution to the score before and after weighting. The [worked example](MATH.md#multinomial-naive-bayes) shows how to inspect that score.

I reran the comparison with the same vocabulary and folds for each weighting. The original IDF formula averaged 99.24% and the smoothed version reached 100%. [See the controlled comparison and pose results](experiments/README.md) or [run the notebook](experiments/lab.ipynb).

## Try it

Python 3.10+ and NumPy are enough for the models and tests.

```sh
python -m pip install .
python -m unittest -v
```

```python
from scratchml import MultinomialNB, Vectorizer

reviews = ["great edge grip", "stable on ice", "poor grip", "poor stability"]
features = Vectorizer("count").fit(reviews)
model = MultinomialNB().fit(features.transform(reviews), ["+", "+", "-", "-"])
print(model.predict(features.transform(["stable grip", "poor"])))
```

## Reference comparison

```sh
python -m pip install ".[compare]"
python compare.py
```

To recreate the figure, install `python -m pip install ".[plot]"` and run `python plot_projection.py`.

Mean test accuracy and standard deviation across ten stratified splits of the Wine dataset bundled with scikit-learn. Each run trains on 133 observations and evaluates on the same 45 held-out rows for both implementations. Split seeds range from 0 to 9. Each feature is standardized using training statistics only.

| Classifier | NumPy | scikit-learn |
|---|---:|---:|
| Multiclass logistic regression | 99.11 ± 1.09% | 98.89 ± 1.11% |
| Entropy tree | 94.00 ± 2.99% | 93.56 ± 2.71% |
| Random forest | 97.78 ± 1.72% | 98.22 ± 1.66% |

One prediction changes a split's accuracy by 2.22 percentage points. These small average differences give me a sanity check on the implementations. The splits overlap, the reference logistic model uses regularization, and the trees can break ties differently. The results don't establish a performance ranking. Reference run used Python 3.13, NumPy 2.3.5 and scikit-learn 1.7.2.

## What changed as I tested the models

| Source | Implementation decision |
|---|---|
| [Linear regression](scratchml/linear.py) | My first version inverted the normal equations. Duplicated columns make that matrix singular. I now compare batch gradient descent with a least-squares solve. |
| [Logistic regression](scratchml/logistic.py) | Subtracting the maximum logit per row keeps large scores from overflowing. Mapping class indices back to their original labels also supports strings. |
| [PCA and LDA](scratchml/projection.py) | Treating rows as samples puts feature directions in the right singular vectors. Regularizing within-class scatter keeps the LDA solve defined with duplicate observations. |
| [Trees and forests](scratchml/trees.py) | Bootstrapping alone gave me bagged trees. The forest now samples features at each split. Cumulative class counts let one sorted pass score every candidate threshold. |
| [Text](scratchml/text.py) and [Naive Bayes](scratchml/bayes.py) | Training data now determines the vocabulary and number of classes. Smoothing keeps unseen terms from wiping out a class score. |

The models operate on dense arrays. My tree implementation stops when no split has positive gain, so it can miss interactions such as perfectly balanced XOR. The text features are intended for small vocabularies. The comparison and plot run separately from the model package. The original reviews and course datasets are excluded.
