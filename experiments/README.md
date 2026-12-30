# Six experiments from the notebooks

Run from the repository root after installing the package. [The lab](lab.ipynb) includes saved outputs from the public examples. Those examples use generated inputs. The tables below also report separate reruns on my original course data, which is excluded.

```sh
python -m experiments.pose
python -m experiments.studies
python -m unittest
```

## 1. How close is the nearest reference view?

I used 128 evenly spaced grayscale views of a boat and 64 test views at continuous angles. I centered the training images, fitted PCA to keep at least 90% of the variance and projected each test image using the training mean. The closest training vector by Euclidean distance gives an orientation of $360i/128$ degrees for zero-based index $i$.

| Input | PCA axes | Variance kept | Mean angular error | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Generated marker | 12 | 90.11% | 0.761° | 1.313° |
| Original boat images | 17 | 90.77% | 0.645° | 1.320° |

The original metric used absolute subtraction. For a 359° prediction and a 1° label, that gives 358°. The new metric wraps the difference with atan2 and gives 2°. None of these 64 boat predictions crossed the boundary, so the measured mean stayed the same. This estimates one orientation from a fixed library of views. It does not measure generalization to new objects.

On the generated marker, keeping six components gave a mean error of 73.132°. With twelve it fell to 0.761°. The long body looks the same after a half-turn. A small tip distinguishes the ends, and the larger basis preserves enough detail to resolve the ambiguity. The notebook shows the sweep, including the 95th-percentile error near 180° at six components.

## 2. Does gradient descent match least squares?

On the movie ratings data, both methods reached 15.2101 audience-score points of held-out RMSE. Half the training MSE fell from 1,977.143 to 266.272 after 25 updates, then 123.656 before the last update. Solver agreement verifies the optimization. It says little about whether critic score alone explains audience preferences.

## 3–4. Does a more flexible classifier generalize?

I trained on passenger class, family counts and a binary sex indicator in the Titanic training file. I reserved a stratified 20% split with seed 42 and fitted the scaling on training rows.

| Model | Train | Held out |
| --- | ---: | ---: |
| Logistic regression | 79.66% | 81.46% |
| Depth 2 tree | 78.40% | 79.78% |
| Depth 9 tree | 82.05% | 78.65% |
| 25-tree forest | 81.35% | 81.46% |

Increasing depth improved training accuracy and hurt the held-out result. The forest tied the simpler linear model on this split. The public example instead uses a radial boundary to expose what a linear model misses.

## 5. Why did TF-IDF underperform?

I held the five stratified folds, tokenization, per-fold vocabulary and Naive Bayes smoothing fixed. The original weighting here is $\max(0,\log(N/(1+df)))$. The package uses $1+\log((1+N)/(1+df))$. Both multiply normalized counts. The second change affects the scale of the evidence relative to the class prior as well as the relative importance of words.

| Features | Fold accuracy (%) | Mean |
| --- | --- | ---: |
| Binary presence | 100 / 100 / 100 / 100 / 100 | 100% |
| Counts | 100 / 100 / 100 / 100 / 100 | 100% |
| Original IDF | 100 / 100 / 97.50 / 100 / 98.72 | 99.24% |
| Smoothed IDF | 100 / 100 / 100 / 100 / 100 | 100% |

The original review corpus was synthetic. This rerun changes the split protocol from the original submission. These results show sensitivity to the weighting formula on this corpus. They cannot establish superiority on real reviews.

## 6. Do nearby words have the same sentiment?

My original embedding put some opposite-sentiment words close together. In the public toy corpus, “hated” and “terrific” occur in exactly the same documents with equal counts. Their projected distance is effectively zero. The SVD sees document context, not sentiment labels.

## Rerun with local inputs

Install Pillow for the optional boat loader. Point it at a folder with Train/UnProcessed, Test/Boat32/UnProcessed and Test/RandAng.txt. Images are numbered from img_0.png and angles are in radians. The CSV options are independent. Omitted inputs use the generated examples.

```sh
python -m experiments.pose --boat path/to/Boat
python -m experiments.studies --movies MovieData.csv --passengers train.csv --reviews reviews_train.csv
```

See [studies.py](studies.py) for the exact CSV headers. Use five or more examples per rating for five-fold validation.
