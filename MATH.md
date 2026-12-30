# From equations to NumPy

Each row of $X$ represents one observation. Each column represents a feature. The [equation tests](tests/test_math.py) check intermediate quantities that a final accuracy score can hide.

## Multinomial Naive Bayes

When I wrote this out on paper, I had to keep two denominators straight. The prior counts **documents**. The conditional probability counts **tokens**.

Let $N_c$ count documents in class $c$, $n_{cj}$ count occurrences of token $j$ in that class, and $V$ be vocabulary size. With additive smoothing $\alpha$,

$$
\pi_c = \frac{N_c}{N}, \qquad
\theta_{cj} = \frac{n_{cj}+\alpha}{\sum_k n_{ck} + \alpha V}.
$$

For a fixed document, the multinomial coefficient and the evidence are the same for every candidate class. Dropping those terms and taking logs gives the score

$$
s_c(x)=\log\pi_c+\sum_j x_j\log\theta_{cj}.
$$

In [bayes.py](scratchml/bayes.py), the rows of the probability table correspond to classes. Transposing the table makes each column of the product a class score.

~~~python
scores = x @ self.log_prob_.T + self.log_prior_
~~~

Take a two-word vocabulary. Class A has two documents with combined counts $(3,1)$. Class B has one document with counts $(0,2)$. Adding one to every count gives the following scores for a new document containing just the second word once.

| Class | Prior | Probability of second word | Prior × likelihood |
|---|---:|---:|---:|
| A | 2/3 | 2/6 | 2/9 |
| B | 1/3 | 3/4 | 1/4 |

B wins despite having half as many training documents. Repeating the word adds another log-likelihood term without changing the prior. With no known words, only the prior remains.

## Word embeddings and context

In my review notebook, *hated* and *disgusting* appeared near *terrific* and *excellent*. That surprised me because I was reading distance as sentiment. The matrix I built described which reviews contained each word. Opposite opinions can appear in similar contexts, and a two-dimensional projection can also discard differences.

For document counts $X$, take the SVD of the word-by-document matrix $X^\top=U\Sigma V^\top$. The [word vectors](scratchml/text.py) are rows of $U_k\Sigma_k$. At full rank their inner products reproduce $X^\top X$. That gives a test independent of the arbitrary sign of each singular vector.

The vectorizer also supports presence, counts and TF-IDF. For the last option the implementation uses

$$
x_{dj}=\frac{n_{dj}}{\max(1,\sum_k n_{dk})}
\left[1+\log\frac{1+N}{1+\mathrm{df}_j}\right].
$$

The denominator counts tokens in the training vocabulary. The smoothed IDF stays positive, which matters when passing features to a multinomial model. Weighted inputs give a heuristic score because fractional weights no longer represent literal event counts.

## Regression and cross-entropy

For [linear regression](scratchml/linear.py), append a bias column to $X$ and minimize $J=\lVert Xw-y\rVert^2/(2n)$. Differentiating the residual gives

$$
\nabla_w J = X^\top(Xw-y)/n.
$$

The gradient is a sum of feature vectors weighted by their residuals. My initial closed-form solution inverted $X^\top X$. Two identical columns are enough to make that fail. The package uses a least-squares solve as the reference for gradient descent.

For [softmax regression](scratchml/logistic.py), the loss for one example with correct class $t$ is $\log\sum_j e^{z_j}-z_t$. Differentiating each logit gives its predicted probability minus the corresponding one-hot entry. Stacking examples gives

$$
\nabla_W J = X^\top(P-Y)/n,\qquad
\nabla_b J = \frac{1}{n}\sum_i(P_i-Y_i).
$$

The matrix multiply has the same form as least squares. The residual has changed. Subtracting the row maximum before exponentiating cancels in the probability ratio. The test suite checks the actual first update against central differences of an independently calculated loss.

## PCA and LDA

For centered $X=U\Sigma V^\top$, [PCA](scratchml/projection.py) keeps the smallest $k$ for which $\sum_{i=1}^k\sigma_i^2/\sum_i\sigma_i^2$ meets the target. My original image notebook put one image per column. Switching to one image per row moved the feature basis from the left singular vectors to the right.

LDA asks which direction maximizes class separation relative to within-class spread. In terms of class means $\mu_c$ and global mean $\mu$,

$$
S_W=\sum_c\sum_{i:y_i=c}(x_i-\mu_c)(x_i-\mu_c)^\top,\qquad
S_B=\sum_c N_c(\mu_c-\mu)(\mu_c-\mu)^\top.
$$

Factor $S_W+\lambda I=LL^\top$. Solving the symmetric eigenproblem for $L^{-1}S_B L^{-\top}$ gives directions $Q$ in whitened coordinates. Mapping back with $W=L^{-\top}Q$ gives $W^\top(S_W+\lambda I)W=I$, which the tests verify. The implementation uses triangular systems through NumPy's linear solver.

## Trees and forests

[Each split](scratchml/trees.py) starts with class proportions $p_c$ and entropy $H=-\sum_{c:p_c>0}p_c\log_2 p_c$. A candidate partitions the parent into groups $L$ and $R$.

$$
G=H_{\rm parent}-\frac{|L|}{n}H_L-\frac{|R|}{n}H_R.
$$

My first version built a mask for every threshold. Sorting one feature and accumulating class counts gives the left histogram at every boundary. Subtracting it from the parent histogram gives the right one. Equal values must stay together.

The forest draws a bootstrap sample for each tree and a fresh subset of features at each node. It returns a majority vote. Ties go to the first sorted class label.
