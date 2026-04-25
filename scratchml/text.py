import string
from collections import Counter, defaultdict

import numpy as np


def one_hot_encode(review_text, vocab_list):
    translator = str.maketrans('', '', string.punctuation)
    clean_text = review_text.translate(translator).lower()
    word_list = clean_text.split(' ')
    return np.array([1 if word in word_list else 0 for word in vocab_list])
