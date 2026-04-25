import string
from collections import Counter, defaultdict

import numpy as np


def one_hot_encode(review_text, vocab_list):
    translator = str.maketrans('', '', string.punctuation)
    clean_text = review_text.translate(translator).lower()
    word_list = clean_text.split(' ')
    return np.array([1 if word in word_list else 0 for word in vocab_list])


def bag_of_words_encode(review_text, vocab_list):
    translator = str.maketrans('', '', string.punctuation)
    clean_text = review_text.translate(translator).lower()
    word_list = clean_text.split(' ')
    word_freq = Counter(word_list)
    return np.array([word_freq[word] for word in vocab_list])


def compute_idf(reviews, vocab_list):
    translator = str.maketrans('', '', string.punctuation)
    cleaned_split_reviews = [text.translate(translator).lower().split(' ') for text in reviews]
    word_doc_count = defaultdict(int)
    for word in vocab_list:
        for doc in cleaned_split_reviews:
            if word in doc:
                word_doc_count[word] += 1
    return np.array([np.log(len(reviews) / (1 + word_doc_count[word])) for word in vocab_list])


def tfidf_encode(review_text, vocab_list, idf_values):
    translator = str.maketrans('', '', string.punctuation)
    clean_text = review_text.translate(translator).lower()
    word_list = clean_text.split(' ')
    word_freq = Counter(word_list)
    tf_values = np.array([word_freq[word] / len(word_list) for word in vocab_list])
    tf_idf = tf_values * idf_values
    return tf_idf
