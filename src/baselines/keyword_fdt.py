"""B8 Keyword-FDT: Mukhopadhyay-style INPUT DESIGN (chi^2 top-k unigrams, TF-IDF weights,
FCM-FPC fuzzification with T auto in 2..5) fed to OUR FDT. An honest reimplementation of the
input design of [1], not an exact reproduction of that paper."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2


class KeywordFeatures:
    def __init__(self, top_k: int = 9, min_df: int = 5):
        self.top_k, self.min_df = top_k, min_df

    def fit(self, texts, y):
        self.vec_ = TfidfVectorizer(ngram_range=(1, 1), min_df=self.min_df, max_df=0.9, sublinear_tf=True,
                                    stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
        X = self.vec_.fit_transform(texts)
        scores, _ = chi2(X, y)
        scores = np.nan_to_num(scores)
        self.idx_ = np.argsort(-scores)[: self.top_k]
        self.words_ = self.vec_.get_feature_names_out()[self.idx_].tolist()
        Xk = X[:, self.idx_].toarray()
        self.max_ = Xk.max(0) + 1e-12
        return self

    def transform(self, texts):
        Xk = self.vec_.transform(texts)[:, self.idx_].toarray()
        return np.clip(Xk / self.max_, 0, 1)        # scale to [0,1] with train max
