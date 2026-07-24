from sklearn.linear_model import LogisticRegression


# ─────────────────────────────────────────────────────────────────────────────
# CLASSIFIER
# Thin wrapper around LogisticRegression that exposes the interface used by
# active_learner and the swipe/done screens.  Swap this class for a different
# model later without touching anything else.
# ─────────────────────────────────────────────────────────────────────────────
class SmartSwipeClassifier:
    """Wraps LogisticRegression with a stable fit/predict_proba/predict API."""

    def __init__(self):
        self._model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)

    def fit(self, X, y):
        self._model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self._model.predict_proba(X)

    def predict(self, X):
        return self._model.predict(X)
