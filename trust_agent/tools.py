"""The agent's tools: four classifiers, a calibrator and a novelty detector."""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TOOL_NAMES = ["logreg", "svm", "rf", "hgb"]
PRIMARY = "logreg"  # cheapest tool, tried first


def build_tools(X, y, seed):
    """Fit all tools on the training data. Hyperparameters of the linear and kernel models are
    tuned by 5-fold CV on the training data only, so every baseline is a tuned baseline."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    tools = {}
    tools["logreg"] = GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {"logisticregression__C": [0.03, 0.1, 0.3, 1, 3]}, cv=cv, scoring="neg_log_loss").fit(X, y)
    tools["svm"] = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        {"svc__C": [0.5, 1, 3]}, cv=cv, scoring="neg_log_loss").fit(X, y)
    tools["rf"] = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=seed).fit(X, y)
    tools["hgb"] = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, random_state=seed).fit(X, y)
    return tools


def tool_probs(tools, X):
    """Malignant probability from every tool, shape (n_cases, n_tools)."""
    return np.column_stack([tools[n].predict_proba(X)[:, 1] for n in TOOL_NAMES])


class Platt:
    """Platt scaling on the logit of a probability, fitted on the validation set."""

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1.0).fit(self._z(p), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(self._z(p))[:, 1]

    @staticmethod
    def _z(p):
        p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)


class Novelty:
    """Distance of a case from the training population (Mahalanobis, Ledoit-Wolf covariance)."""

    def fit(self, X):
        self.scaler = StandardScaler().fit(X)
        self.cov = LedoitWolf().fit(self.scaler.transform(X))
        return self

    def score(self, X):
        return np.sqrt(self.cov.mahalanobis(self.scaler.transform(X)))
