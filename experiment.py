"""Split conformal prediction in a dozen lines."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 47


def prediction_sets(p_cal, y_cal, p_new, alpha):
    scores = 1 - p_cal[np.arange(len(y_cal)), y_cal]
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    q = np.quantile(scores, level, method="higher")
    return 1 - p_new <= q


def run():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.6, random_state=SEED, stratify=y)
    Xcal, Xte, ycal, yte = train_test_split(Xrest, yrest, test_size=0.5, random_state=SEED, stratify=yrest)
    model = LogisticRegression(C=0.05, max_iter=3000).fit(Xtr, ytr)
    rows = []
    for alpha in (0.2, 0.1, 0.05, 0.01):
        sets = prediction_sets(model.predict_proba(Xcal), ycal, model.predict_proba(Xte), alpha)
        rows.append({"target": 1 - alpha, "coverage": sets[np.arange(len(yte)), yte].mean(),
                     "average_set_size": sets.sum(1).mean()})
    table = pd.DataFrame(rows)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    a.plot(table.target, table.coverage, "o-")
    a.plot(table.target, table.target, "k--", lw=1)
    a.set_title("coverage vs target")
    b.plot(table.target, table.average_set_size, "o-", color="#d9531e")
    b.set_title("labels per set")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
