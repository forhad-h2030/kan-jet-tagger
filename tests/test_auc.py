import numpy as np

def roc_auc(y_true, scores):
    if len(np.unique(y_true)) < 2: return 0.5
    order = np.argsort(scores); y, s = y_true[order], scores[order]
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0: return 0.5
    ranks = np.empty(len(y), dtype=np.float64)
    start = 0
    while start < len(y):
        end = start + 1
        while end < len(y) and s[end] == s[start]: end += 1
        ranks[start:end] = 0.5 * (start + end - 1) + 1.0
        start = end
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

y = np.array([0, 0, 1, 1])
s1 = np.array([0.1, 0.4, 0.6, 0.9])
print("Perfect:", roc_auc(y, s1))
s2 = np.array([0.6, 0.9, 0.1, 0.4])
print("Inverse:", roc_auc(y, s2))

