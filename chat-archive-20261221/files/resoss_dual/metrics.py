from data import *
from scipy.stats import beta
def cvar99(loss):
    """Mean of the largest 1% with the exact fractional boundary observation."""
    if not len(loss):
        return np.nan
    ordered = np.sort(loss)[::-1]
    k, rem = divmod(len(loss), 100)
    return (100 * ordered[:k].sum() + rem * ordered[k]) / len(loss)


def exact(k, n):
    """Two-sided pointwise 95% Clopper-Pearson limits, conditional on activation."""
    if n == 0:
        return np.nan, np.nan
    return (0. if k == 0 else beta.ppf(.025, k, n-k+1),
            1. if k == n else beta.ppf(.975, k+1, n-k))


def mean(x):
    return x.mean() if len(x) else np.nan


