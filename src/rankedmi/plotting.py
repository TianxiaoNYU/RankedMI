"""Step plots of ranked profiles (requires matplotlib)."""
import numpy as np


def plot_profiles(profiles, ax=None, labels=None, colors=None, **kwargs):
    """Draw ranked profiles as step functions on the fractional-rank axis."""
    import matplotlib.pyplot as plt
    ax = plt.gca() if ax is None else ax
    profiles = list(profiles.values()) if isinstance(profiles, dict) else list(profiles)
    for i, p in enumerate(profiles):
        v = np.sort(np.asarray(getattr(p, 'values', p), float))[::-1]
        ax.step(np.arange(len(v)+1)/len(v), np.r_[v, v[-1]], where='post',
                label=None if labels is None else labels[i], color=None if colors is None else colors[i], **kwargs)
    ax.set_xlim(0, 1)
    ax.set_xlabel('Fractional population rank')
    ax.set_ylabel("Moran's I")
    return ax
