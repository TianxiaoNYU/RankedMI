"""Profiles from AnnData objects (Scanpy/Squidpy conventions), without importing anndata."""
import numpy as np
from .profiles import profile


def from_anndata(adata, label_key, sample_key=None, spatial_key='spatial', graph_key=None, k=10, min_cells=10,
                 statistic='moran', radius=None):
    """Ranked profile of every sample in an AnnData object.

    Coordinates are read from ``adata.obsm[spatial_key]`` and labels from ``adata.obs[label_key]``. With
    ``graph_key`` (for example ``'spatial_connectivities'`` from ``squidpy.gr.spatial_neighbors``), the stored
    graph is used, restricted to each sample and row-standardized; otherwise a k-nearest-neighbour graph (or a
    fixed-radius graph when ``radius`` is given) is built per sample. Returns a dict of sample name to Profile.
    """
    labels = np.asarray(adata.obs[label_key]).astype(str)
    samples = np.full(adata.n_obs, 'all', dtype=object) if sample_key is None else np.asarray(adata.obs[sample_key])
    xy = None if graph_key is not None else np.asarray(adata.obsm[spatial_key])[:, :2]
    out = {}
    for s in dict.fromkeys(samples):
        idx = np.flatnonzero(samples == s)
        if graph_key is not None:
            g = adata.obsp[graph_key][idx][:, idx]
            out[s] = profile(labels=labels[idx], graph=g, min_cells=min_cells, statistic=statistic,
                             meta={'sample': s})
        else:
            out[s] = profile(xy[idx], labels[idx], k=k, min_cells=min_cells, statistic=statistic, radius=radius,
                             meta={'sample': s})
    return out
