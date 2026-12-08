"""Ranked Moran's I profiles: compare tissue organization without matched cell-type labels.

>>> import rankedmi as rmi
>>> p = rmi.profile(xy, labels)                    # ranked profile of one section
>>> d = rmi.distance(p, q, mode='centered')         # exact 2-Wasserstein distance
>>> res = rmi.group_test(profiles, groups)          # permutation test on group barycenters
"""
from .profiles import Profile, profile, knn_graph, radius_graph, row_standardize, autocorrelation
from .distances import (distance, distance_matrix, quantile_matrix, barycenter, concentration, group_test,
                        GroupTestResult, transform)
from .io import from_anndata

__version__ = '0.1.0'
__all__ = ['Profile', 'profile', 'knn_graph', 'radius_graph', 'row_standardize', 'autocorrelation', 'distance',
           'distance_matrix', 'quantile_matrix', 'barycenter', 'concentration', 'group_test', 'GroupTestResult',
           'transform', 'from_anndata']
