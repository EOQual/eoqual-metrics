#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
from scipy import signal

def gmsd(GT, P, rescale=True, return_map=True):
    """
    Compute Gradient Magnitude Similarity Deviation (GMSD) IQA metric
    (Xue et al., 2014). This implementation is a translation of the
    reference Matlab implementation provided by the authors of
    (Xue et al., 2014).

    https://github.com/bwohlberg/sporco/blob/master/sporco/metric.py

    STATUT LICENCE (voir THIRD_PARTY_LICENSES.md, racine du dépôt) :
    BSD-3-Clause (vérifié) — compatible avec la licence MIT d'eoqual-metrics,
    notice à conserver. Algorithme par défaut de `gmsd`.

    Parameters
    ----------
    GT : npt.NDArray
        first (original) input image
    P : npt.NDArray
        second (deformed) input image
    rescale : bool, optional (default True)
      Rescale inputs so that `vref` has a maximum value of 255, as assumed
      by reference implementation
    return_map : bool, optional (default False)
      Flag indicating whether quality map should be returned in addition to
      scalar score

    Returns
    -------
    float
      GMSD IQA metric
    npt.NDArray
      Quality map
    """

    # Input images in reference code on which this implementation is
    # based are assumed to be on range [0,...,255].
    if rescale:
        scl = (255.0 / GT.max())
    else:
        scl = np.float32(1.0)

    T = 170.0

    #TODO: 2 --> 1 - Pourquoi 2 ???
    dwn = 1
    dx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0
    dy = dx.T

    ukrn = np.ones((2, 2)) / 4.0
    ave_Y1 = signal.convolve2d(scl * GT, ukrn, mode='same', boundary='symm')
    ave_Y2 = signal.convolve2d(scl * P, ukrn, mode='same', boundary='symm')
    Y1 = ave_Y1[0::dwn, 0::dwn]
    Y2 = ave_Y2[0::dwn, 0::dwn]

    Ix_Y1 = signal.convolve2d(Y1, dx, mode='same', boundary='symm')
    Iy_Y1 = signal.convolve2d(Y1, dy, mode='same', boundary='symm')
    grd_map1 = np.sqrt(Ix_Y1**2 + Iy_Y1**2)

    Ix_Y2 = signal.convolve2d(Y2, dx, mode='same', boundary='symm')
    Iy_Y2 = signal.convolve2d(Y2, dy, mode='same', boundary='symm')
    grd_map2 = np.sqrt(Ix_Y2**2 + Iy_Y2**2)

    quality_map = (2*grd_map1*grd_map2 + T) / (grd_map1**2 + grd_map2**2 + T)
    score = np.std(quality_map)

    if return_map:
        return (score, quality_map)
    else:
        return score

#EOF