"""
Supporting methods for the MSSP tutorial:
  "An Open-source Supported Guide to High-speed Camera Based
   Structural Dynamics Identification"

Submodules
----------
data           On-demand download of the measured data from Zenodo.
utils          Image/video I/O and basic array helpers.
calibration    Camera calibration and projection matrix construction.
triangulation  Geometric (DLT) and frequency-domain 3-D reconstruction.
modal          FRF estimation, modal identification (LSCF/LSFD), and MAC.
synthetic      Synthetic measurement chain for the error-propagation example.
visualization  Plotting helpers used throughout the tutorial notebook.
"""

from methods import data, utils, calibration, triangulation, modal, synthetic, visualization

__all__ = ["data", "utils", "calibration", "triangulation", "modal", "synthetic", "visualization"]
