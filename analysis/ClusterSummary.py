#!/usr/bin/env python
"""Read cluster or frame data, print meta data and statistics

Input files may contain clusters with their features (.yml or .csv written by mPIXdaq) or
only pixel frames (.yml, .clog, .txt, .pmf, .npy or .npz); in the latter case, clusters and
their features are determined first. For formats without meta data, the exposure time per
frame must be specified with option -a. Option -w writes the cluster features to a .csv file.

Default cuts on cluster features are used to classify clusters as  ɑ, β or γ signatures.

  ɑ: round cluster shape and peaking energy distribution, high ionization per pixel
  β: shape is not round, low ionization per pixel, >4 pixels
  γ: low ionization per pixel, at most 4 pixels

All functionality is provided by class frameReader() and its base class clusterReader()
from package mpixdaq.mpixhelpers; see there for a description of formats, cuts and methods.
"""

import os
from mpixdaq.mpixhelpers import frameReader

os.environ["QT_QPA_PLATFORM"] = "xcb"  # avoid wayland complaints
import matplotlib.pyplot as plt

if __name__ == "__main__":  # ------------------------------------------------------------------------
    # instantiate file reader
    reader = frameReader()
    # parse command line arguments
    reader.parse_args()
    print(" .... reading data, be patient ...", flush=True)
    # read data, set selection masks, collect and print statistics, write .csv file if requested
    reader()
    # plot energy distributions
    fig = reader.plot()
    plt.show()
