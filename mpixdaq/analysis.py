"""Analysis of pixel frames for mpixdaq

- class frameAnalyzer to find clusters of pixels in frames and determine their properties
- function classify() to select ɑ, β, γ and µ signatures based on cluster properties

This module depends neither on the miniPIX device nor on graphics.
"""

from typing import ClassVar

import numpy as np
import yaml
from scipy import ndimage


def classify(
    n_pix,
    circularity,
    flatness,
    emx,
    straightness=None,
    circularity_cut=0.5,
    flatness_cut=0.5,
    emx_cut=250,
    small_cut=4,
):
    """Classify clusters as ɑ, β, γ or µ signatures

    This is the only place where the selection is defined; it is used for the live
    display (mpixdaq.mpixGraphs) as well as for off-line analysis (mpixhelpers.clusterReader).

      ɑ: round cluster shape and peaking energy distribution, high ionization per pixel
      β: shape is not that of an ɑ, more than small_cut pixels, low ionization per pixel
      γ: up to small_cut pixels, low ionization per pixel
      µ: long and straight β-like tracks (a subset of β)

    A small fraction of clusters with high ionization per pixel, but without the shape
    of an ɑ, does not belong to any of these classes.

    Args: arrays (or pandas Series) with one entry per cluster
      - n_pix: number of pixels
      - circularity: ratio of minimal and maximal variance of cluster shape
      - flatness: ratio of maximal variances of energy distribution and cluster shape
      - emx: measure of ionization per pixel, i.e. maximum pixel energy (keV)
      - straightness: maximum of width and height divided by number of pixels (optional, for µ only)

    Args: cut values
      - small_cut: maximum number of pixels of small clusters
      - circularity_cut: minimum circularity of round clusters
      - flatness_cut: maximum flatness of peaking energy distributions
      - emx_cut: minimum value of deposited pixel energy for high ionization

    Returns: dictionary of boolean masks with keys 'alpha', 'beta', 'gamma', 'muon';
      'muon' is None if straightness is not given
    """

    is_small = n_pix <= small_cut
    is_high_dEdx = emx > emx_cut
    shape_is_alpha = (circularity >= circularity_cut) & ~(flatness > flatness_cut)

    is_beta = ~shape_is_alpha & ~is_small & ~is_high_dEdx
    return {
        'alpha': shape_is_alpha & is_high_dEdx,
        'beta': is_beta,
        'gamma': is_small & ~is_high_dEdx,
        'muon': None if straightness is None else is_beta & (straightness > 0.9) & (n_pix > 25),
    }


class frameAnalyzer:
    # names of cluster properties in files
    keys: ClassVar[list[str]] = [
        "time",
        "x_mean",
        "y_mean",
        "n_pix",
        "energy",
        "e_mx",
        "x_mn",
        "y_mn",
        "w",
        "h",
        "var_mx",
        "var_mn",
        "angle",
        "xE_mean",
        "yE_mean",
        "varE_mx",
        "varE_mn",
    ]

    def __init__(self, npx_x=256):
        """Analyze frame data and produce a list of cluster objects,

        Args:
          - npx_x: number of pixels per row of the sensor

        Input to __call__():  2d frame data, as obtained from miniPIXdaq.__call__()

        Produces:

          pixel_clusters: a list of tuples of format
            (x, y), n_pix, energy, e_mx, (x_mn, y_mn, w, h), (var_mx, var_mn), angle, (xEm, yEm), (varE_mx, varE_mn)
          with cluster properties

        Helper functions to store analysis results are included as static methods

        Another static method, cluster_summary() is particularly useful for on-line
        monitoring of incoming data and provides a summary of the properties
        of clusters in a pixel frame, returning
            - n_clusters: number of multi-pixel clusters
            - n_cpixels: number of pixels per cluster
            - circularity: circularity per cluster (ranging from 0. for linear, 1. for circular)
            - flatness:  ratio of maximum variances of pixel and energy distributions in clusters
            - straightness: max of width and height of bounding box divided by number of pixels
            - cluster_energies: energy per cluster
            - single_energies: energies in single pixels
        """

        self.npx_x = npx_x

        # set parameters for analysis
        # - structure for connecting pixels in scipy.ndimage.label
        self.label_structure = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
        #  - maximum number of clusters per frame
        self.max_n_clusters = 900
        self.warning_issued = False

        # initialize
        # - an empty numpy array for null results
        # - start-time
        self.t_start = None

        # initialize data members for results
        self.pixel_clusters = []  # result of __call__()
        self.cluster_pxl_lst = []  # result of find_connected()
        self.cluster_summary = None  # result of static method get_cluster_summary(pixel_clusters)

    def find_connected(self, f):
        """find connected areas in pixel image using label() from scipy.ndimage

        label() works with binary frame data (0/1 or False/True)

        Args:

          - frame: 2d-frame from the miniPIX

        Returns:

          - pixel_list: list of pixel coordinates for each cluster

            single pixels are collected in last list item (i.e. pixel_list[n_clusters]), where
            n_clusters, the number of clusters with 2 or more pixels,  is len(pixel_list) - 1;
            the list of unclustered pixels is pixel_list[n_clusters], and the number of
            single pixels is len(pixel_list[n_clusters]).
        """

        # initialize results lists, separating clusters fom single hits
        pixel_list = []
        sngl_pxl_list = []
        f_labeled, n_labels = ndimage.label(f > 0, structure=self.label_structure)

        # avoid analyzing unreasonably large number of clusters
        if n_labels > self.max_n_clusters:
            if not self.warning_issued:
                print(f"!!! frameAnalyzer: rejecting frames with > {self.max_n_clusters} clusters !")
                self.warning_issued = True
            return pixel_list

        # sort all pixels by cluster label in one go (much faster than searching the frame for each label);
        #   stable sorting preserves the order of pixels within clusters
        pixels = np.argwhere(f_labeled)
        labels = f_labeled[pixels[:, 0], pixels[:, 1]]
        pixels = pixels[np.argsort(labels, kind='stable')]
        # split at cluster boundaries, bincount()[1:] is the number of pixels per cluster
        for pl in np.split(pixels, np.cumsum(np.bincount(labels)[1:])[:-1]) if n_labels > 0 else []:
            if len(pl) == 1:
                # collect single pixels in one pixel list
                sngl_pxl_list.append(pl[0])
            else:
                pixel_list.append(pl)
        # append single pixels
        pixel_list.append(sngl_pxl_list)

        # alternative clustering using sclearn.cluster.DBSCAN (is a bit slower)
        # px_list = np.argwhere(f > 0)
        # cluster_result = DBSCAN(eps=1.5, min_samples=2, algorithm="ball_tree").fit(px_list)
        # clabels = self.cluster_result.labels_
        # pixel_list = []
        # for _l in set(clabels)):
        #     pl = px_list[clabels == _l]
        #     pixel_list.append(pl)

        return pixel_list

    def cluster_properties(self, f, pl):
        """
        Create a tuples with properties per cluster:
            - mean of x and y coordinates,
            - number of pixels,
            - total energy of cluster,
            - eigenvalues of covariance matrix and orientation (angle in range [-pi/2, pi/2])
            - mean x and y of energy distribution
            - minimal and maximal eigenvalues of the covariance matrix of the energy distribution

        Args:

            - f: pixel frame
            - pl: list of pixels contributing to cluster

        Returns:
            pixel_indices: list of pixel indices contributing to cluster
            cluster_properties: tuple with cluster properties; format
            (x, y), n_pix, energy, e_mx, (x_mn, y_mn, w, h), (var_mx, var_mn), angle, (xEm, yEm), (varE_mx, varE_mn) )

            x, y             : mean x- and y-position of cluster (in pixel numbers)
            n_pix            : number of pixels in cluster
            energy           : energy of cluster (= sum of pixel energies) in keV
            e_mx             : maximum pixel energy
            x_mn, y_mn, w, h : minimum x, y and width and height of bounding box
            var_mx, var_mn   : maximum and minimum variance of geometrical cluster shape (in pixels)
            angle            : orientation of cluster (0 = along x-axis, pi/2 = along y-axis)
            xE_mean, yE_mean : mean x and y of energy distribution  (in pixel numbers)
            varE_mx, varE_mn : maximum and minimum variance of energy distribution
        """

        npix = len(pl)
        if npix > 1:
            _y = pl[:, 0]  # row index =
            _x = pl[:, 1]  # column index = x
            pixel_indices = _x + self.npx_x * _y
            _v = f[_y, _x]
            # energy in cluster
            energy = _v.sum()
            # maximum pixel energy
            e_mx = _v.max()
            # bounding box of cluster
            x_mn = _x.min()
            y_mn = _y.min()
            w = _x.max() - x_mn + 1
            h = _y.max() - y_mn + 1
            #  - mean values of x and y and covariance matrix of pixel area
            x_mean = _x.mean(dtype=np.float32)
            y_mean = _y.mean(dtype=np.float32)

            # analyze cluster shape
            # - covariance matrix of cluster area
            _evals, _evecs = np.linalg.eigh(np.cov(_x, _y, ddof=0, dtype=np.float32))
            _idmx = 0 if _evals[0] > _evals[1] else 1
            var_mx, var_mn = _evals[_idmx], _evals[1 - _idmx]
            # orientation of cluster
            #   (eigenvectors are the columns of _evecs, i.e. (x, y) = _evecs[:, _idmx])
            angle = np.arctan2(_evecs[1, _idmx], _evecs[0, _idmx])
            if angle > np.pi / 2.0:
                angle -= np.pi
            elif angle < -np.pi / 2.0:
                angle += np.pi
            # - covariance matrix of energy distribution
            xEm = np.average(_x, weights=_v)
            yEm = np.average(_y, weights=_v)
            covmat = np.cov(_x, _y, aweights=_v, ddof=0, dtype=np.float32)
            # calculate eigenvalues and orientation
            _evals, _evecs = np.linalg.eigh(covmat)
            _idmx = 0 if _evals[0] > _evals[1] else 1
            varE_mx, varE_mn = _evals[_idmx], _evals[1 - _idmx]
        else:  # single-pixel object
            _y, _x = pl[0]
            pixel_indices = np.asarray([_x + self.npx_x * _y])
            x_mean = _x
            y_mean = _y
            energy = f[_y, _x]
            e_mx = energy
            x_mn = _x
            y_mn = _y
            w = 0.0
            h = 0.0
            var_mx, var_mn = (0, 0)
            angle = 0.0
            xEm, yEm = _x, _y
            varE_mx, varE_mn = (0, 0)

        pixel_properties = (
            (x_mean, y_mean),
            npix,
            energy,
            e_mx,
            (x_mn, y_mn, w, h),
            (var_mx, var_mn),
            angle,
            (xEm, yEm),
            (varE_mx, varE_mn),
        )
        return pixel_indices, pixel_properties

    # helper functions to store analyis results
    @staticmethod
    def write_csv(file, timestamp, clusters):
        """Write properites of all clusters in frame to csv file"""
        if clusters is None:
            print(f"{timestamp:.3f}", file=file)
            return

        for _xym, _npix, _energy, _e_mx, _bbox, _var, _angle, _xyEm, _varE in clusters:
            if _npix == 0:
                return
            print(
                f"{timestamp:.3f}, {_xym[0]:.2f}, {_xym[1]:.2f}, {_npix}, {_energy:.1f}, {_e_mx:.1f}"
                + f", {_bbox[0]:.1f}, {_bbox[1]:.1f}, {_bbox[2]:.1f}, {_bbox[3]:.1f}"
                + f", {_var[0]:.3f}, {_var[1]:.3f}, {_angle:.3f}"
                + f", {_xyEm[0]:.2f}, {_xyEm[1]:.2f}, {_varE[0]:.3f}, {_varE[1]:.3f}",
                file=file,
            )

    @staticmethod
    def cluster_record(timestamp, cluster):
        """Create list of rounded cluster properties, as stored in files

        Args:
          timestamp: recording time of frame
          cluster: tuple with cluster properties from cluster_properties()

        Returns: list of properties in the order given by frameAnalyzer.keys
        """
        _xym, _npix, _energy, _e_mx, _bbox, _var, _angle, _xyEm, _varE = cluster
        return [
            round(timestamp, 3),
            round(float(_xym[0]), 2),
            round(float(_xym[1]), 2),
            _npix,
            round(float(_energy), 1),
            round(float(_e_mx), 1),
            int(_bbox[0]),
            int(_bbox[1]),
            int(_bbox[2]),
            int(_bbox[3]),
            round(float(_var[0]), 3),
            round(float(_var[1]), 3),
            round(float(_angle), 3),
            round(float(_xyEm[0]), 2),
            round(float(_xyEm[1]), 2),
            round(float(_varE[0]), 3),
            round(float(_varE[1]), 3),
        ]

    @staticmethod
    def write_clusters(file, timestamp, frame, clusters, clustered_pixels):
        """Write properites of clusters in frame including pixel indices

        Args:
          file: file handle
          timestamp: recording time of frame
          fram: 1d numpy array with frame data
          clusters: cluster properties
          clustered_pixes:  list of list with indices of pixels belonging to each cluster

        Output:
          a yaml record per cluster
            [[list of cluster propertes ], [list of [pixel index, energy] pairs belonging to cluster]
          written to output file
        """

        if clusters is None:  # output empty frame
            print(' - ' + f"[[{round(timestamp, 3)}], []]\n", file=file)
            return

        #  else write cluster summary and pixel list
        for _i, _l in enumerate(clustered_pixels):
            if clusters[_i][1] == 0:  # no pixels
                continue
            _c_props = frameAnalyzer.cluster_record(timestamp, clusters[_i])
            # concatenate cluster properties and list with [pixel, energy] values
            print(
                ' - ' + yaml.dump([_c_props] + [np.column_stack((_l, frame[_l])).tolist()], default_flow_style=True),
                file=file,
            )

    @staticmethod
    def write_csvheader(file):
        """Write csv header line to file"""
        file.write(','.join(frameAnalyzer.keys) + '\n')

    @staticmethod
    def write_clusterheader(file):
        """Write header for cluster data to file"""
        print("# format of list entry with cluster properties:", file=file)
        print("keys: ", yaml.dump(frameAnalyzer.keys, default_flow_style=True), file=file)

    @staticmethod
    def get_cluster_summary(pixel_clusters):
        """summarize cluster properties from cluster tuples of format
              ( (x,y), n_pix, energy, e_mx, (x_mn, y_mn, w, h), (var_mx, var_mn), angle, (xE, yE), (varE_mx, VarE_mn))

        Args:

          - clusters: list of cluster tuples (as produced by frameAnalyzer.cluster_properties())

        Returns:

          - n_clusters: number of multi-pixel clusters
          - n_cpixels: number of pixels per cluster
          - circularity: circularity per cluster (0. for linear, 1. for circular)
          - flatness:  ratio of maximum variances of pixel and energy distributions in clusters
          - straightness: max of width and height of bounding box divided by number of pixels
          - cluster_energies: energy per cluster
          - single_energies: energies in single pixels
          - e_max: maximum pixel energy per cluster
        """

        id_npix = 1
        id_e = 2
        id_emx = 3
        id_bb = 4
        id_var = 5
        id_varE = 8

        if pixel_clusters is None:
            return None

        # count muli- and single-pixel clusters
        npix = np.asarray([pixel_clusters[_i][id_npix] for _i in range(len(pixel_clusters))])
        n_multipix = len(npix[npix > 1])
        n_singlepix = len(npix[npix == 1])
        # create arrays to store info
        n_cpixels = np.zeros(n_multipix + 1, dtype=np.int32)
        cluster_energies = np.zeros(n_multipix + 1, dtype=np.float32)
        circularity = np.zeros(n_multipix, dtype=np.float32)
        flatness = np.zeros(n_multipix, dtype=np.float32)
        straightness = np.zeros(n_multipix, dtype=np.float32)
        e_max = np.zeros(n_multipix, dtype=np.float32)
        single_energies = np.zeros(n_singlepix, dtype=np.float32)
        # collect summary info
        _idx_mlt = 0
        _idx_sngl = 0
        for c in pixel_clusters:
            _npx = c[id_npix]
            if _npx > 1:  # clusters with more than one pixel
                n_cpixels[_idx_mlt] = _npx
                cluster_energies[_idx_mlt] = c[id_e]
                # same definitions as in mpixhelpers.clusterReader (ratios of variances)
                _var_mx = max(c[id_var][0], 0.001)
                circularity[_idx_mlt] = c[id_var][1] / _var_mx
                flatness[_idx_mlt] = c[id_varE][0] / _var_mx
                e_max[_idx_mlt] = c[id_emx]
                straightness[_idx_mlt] = np.maximum(c[id_bb][2], c[id_bb][3]) / _npx
                _idx_mlt += 1
            else:
                # single pixels
                single_energies[_idx_sngl] = c[id_e]
                _idx_sngl += 1
        # finally, add summary of single-pixel-clusters
        n_cpixels[n_multipix] = n_singlepix
        cluster_energies[n_multipix] = single_energies.sum()
        return n_multipix, n_cpixels, circularity, flatness, straightness, cluster_energies, single_energies, e_max

    def __call__(self, f):
        """Analyze frame data

          - find clusters using scipy.ndimage.label()
          - compute cluster energies
          - compute position and covariance matrix of x- and y-coordinates
          - compute covariance matrix of the energy distribution
          - analyze cluster shape (using eigenvalues of covariance matrix)
          - construct a tuple with cluster properties

        Note: this algorithm only works if clusters do not overlap!

        Args: a 2d-frame from the miniPIX

        Returns:

          - self.pixel_clusters: list of tuples with properties per cluster: mean of x and y
            coordinates, the number of pixels, energy, eigenvalues of covariance matrix and
            their orientation as an angle in range [-pi/2, pi/2] and the minimal and maximal
            eigenvalues of the covariance matrix of the energy distribution. The format is:
            ( (x, y), n_pix, energy, e_mx, (x_mn, y_mn, w, h), (var_mx, var_mn), angle, (xEm, yEm), (varE_mx, varE_mn) )

          - self.pixel_lists: list of pixel indices contributing to each cluster, where
             pixel index is x + 256 * y

        self.cluster_pxl_lst is a list of dimension n_clusters + 1 and contains the pixel
        indices contributing to each of the clusters. self.cluster_pxl_lst[-1] contains
        the list of single pixels

        A static method, get_cluster_summary(pixel_clusters), provides summary information

          - n_pixels: number of pixels with energy > 0
          - n_clusters: number of clusters  with >= 2 pixels
          - n_cpixels: number of pixels per cluster
          - circularity: circularity per cluster (0. for linear, 1. for circular)
          - cluster_energies: energy per cluster
          - single_energies: energies in single pixels
        """

        # clear output while processing new data
        self.pixel_lists = []
        self.pixel_clusters = []

        # find clusters (lines,  circular  and unassigned = single pixels)
        self.n_pixels = (f > 0).sum()
        if self.n_pixels == 0:
            return None, None

        # find connected pixel areas ("clusters") in frame
        self.cluster_pxl_lst = self.find_connected(f)
        n_objects = len(self.cluster_pxl_lst)
        if n_objects == 0:
            return None, None

        self.n_clusters = n_objects - 1
        self.n_single = len(self.cluster_pxl_lst[-1])

        # - crate list of properties per cluster in format
        #      ( (x,y), n_pix, energy, e_mx, (x_mn, y_mn, w, h), (var_mx, var_mn), angle, (xE, yE), (varE_mx, VarE_mn))
        # loop over clusters ...
        for _i in range(self.n_clusters):
            # pixels in cluster
            pl = self.cluster_pxl_lst[_i]
            pixel_idxs, cluster_props = self.cluster_properties(f, pl)
            self.pixel_lists.append(pixel_idxs)
            self.pixel_clusters.append(cluster_props)
        # and single pixels
        for _is in range(self.n_single):
            pixel_idxs, cluster_props = self.cluster_properties(f, [self.cluster_pxl_lst[self.n_clusters][_is]])
            self.pixel_lists.append(pixel_idxs)
            self.pixel_clusters.append(cluster_props)

        #     calculate summary of clusters in frame
        #        self.cluster_summary = self.get_cluster_summary(self.pixel_clusters)
        return self.pixel_clusters, self.pixel_lists
