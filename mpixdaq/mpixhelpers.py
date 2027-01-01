"""Helper functions for mpixdaq

- class clusterReader() to read (and analyze) pixel clusters written with mPIXdaq
- class frameReader() extends clusterReader to files with pixel frames without cluster data
- function plot_cluster() to plot energy map of pixel cluster
- class shmManager for management of shared memory blocks

"""

import argparse
import sys
from multiprocessing import shared_memory
from pathlib import Path
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LogNorm
from scipy.stats import sigmaclip

from .analysis import classify, frameAnalyzer
from .fileio import fileDecoders, frameFile, open_file, split_suffix  # noqa: F401  (fileDecoders for compatibility)


def pxl2map(pxlist):
    """Create pixel energy map from pixel list

    Args:
      - pxlist: list of pixels [ ..., [px_idx, px_energy], ...]
      - num: int, for numbering figures

    Returns:
      - numpy array
    """

    # get coordinates of pixels from pixel indices
    xy_l = np.array([[_l[0] % 256, _l[0] // 256] for _l in pxlist])
    # remove offset
    xy_l[:, 0] -= min(xy_l[:, 0])
    xy_l[:, 1] -= min(xy_l[:, 1])
    # print(xylst)

    # get energies of pixels
    E_l = [_l[1] for _l in pxlist]

    # dimension of rectangle containing cluster
    nx = max(xy_l[:, 0]) + 1
    ny = max(xy_l[:, 1]) + 1

    # plot pixel map
    _cmap = np.zeros((ny, nx))
    for _i, _xy in enumerate(xy_l):
        _cmap[_xy[1], _xy[0]] = E_l[_i]
    return _cmap


def plot_cluster(pxlist, num=0):
    """Create pixel energy map from pixel list and (optionally) plot it

    Args:
      - pxlist: list of pixels [ ..., [px_idx, px_energy], ...]
      - num: int, for numbering figures

    Returns:
      - matplotlib figure
    """

    # convert pixel list to ndarray
    _cmap = pxl2map(pxlist)
    ny, nx = np.shape(_cmap)

    _fig, _axim = plt.subplots(1, 1, num=f"pxl_image{num}", figsize=(2.0 + nx * 1.0, 0.5 + ny * 1.0))
    _axim.set_xlabel("# x  ", loc="right")
    _axim.set_ylabel("# y  ", loc="top")
    vmin, vmax = 0.5, 500
    _img = _axim.imshow(_cmap, origin="lower", cmap='hot', norm=LogNorm(vmin=vmin, vmax=vmax), extent=[0, nx, 0, ny])
    _cbar = _fig.colorbar(_img, pad=0.05)
    _img.set_clim(vmin=vmin, vmax=vmax)
    # force integer tick marks
    _axim.set_xticks(range(nx + 1))
    _axim.set_yticks(range(ny + 1))
    return _fig


class clusterReader:
    """Read cluster data written with mPIXdaq, print meta data and statistics

    Default cuts on cluster features are used to classify clusters as ɑ, β or γ signatures.

      ɑ: round cluster shape and peaking energy distribution, high ionization per pixel
      β: shape is not round, low ionization per pixel, >4 pixels
      γ: low ionization per pixel, at most 4 pixels

    Methods:

       * __init__(): instantiate class clusterReader and - optionally - set input file name
       * set_cuts(): set cut values
          - circularity_cut: round topology
          - flatness_cut: flat energy distribution
          - emx_cut: maximum pixel energy
          - small_cut: separate small and large clusters
          - emean_cut: energy loss per pixel (only used if emx not in feature list)
          - no_saturation:  ignore clusters with saturated pixels
       * parse_args():  read command line arguments if used interactively
       * read_data(): load data in yaml format in pandas data frame
       * set_selection_masks(): define boolean masks to select ɑ, β and γ
       * get_statistics(): count signatures and provide parameters of energy distributions
       * plot(): plot energy distributions of ɑ, β and γ
       * __call__(): execute read_data(), set_selection_masks() and get_statistics()
    """

    def __init__(self, filename=None):
        self.filename = filename
        self.set_cuts()  # set default cut values

    def set_cuts(
        self, circularity_cut=0.5, flatness_cut=0.5, emx_cut=250, small_cut=2, emean_cut=200, no_saturation=False
    ):
        """Set default cut values"""

        self.circularity_cut = circularity_cut  #  round topology
        self.flatness_cut = flatness_cut  # flat energy distribution
        self.emx_cut = emx_cut  # cut on maximum pixel energy
        self.small_cut = small_cut  # small clusters
        self.emean_cut = emean_cut  #  cut on high energy loss per pixel
        self.no_saturation = no_saturation  #  ignore clusters with saturated pixels

    @staticmethod
    def argparser():
        """define command line arguments"""

        parser = argparse.ArgumentParser(description="read cluster data and show summary")
        parser.add_argument("filename")
        parser.add_argument('-v', '--verbosity', type=int, default=1, help='verbosity level (1)')
        parser.add_argument(
            '-c', '--circularity_cut', type=float, default=0.5, help='cut on circularity for alpha detection (0.5)'
        )
        parser.add_argument(
            '-s', '--small_cut', type=float, default=4, help='max. number of pixels for small cluster (4)'
        )
        parser.add_argument(
            '-f', '--flatness_cut', type=float, default=0.5, help='cut on flatness for alpha detection (0.5)'
        )
        parser.add_argument('--emean_cut', type=float, default=200, help='cut on mean pixel energy (keV)')
        parser.add_argument('-m', '--emx_cut', type=float, default=250, help='cut on maximum pixel energy (keV)')
        parser.add_argument(
            '-n', '--no-saturation', dest='no_saturation', action='store_true', help='neglect ɑ with saturated pixels'
        )
        return parser

    def parse_args(self):
        """parse command line arguments"""

        args = self.argparser().parse_args()
        self.set_args(args)

    def set_args(self, args):
        """set input file name and cut values from command line arguments"""

        self.filename = args.filename

        # *==* selection cuts ...
        self.small_cut = args.small_cut  # small clusters
        self.circularity_cut = args.circularity_cut  #  round topology
        self.flatness_cut = args.flatness_cut  # flat energy distribution
        self.emean_cut = args.emean_cut  #  cut on high energy loss per pixel
        self.emx_cut = args.emx_cut  # cut on maximum pixel energy
        self.no_saturation = args.no_saturation

    def read_data(self, fn=None, pr=True):
        """load yaml from file and fill pandas data frame

        Returns:
           -  data frame with cluster data
           -  meta-data dictionary
        """

        if fn is not None:
            self.filename = fn
        if self.filename is None:
            print("!!! no filename given - exit !")
            sys.exit("no filename given")
        else:
            fn = self.filename

        if '.csv' in self.filename:  # from csv file
            self.df = pd.read_csv(fn)
            self.meta_data = {}
            self.input_dict = None
        elif split_suffix(fn)[0] in frameFile.yaml_formats:  # or from file in yaml format
            with open_file(fn) as f:
                self.input_dict = yaml.load(f, Loader=yaml.CSafeLoader)  # safe: no code execution
            if 'cluster_data' not in self.input_dict:
                print("!!! no cluster data found in file - exiting!")
                sys.exit(1)
            self.keys = self.input_dict['keys']
            self.meta_data = self.input_dict["meta_data"]
            #  get cluster data: 1st is list of cluster properties, 2nd is list of [pixel index, energy] pairs
            cluster_data = self.input_dict['cluster_data']
            #  (entries of empty frames only contain the time stamp, fill up with NaN)
            n_keys = len(self.keys)
            cluster_properties = [_c[0] + (n_keys - len(_c[0])) * [np.nan] for _c in cluster_data]
            pixel_lists = [cluster_data[i][1] for i in range(len(cluster_data))]
            self.df = pd.DataFrame(data=cluster_properties, columns=self.keys)
            self.df['pixels'] = pixel_lists
        else:
            print("!!! unknown file format")
            self.df = None

        # *==* determine number of frames in data set
        self.n_frames = len(set(self.df['time']))  # use time stamps to count number of frames
        if self.input_dict is not None:
            self.acq_time = self.meta_data['acq_time']  # exposure time per frame
            self.T_alive = self.n_frames * self.acq_time
        else:
            self.T_alive = self.df['time'].to_numpy()[-1]
        if self.T_alive <= 0.0:
            print("!!! no valid time information in file - rates cannot be determined")
            self.T_alive = float('nan')

        # *==* remove empty records (i.e. frames without any cluster)
        is_not_nan = self.df['x_mean'].notna()
        n_empty = (~is_not_nan).sum()
        if n_empty > 0:
            print(f"removing empty records: {n_empty} removed")
            self.df = self.df[is_not_nan]

        self._add_features()

        # *==* meta data
        self.meta_data['N_frames'] = self.n_frames
        self.meta_data['N_clusters'] = self.n_clusters
        self.meta_data['T_alive'] = self.T_alive

        if pr:
            print("\n*==* Contents of file", fn)
            if self.input_dict is not None:
                s_time = f"{self.meta_data['time']}  "
                s_frames = f"{self.n_frames} frames of {self.meta_data['acq_time']}s exposure time"
                s_device = f"{self.input_dict['deviceInfo']['dn']}"
                print("  Data written on " + s_time + "with device  " + s_device)
                print("  " + s_frames)
                print(f"  {self.n_clusters} clusters -> rate = {self.n_clusters / self.T_alive:.3g} Hz")
                print("\n*==* cluster features:\n  ", self.df.keys())
                print()
            else:
                print("   no device information available")
                print(f"  {self.n_frames} frames recorded in {self.meta_data['T_alive']}s")
                print(f"  {self.n_clusters} clusters -> rate = {self.n_clusters / self.T_alive:.3g} Hz")
                print("\n*==* cluster features:\n  ", self.df.keys())

        return self.df, self.meta_data

    def _add_features(self):
        """count clusters and add derived features to data frame"""

        # *==* determine total number of clusters in data set
        self.n_clusters = len(self.df)
        # *==* add some (useful) derived features to quantify cluster properties
        #  - mean pixel energy
        self.df['Epix_mean'] = self.df['energy'] / self.df['n_pix']
        #  - circularity defined as the ratio of the smaller and the larger eigenvalue
        #    of the covariance matrix of the pixels in a cluster
        self.df['circularity'] = self.df['var_mn'] / np.maximum(self.df['var_mx'].to_numpy(), 0.001)
        #  - flatness (of energy distribution) as the ratio of maximum variances
        #    of pixel and energy distributions in clusters
        self.df['flatness'] = self.df['varE_mx'] / np.maximum(self.df['var_mx'].to_numpy(), 0.001)
        #  - straightness"
        if 'w' in self.df:
            self.df['straightness'] = self.df[['w', 'h']].max(axis=1) / self.df['n_pix']

    def set_selection_masks(self):
        """classification of cluster types, see function classify() in mpixdaq.analysis"""

        if 'e_mx' in self.df:
            emx, emx_cut = self.df['e_mx'], self.emx_cut
            is_saturating = self.df['e_mx'] > 1200
        else:  # maximum pixel energy not contained in old files, use mean pixel energy
            emx, emx_cut = self.df['Epix_mean'], self.emean_cut
            is_saturating = self.df['Epix_mean'] > 210

        selection = classify(
            self.df['n_pix'],
            self.df['circularity'],
            self.df['flatness'],
            emx,
            straightness=self.df.get('straightness'),
            circularity_cut=self.circularity_cut,
            flatness_cut=self.flatness_cut,
            emx_cut=emx_cut,
            small_cut=self.small_cut,
        )
        # avoid non-linearity of response if max. pixel energy is too high
        self.is_clean_alpha = selection['alpha'] & ~is_saturating

        # export selection
        if self.no_saturation:
            self.sel_alpha = self.is_clean_alpha  # well-measured alphas only
        else:
            self.sel_alpha = selection['alpha']
        self.sel_beta = selection['beta']
        self.sel_gamma = selection['gamma']
        self.sel_muon = selection['muon']

    def __call__(self):
        """read read data, print meta data, initialize selection cuts, collect and print statistics"""
        # read data
        self.read_data(self.filename)
        # set selection criterea
        self.set_selection_masks()
        # collect and print
        self.get_statistics()

    def get_statistics(self, pr=True):
        """Collect statistics, construct result dictionary and print

        Returns:
           result dictionary: events, rate, mean and sigma of energy distribution for ɑ, β, γ
        """

        # result dictionary
        d = {'alpha': {}, 'beta': {}, 'gamma': {}}

        # create 2.5 sigma truncated samples (to avoid outliers)
        _k = 'energy'

        # *==* collect statistics
        #  - number of events per class (number of True values in masks)
        self.N_alpha = int(self.sel_alpha.sum())
        self.N_beta = int(self.sel_beta.sum())
        self.N_gamma = int(self.sel_gamma.sum())
        d['alpha']['N'] = self.N_alpha
        d['beta']['N'] = self.N_beta
        d['gamma']['N'] = self.N_gamma
        #  - rates
        _tl = self.T_alive
        d['alpha']['r'] = self.N_alpha / _tl
        d['beta']['r'] = self.N_beta / _tl
        d['gamma']['r'] = self.N_gamma / _tl
        #  - trimmed mean energy
        # self.c_alpha, _low, _high = sigmaclip(self.df[self.sel_alpha][_k], 2.5, 2.5)
        self.c_alpha, _low, _high = sigmaclip(self.df[self.is_clean_alpha][_k], 2.5, 2.5)
        self.c_beta, _low, _high = sigmaclip(self.df[self.sel_beta][_k], 2.5, 2.5)
        self.c_gamma, _low, _high = sigmaclip(self.df[self.sel_gamma][_k], 2.5, 2.5)
        d['alpha']['E'] = self.c_alpha.mean()
        d['beta']['E'] = self.c_beta.mean()
        d['gamma']['E'] = self.c_gamma.mean()
        #  - sigma of energy distribution from truncated mean
        d['alpha']['sE'] = self.c_alpha.std()
        d['beta']['sE'] = self.c_beta.std()
        d['gamma']['sE'] = self.c_gamma.std()

        if self.sel_muon is not None:
            self.N_muon = int(self.sel_muon.sum())
            d['muon'] = {}
            d['muon']['N'] = self.N_muon

        if not pr:
            return d

        # print cut values
        print("*==* selection cuts")
        print(f"  ɑ: flatness < {self.flatness_cut}")
        print(f"     circularity > {self.circularity_cut}")
        if 'e_mx' in self.df:
            e_cut = "emx_cut", self.emx_cut
        else:
            e_cut = "emean_cut", self.emean_cut
        print(f"     {e_cut[0]} > {e_cut[1]} keV")
        print(f"  β: size > {self.small_cut:.0f} and not ɑ")
        print(f"  γ: size <= {self.small_cut:.0f} and {e_cut[0]} <= {e_cut[1]} keV")

        # print in tabular form
        print("\n*==* ɑ, β, γ Statistics:")
        print("             " + f"\t {'ɑ ':>10s} \t {'β ':>10s} \t {'γ ':>10s}")
        print("  events     " + f"\t {d['alpha']['N']:10d} \t {d['beta']['N']:10d} \t {d['gamma']['N']:10d}")
        print("  rate (Hz)  " + f"\t {d['alpha']['r']:10.3g} \t {d['beta']['r']:10.3g} \t {d['gamma']['r']:10.3g}")
        print("  meanE (keV)" + f"\t {d['alpha']['E']:10.3g} \t {d['beta']['E']:10.3g} \t {d['gamma']['E']:10.3g}")
        print("  sigE (keV)" + f"\t {d['alpha']['sE']:10.3g} \t {d['beta']['sE']:10.3g} \t {d['gamma']['sE']:10.3g}")
        if self.sel_muon is not None and self.N_muon > 0:
            print("  muons " + 7 * '\t' + f" {self.N_muon} µ")

        print(flush=True)
        return d

    def plot(self):
        """Graphical output"""

        def stacked_hists(key, _bins):
            """helper to produce stacked histograms for alpha, beta and gamma candidates"""
            _vals = (self.df[self.sel_alpha][key], self.df[self.sel_beta][key], self.df[self.sel_gamma][key])
            _labels = ('ɑ', 'β', 'γ')
            _colors = ('red', 'deepskyblue', 'gold')
            return plt.hist(_vals, label=_labels, bins=_bins, color=_colors, alpha=0.75, rwidth=0.75, stacked=True)

        # *==* histogram energy distributions
        _key = "energy"
        try:
            mx = min(max(self.df[self.sel_alpha][_key]), 4990)
        except Exception:
            mx = 1500
        f = 10 ** int(np.log10(mx / 5))
        _bins = np.linspace(0, mx, int(mx / f) + 1)
        _rc_hist = stacked_hists(_key, _bins)
        # show clean alphas
        plt.hist(self.df[self.is_clean_alpha][_key], _bins, color='darkred', rwidth=0.75, alpha=0.3)
        plt.xlabel("Cluster energy (keV)")
        plt.ylabel(f"Counts / {f} keV")
        _tl = self.T_alive

        rate_txt = f"ɑ: {self.N_alpha / _tl:.2g} Hz, β: {self.N_beta / _tl:.2g} Hz, γ: {self.N_gamma / _tl:.2g} Hz"
        plt.text(0.25, 0.75, "rates " + rate_txt, transform=plt.gca().transAxes)
        energy_txt = (
            f"ɑ: {self.c_alpha.mean():.3g} keV, β: {self.c_beta.mean():.3g} keV, γ: {self.c_gamma.mean():.3g} keV"
        )
        plt.text(0.25, 0.70, "energies " + energy_txt, transform=plt.gca().transAxes)
        plt.title("Energy")
        plt.yscale('log')
        plt.legend()
        return plt.gcf()


class frameReader(clusterReader):
    """Read files with clusters and also files with pixel frames, print meta data and statistics

    Extends class clusterReader; clusters in pixel frames are searched for and their features are
    determined with class frameAnalyzer from mpixdaq.analysis, i.e. exactly as is done during data taking.

    Supported formats:

       - clusters with their features, as written by mPIXdaq (.yml or .csv), optionally compressed
       - pixel frames without cluster features, optionally compressed (.gz or .zip):
          - .yml or .yaml written by mPIXdaq (option -f)
          - .clog, .txt or .pmf written by the Advacam Pixet program
          - .npy or .npz with 2d frames, i.e. an array of shape (n_frames, 256, 256)

    Only .yml files contain the exposure time per frame; for all other formats with pixel
    frames it must be specified (parameter acq_time or option -a) to obtain correct rates.

    Methods in addition to those of clusterReader:

       * parse_args(): additional options -a (exposure time per frame) and -w (output file)
       * read_data(): additionally accepts files with pixel frames
       * write_csv(): write cluster features to a .csv file
       * __call__(): as clusterReader, and write .csv file if requested with option -w
    """

    def __init__(self, filename=None, acq_time=0.5):
        """
        Args:
          - filename: name of input file
          - acq_time: exposure time per frame in s, only used if not contained in input file
        """
        super().__init__(filename)
        self.default_acq_time = acq_time
        self.csv_filename = None  # name of output file, set by option -w

    @staticmethod
    def argparser():
        """define command line arguments: those of clusterReader and options -a and -w"""

        parser = clusterReader.argparser()
        parser.description = "read cluster or frame data and show summary"
        parser.add_argument(
            '-a',
            '--acq_time',
            type=float,
            default=0.5,
            help='exposure time/frame in seconds, only used for frame data without meta data (0.5)',
        )
        parser.add_argument(
            '-w', '--writecsv', type=str, default='', help='file to write cluster features in .csv format'
        )
        return parser

    def parse_args(self):
        """parse and check command line arguments"""

        parser = self.argparser()
        args = parser.parse_args()
        if args.acq_time <= 0.0:
            parser.error("acquisition time (option -a) must be larger than zero")
        if args.writecsv != '':
            csv_path = Path(args.writecsv)
            if csv_path.suffix == '':
                csv_path = Path(args.writecsv + '.csv')
            if not csv_path.name.lower().endswith(('.csv', '.csv.gz')):
                parser.error("output file (option -w) must be of type .csv or .csv.gz")
            if csv_path.resolve() == Path(args.filename).resolve():
                parser.error("output file (option -w) must be different from input file")
            if not csv_path.parent.is_dir():
                parser.error(f"directory {csv_path.parent} of output file (option -w) does not exist")
            self.csv_filename = str(csv_path)

        self.set_args(args)
        self.default_acq_time = args.acq_time

    def read_data(self, fn=None, pr=True):
        """load clusters from file, or load pixel frames and determine clusters

        Returns:
           -  data frame with cluster data
           -  meta-data dictionary
        """
        if fn is not None:
            self.filename = fn
        if self.filename is None:
            sys.exit("!!! no filename given - exiting!")

        if split_suffix(self.filename)[0] == '.csv' or self._has_clusters():
            return super().read_data(pr=pr)
        return self._read_frame_data(pr)

    def _has_clusters(self):
        """check whether file is in yaml format and contains clusters"""
        if split_suffix(self.filename)[0] not in frameFile.yaml_formats:
            return False
        with open_file(self.filename) as f:
            for _l in f:
                if _l.startswith(b"cluster_data"):
                    return True
                if _l.startswith(b"frame_data:"):
                    break
        return False

    def write_csv(self, fn=None):
        """Write cluster features to .csv file

        The file contains the same columns as .csv files written by mPIXdaq, followed by the derived
        features (circularity, flatness ...), but not the lists of pixels. As in mPIXdaq, lines with
        only a time stamp represent frames without clusters. The file can be read by clusterReader.

        Args:
          - fn: name of output file; default is the file name given with option -w
        """
        fn = self.csv_filename if fn is None else fn
        derived = ['Epix_mean', 'circularity', 'flatness', 'straightness']
        df = self.df.drop(columns='pixels', errors='ignore')
        df = df.round({_k: 4 for _k in derived})
        # add frames without clusters, sorted by time
        df = pd.concat([df, pd.DataFrame({'time': self._empty_times()})], ignore_index=True)
        df = df.sort_values('time', kind='stable')
        df['n_pix'] = df['n_pix'].astype('Int64')  # keep integer type if there are empty lines
        df.to_csv(fn, index=False)
        print(f"*==* features of {self.n_clusters} clusters written to file {fn}\n", flush=True)

    def _empty_times(self):
        """get time stamps of frames without clusters, which are not contained in the data frame"""
        if split_suffix(self.filename)[0] == '.csv':
            times = pd.read_csv(self.filename, usecols=['time', 'x_mean'])
            return times['time'][times['x_mean'].isna()].tolist()
        if self.input_dict is not None and 'cluster_data' in self.input_dict:
            return [float(_c[0][0]) for _c in self.input_dict['cluster_data'] if len(_c[0]) == 1]
        return self.empty_times

    def __call__(self):
        """as clusterReader.__call__(), and write cluster features to file if requested"""
        super().__call__()
        if self.csv_filename is not None:
            self.write_csv()

    def _read_frame_data(self, pr=True):
        """Read pixel frames and determine clusters and their properties with class frameAnalyzer"""

        records = []  # list of cluster properties
        pixels = []  # list of [pixel index, energy] per cluster
        self.n_frames = 0
        self.empty_times = []  # time stamps of frames without clusters

        with frameFile(self.filename) as frames:
            meta = frames.meta
            acq_time = meta.get('meta_data', {}).get('acq_time', self.default_acq_time)
            print(" .... searching for clusters in pixel frames, be patient ...", flush=True)
            frameAna = frameAnalyzer(frames.npx)
            for frame in frames:
                timestamp = self.n_frames * acq_time
                self.n_frames += 1
                clusters, pixel_indices = frameAna(frame)
                if clusters is None:
                    self.empty_times.append(round(timestamp, 3))
                    continue
                records += [frameAna.cluster_record(timestamp, _c) for _c in clusters]
                frame1d = frame.reshape(-1)
                pixels += [np.column_stack((_idx, frame1d[_idx])).tolist() for _idx in pixel_indices]
        if len(records) == 0:
            sys.exit(f"!!! no clusters found in {self.n_frames} frames - exiting!")

        self.df = pd.DataFrame(data=records, columns=frameAnalyzer.keys)
        self.df['pixels'] = pixels
        self._add_features()

        self.input_dict = meta if meta else None
        self.acq_time = acq_time
        self.T_alive = self.n_frames * acq_time
        self.meta_data = dict(meta.get('meta_data', {}))
        self.meta_data.update(
            acq_time=acq_time, N_frames=self.n_frames, N_clusters=self.n_clusters, T_alive=self.T_alive
        )

        if pr:
            print("\n*==* Contents of file", self.filename)
            if meta:
                device = meta.get('deviceInfo', {}).get('dn', '(unknown)')
                print(f"  Data written on {self.meta_data.get('time', '(unknown)')}  with device  {device}")
            else:
                print("   no device information available")
                print(f"   no exposure time in file - assuming {acq_time} s per frame (set with option -a)")
            print(f"  {self.n_frames} frames of {acq_time}s exposure time, {len(self.empty_times)} without clusters")
            print(f"  {self.n_clusters} clusters -> rate = {self.n_clusters / self.T_alive:.3g} Hz")
            print("\n*==* cluster features:\n  ", self.df.keys())
            print()

        return self.df, self.meta_data


class shmManager:
    """simple management of shared memory blocks

    class methods:
      - def get_sharedMem(name, size): create or link to shared memory

      do not forget to close() and finally unlink() all requested blocks
      in calling process
    """

    # list with names of all created memory blocks
    shm_names: ClassVar[list[str]] = []
    shms: ClassVar[list[shared_memory.SharedMemory]] = []

    @classmethod
    def get_sharedMem(cls, name, size=None):
        """Create if necessary and return link to buffer

        Args:
          - name of shared data block
          - size: size in bytes, not needed if shared memory already created

        Returns: shared memory object

        """
        if name not in cls.shm_names:  # create new shared memory block
            try:
                _shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            except FileExistsError:
                print(f"!!! warning: shared memory '{name}' already existed")
                _shm = shared_memory.SharedMemory(name=name, create=False, size=size)
                if _shm.size != size:  # wrong size, delete and re-create
                    _shm.close()
                    _shm.unlink()
                    _shm = shared_memory.SharedMemory(name=name, create=True, size=size)
            except Exception as e:
                print("!!! failed to create shared memory, Error: " + str(e))
            cls.shms.append(_shm)
            cls.shm_names.append(cls.shms[-1].name)
            return _shm
        else:  # link to existing shared memory block
            _shm = shared_memory.SharedMemory(name=name)
        return _shm

    @classmethod
    def close_sharedMem(cls, name):
        """close shared memory block by name"""
        for _i in range(len(cls.shms)):
            if name == cls.shm_names[_i]:
                cls.shms[_i].close()
                break

    @classmethod
    def unlink_sharedMem(cls, name):
        """unlink shared memory block by name and remove from lists"""
        for _i in range(len(cls.shms)):
            if name == cls.shm_names[_i]:
                cls.shms[_i].unlink()
                del cls.shms[_i]
                del cls.shm_names[_i]
                break
