"""Access to input files for mpixdaq

- function split_suffix() to determine file format and type of compression from file name
- function open_file() to open plain, gzipped or zipped files
- class fileDecoders to decode various input file formats: mPIXdaq .yml and Advacam .txt, .pmf and .clog
- class frameFile to read pixel frames from files in any of the supported formats

This module depends neither on the miniPIX device nor on graphics.
"""

import gzip
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import ClassVar

import numpy as np
import yaml

# names of cluster properties in files
cluster_keys = [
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


def split_suffix(filename):
    """determine file format and type of compression

    Returns: tuple of lower-case suffixes, e.g. ('.yml', '.gz') or ('.clog', '')
    """
    suffixes = [_s.lower() for _s in Path(filename).suffixes]
    compression = suffixes.pop() if suffixes and suffixes[-1] in {'.gz', '.zip'} else ''
    return suffixes[-1] if suffixes else '', compression


def open_file(filename):
    """open plain, gzipped or zipped file for reading in binary mode

    From .zip archives, the first file with matching extension is taken,
    e.g. the first .yml file in archive data.yml.zip
    """
    file_format, compression = split_suffix(filename)
    if compression == '.gz':
        return gzip.open(filename, 'rb')
    if compression == '.zip':
        with zipfile.ZipFile(filename) as zf:
            names = [_n for _n in zf.namelist() if _n.lower().endswith(file_format) and not _n.startswith('__MACOSX')]
            if not names:
                sys.exit(f"!!! no {file_format} file found in archive {filename} - exiting!")
            return zf.open(names[0])  # (archive remains open until this file is closed)
    return open(filename, 'rb')


def read_badpixels(filename):
    """read list of indices of bad pixels from text file"""
    return np.loadtxt(filename, dtype=np.int32, ndmin=1).tolist()


class fileDecoders:
    """Collection of decoders for various input file formats
    supports mPIXdaq .yml and Advacam .txt, .pmf and .clog
    """

    @classmethod
    def mPIXdaq_yml(cls, ymlfile):
        """Read data from yaml file (the default file format of mPIXdaq)
        and yield individual frames from file

        Args:
        * ymlfile:  file handle file in mPIXdaq .yml format
        """
        dtype = "unknown"
        meta_blk = ''
        while True:
            _l = ymlfile.readline()
            if not _l:
                break
            if isinstance(_l, bytes):
                _l = _l.decode()  # needed for gzip returning bytes objects
            if _l.startswith("frame_data:"):
                dtype = "frame"
                break
            if _l.startswith("cluster_data"):
                dtype = "clusters"
                break
            meta_blk += _l
        # decode meta-data
        meta_data = yaml.load(meta_blk, Loader=yaml.CSafeLoader)

        if dtype == "frame":
            return meta_data, cls.frame_generator(ymlfile)
        elif dtype == "clusters":
            return meta_data, cls.frame_from_clusters_generator(ymlfile)

    @staticmethod
    def frame_generator(ymlfile):
        """generator returning frames from data block of yaml file with frames"""
        in_datablk = True
        while in_datablk:
            data_blk = ''
            while True:
                _l = ymlfile.readline()
                if not _l:
                    in_datablk = False
                    break
                if isinstance(_l, bytes):
                    _l = _l.decode()  # needed for gzip returning bytes objects
                if _l == '\n':
                    break
                elif _l.startswith(("...", "eor_data:")):
                    in_datablk = False
                    break
                data_blk += _l
            if not in_datablk:
                break
            yield yaml.load(data_blk, Loader=yaml.CSafeLoader)[0]

    @staticmethod
    def frame_from_clusters_generator(ymlfile):
        """generator returning frames from data block of yaml file with clusters"""
        in_datablk = True
        t_stamp0 = None  # no frame seen yet
        fdata = []
        while in_datablk:
            data_blk = ''
            while True:
                _l = ymlfile.readline()
                if not _l:
                    yield fdata  # deliver last frame
                    in_datablk = False
                    break
                if isinstance(_l, bytes):
                    _l = _l.decode()  # needed for gzip returning bytes objects
                if _l == '\n':
                    break
                elif _l.startswith(("...", "eor_data:")):
                    yield fdata  # deliver last frame
                    in_datablk = False
                    break
                data_blk += _l
            if not in_datablk:
                break
            if data_blk != '':
                cdata = yaml.load(data_blk, Loader=yaml.CSafeLoader)[0]
            else:
                continue
            t_stamp = cdata[0][0]
            cluster = cdata[1]
            if t_stamp0 is None:  # very first frame
                t_stamp0 = t_stamp
                fdata = cluster
            elif t_stamp <= t_stamp0:
                fdata += cluster  # append new cluster
            else:
                t_stamp0 = t_stamp
                yield fdata  # deliver completed frame
                fdata = cluster  # initialize next frame

    @staticmethod
    def Advacam_clog(file):
        """Read data in Advacam .clog format and yield frame

        Args:
        * file: file handle
        """

        width = 256
        frame = None  # no frame seen yet
        while True:
            _l = file.readline()
            if not _l:
                break
            if isinstance(_l, bytes):
                _l = _l.decode()  # needed for gzip returning bytes objects
            if _l[0:5] == "Frame":  # new start-of-frame found
                if frame is not None:
                    yield frame  # also deliver empty frames, needed for correct timing
                frame = []
            elif _l[0] == '[':  # new cluster, list of pixels [x, y, energy]
                if frame is None:
                    frame = []
                for _p in re.findall(r"\[([^\[\]]+)\]", _l):
                    _pxl = [float(_v) for _v in _p.split(',')]
                    frame.append([int(_pxl[0] + _pxl[1] * width), round(_pxl[2])])
        if frame is not None:
            yield frame  # deliver last frame
        file.close()

    # function to read frame data in advacam .txt (sparse matrix) format
    @staticmethod
    def Advacam_txt(file):
        """Read frame data in Advacam .txt or .pmf (sparse matrix) format

        A frame contains lines with pairs of pixel number and pixel value;
        frames are separated by a line containing a '#'

        Args:
        * file: file handle
        """

        frame = []
        while True:
            _l = file.readline()
            if not _l:
                break
            if isinstance(_l, bytes):
                _l = _l.decode()  # needed for gzip returning bytes objects
            _l = _l.strip()
            if _l == '':  # skip empty lines
                continue
            if _l != '#':  # not end of frame
                # add pixel number and value to current pixel list
                _pxl = _l.split()
                _idpx = int(_pxl[0])
                _e = float(_pxl[1])
                frame.append([_idpx, round(_e)])
            else:
                yield frame
                frame = []
        if frame:  # last frame not terminated by '#'
            yield frame
        file.close()


class frameFile:
    """Read pixel frames from file, an iterator over 2d frames with pixel energies in keV

    Supported formats, optionally compressed (.gz or .zip):

      - .yml or .yaml written by mPIXdaq; if the file contains clusters, frames are composed from these
      - .clog, .txt or .pmf written by the Advacam Pixet program
      - .npy or .npz with 2d frames, i.e. an array of shape (n_frames, 256, 256)

    Args:
      - filename: name of input file

    Data members:
      - meta: dictionary with meta data (meta_data, deviceInfo, badPixels); only contained
        in files in yaml format, empty for all others
      - npx: number of pixels per row

    Pixel energies are rounded to integer keV.
    """

    yaml_formats: ClassVar[set[str]] = {'.yml', '.yaml'}
    list_formats: ClassVar[set[str]] = yaml_formats | {'.clog', '.txt', '.pmf'}  # lists of [pixel index, energy]
    array_formats: ClassVar[set[str]] = {'.npy', '.npz'}  # 2d frames
    formats: ClassVar[set[str]] = list_formats | array_formats

    def __init__(self, filename):
        self.format, compression = split_suffix(filename)
        if self.format not in self.formats:
            sys.exit(f"!!! unknown file format {self.format + compression} - exiting!")

        self.meta = {}
        self.file = None
        if self.format == '.npy' and compression == '':
            self._set_array(np.load(filename, mmap_mode='r'))  # do not load large files into memory
            return

        self.file = open_file(filename)
        if self.format in self.array_formats:
            self._set_array(np.load(self.file))
            return
        if self.format in self.yaml_formats:
            decoded = fileDecoders.mPIXdaq_yml(self.file)
            if decoded is None:
                sys.exit("!!! neither cluster data nor frame data found in file - exiting!")
            self.meta, pixel_lists = decoded
            self.meta = self.meta or {}
        elif self.format == '.clog':
            pixel_lists = fileDecoders.Advacam_clog(self.file)
        else:
            pixel_lists = fileDecoders.Advacam_txt(self.file)
        self.npx = self.meta.get('deviceInfo', {}).get('width', 256)
        self._frames = (self._list_to_frame(_l) for _l in pixel_lists)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._frames)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        """close input file"""
        if self.file is not None:  # (None for memory-mapped .npy)
            self.file.close()

    def _list_to_frame(self, pixel_list):
        """convert list of [pixel index, energy] to 2d frame"""
        frame = np.zeros(self.npx * self.npx, dtype=np.int32)
        if len(pixel_list) > 0:
            pixel_list = np.asarray(pixel_list)
            frame[pixel_list[:, 0]] = pixel_list[:, 1]
        return frame.reshape(self.npx, self.npx)

    def _set_array(self, data):
        """check contents of .npy or .npz file and initialize iterator"""
        if self.format == '.npz':
            arrays = {_k: data[_k] for _k in data.files}
            stacks = [_a for _a in arrays.values() if _a.ndim == 3]
            images = [_a for _a in arrays.values() if _a.ndim == 2]
            if len(stacks) == 1:  # one array with all frames
                data = stacks[0]
            elif not stacks and images and len({_a.shape for _a in images}) == 1:  # one array per frame
                data = np.stack(images)
            else:
                shapes = {_k: _a.shape for _k, _a in arrays.items()}
                sys.exit(f"!!! no unique array with pixel frames found in file, contents: {shapes} - exiting!")
        if data.ndim == 2:  # only one frame
            data = data[np.newaxis]
        if data.ndim != 3 or data.shape[1] != data.shape[2]:
            sys.exit(f"!!! unexpected shape {data.shape} of array, expected (n_frames, 256, 256) - exiting!")
        self.npx = data.shape[2]
        self._frames = (np.rint(_f).astype(np.int32, order='C') for _f in data)


def has_clusters(filename):
    """check whether file is in yaml format and contains clusters"""
    if split_suffix(filename)[0] not in frameFile.yaml_formats:
        return False
    with open_file(filename) as f:
        for _l in f:
            if _l.startswith(b"cluster_data"):
                return True
            if _l.startswith(b"frame_data:"):
                break
    return False


def read_clusters(filename):
    """read file in yaml format with clusters, as written by class clusterWriter

    Returns:

      - data: dictionary with complete contents of file (keys, meta_data, deviceInfo, cluster_data ...)
      - properties: list of cluster properties in the order given by data['keys'];
        entries of empty frames only contain the time stamp and are filled up with NaN
      - pixels: list of [pixel index, energy] pairs per cluster
    """
    with open_file(filename) as f:
        data = yaml.load(f, Loader=yaml.CSafeLoader)  # safe: no code execution
    if 'cluster_data' not in data:
        sys.exit("!!! no cluster data found in file - exiting!")
    n_keys = len(data['keys'])
    properties = [_c[0] + (n_keys - len(_c[0])) * [np.nan] for _c in data['cluster_data']]
    pixels = [_c[1] for _c in data['cluster_data']]
    return data, properties, pixels


def run_info(acq_time, acq_count, npx, device_info, badpixels=None):
    """collect information on run and device conditions for headers of output files

    Args:
      - acq_time: exposure time per frame in s
      - acq_count: number of overlaid or successively read frames
      - npx: number of pixels per row
      - device_info: dictionary with properties of device
      - badpixels: list of indices of bad pixels or None
    """
    info = {
        "meta_data": {
            "acq_time": acq_time,
            "acq_count": acq_count,
            "npixels_x": npx,
            "npixels_y": npx,
            "time": time.asctime(),
        },
        "deviceInfo": device_info,
    }
    if badpixels is not None:
        info["badPixels"] = badpixels
    return info


def _write_yml_header(file, info):
    """write information from run_info() to yaml file"""
    for _k in ("meta_data", "deviceInfo"):
        print(yaml.dump({_k: info[_k]}), file=file)
    if "badPixels" in info:
        print("badPixels:\n", yaml.dump(info["badPixels"], default_flow_style=True), file=file)


def _write_yml_footer(file, eor_data):
    """write end-of-run record to yaml file"""
    print(yaml.dump({"eor_data": eor_data}), file=file)
    print("... #end", file=file)


class frameWriter:
    """Write pixel frames to file

    Supported formats:

      - .npy: 2d frames, requires package npy_append_array
      - .yml (also used for all other extensions): list of [pixel index, energy] per frame

    Args:
      - filename: name of output file, extension .yml is added if there is none
      - info: dictionary with run and device conditions, see function run_info()
    """

    def __init__(self, filename, info):
        self.file = None
        suffix = Path(filename).suffix
        self.filename = filename + '.yml' if suffix == '' else filename
        if suffix == '.npy':
            from npy_append_array import NpyAppendArray  # only needed for this format

            self._npy_append_array = NpyAppendArray
        else:
            self.file = open(self.filename, "w", buffering=8192)  # noqa: SIM115  (remains open during run)
            print("--- #frame data", file=self.file)
            _write_yml_header(self.file, info)
            print("frame_data:", file=self.file)  # tag for data blocks

    def write(self, frame2d):
        """write 2d frame"""
        if self.file is None:
            with self._npy_append_array(self.filename) as npa:
                npa.append(np.array([frame2d]))
            return
        frame = frame2d.reshape(-1)
        pixel_idxs = np.argwhere(frame > 0)
        pixel_list = np.column_stack((pixel_idxs, frame[pixel_idxs])).tolist()
        print('  - ' + yaml.dump(pixel_list, default_flow_style=True), file=self.file)

    def close(self, eor_data):
        """write end-of-run record (dictionary) and close file"""
        if self.file is not None:
            _write_yml_footer(self.file, eor_data)
            self.file.close()


class clusterWriter:
    """Write clusters found by class analysis.frameAnalyzer to file

    Supported formats:

      - .yml: cluster properties and list of [pixel index, energy] per cluster
      - .csv: cluster properties only

    Args:
      - filename: name of output file, extension .yml is added if there is none
      - info: dictionary with run and device conditions, see function run_info()
    """

    formats: ClassVar[set[str]] = {'.yml', '.csv'}

    @classmethod
    def check_filename(cls, filename):
        """return name of output file including extension, exit if format is not supported"""
        suffix = Path(filename).suffix
        if suffix == '':
            return filename + '.yml'
        if suffix not in cls.formats:
            sys.exit(f"!!! unknown file format {suffix} to store cluster data, use .yml or .csv - exiting!")
        return filename

    def __init__(self, filename, info):
        self.filename = self.check_filename(filename)
        self.is_csv = Path(self.filename).suffix == '.csv'
        self.file = open(self.filename, "w", buffering=8192)  # noqa: SIM115  (remains open during run)
        if self.is_csv:
            self.file.write(','.join(cluster_keys) + '\n')
        else:
            print("--- #cluster data", file=self.file)
            print("# format of list entry with cluster properties:", file=self.file)
            print("keys: ", yaml.dump(cluster_keys, default_flow_style=True), file=self.file)
            _write_yml_header(self.file, info)
            print("cluster_data:", file=self.file)  # tag for data blocks

    def write(self, timestamp, frame2d, clusters, clustered_pixels):
        """Write properties of all clusters in frame

        Args:
          - timestamp: recording time of frame
          - frame2d: 2d frame
          - clusters: list of tuples with cluster properties, None for empty frames
          - clustered_pixels: list of lists with indices of pixels belonging to each cluster
        """
        if self.is_csv:
            self._write_csv(timestamp, clusters)
        else:
            self._write_yml(timestamp, frame2d.reshape(-1), clusters, clustered_pixels)

    def close(self, eor_data):
        """write end-of-run record (dictionary, only for .yml) and close file"""
        if not self.is_csv:
            _write_yml_footer(self.file, eor_data)
        self.file.close()

    @staticmethod
    def cluster_record(timestamp, cluster):
        """Create list of rounded cluster properties, as stored in files

        Args:
          timestamp: recording time of frame
          cluster: tuple with cluster properties from frameAnalyzer.cluster_properties()

        Returns: list of properties in the order given by cluster_keys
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

    def _write_csv(self, timestamp, clusters):
        """write one line per cluster, only the time stamp for empty frames"""
        if clusters is None:
            print(f"{timestamp:.3f}", file=self.file)
            return

        for _xym, _npix, _energy, _e_mx, _bbox, _var, _angle, _xyEm, _varE in clusters:
            if _npix == 0:
                return
            print(
                f"{timestamp:.3f}, {_xym[0]:.2f}, {_xym[1]:.2f}, {_npix}, {_energy:.1f}, {_e_mx:.1f}"
                + f", {_bbox[0]:.1f}, {_bbox[1]:.1f}, {_bbox[2]:.1f}, {_bbox[3]:.1f}"
                + f", {_var[0]:.3f}, {_var[1]:.3f}, {_angle:.3f}"
                + f", {_xyEm[0]:.2f}, {_xyEm[1]:.2f}, {_varE[0]:.3f}, {_varE[1]:.3f}",
                file=self.file,
            )

    def _write_yml(self, timestamp, frame, clusters, clustered_pixels):
        """write a yaml record per cluster:
        [[list of cluster properties], [list of [pixel index, energy] pairs belonging to cluster]]
        """
        if clusters is None:  # empty frame
            print(' - ' + f"[[{round(timestamp, 3)}], []]\n", file=self.file)
            return

        for _cluster, _l in zip(clusters, clustered_pixels):
            if _cluster[1] == 0:  # no pixels
                continue
            record = [self.cluster_record(timestamp, _cluster), np.column_stack((_l, frame[_l])).tolist()]
            print(' - ' + yaml.dump(record, default_flow_style=True), file=self.file)
