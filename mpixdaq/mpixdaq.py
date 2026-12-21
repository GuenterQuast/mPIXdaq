"""mPIXdaq: Minimalist Python Script to illustrate data acquisition and data analysis
   for the miniPIX (EDU) device by ADVACAM

Code for reading data from device taken from examples provided by the manufacturer,
see https://wiki.advacam.cz/wiki/Python_API
argparse
This code depends on standard libraries from Python's scientific ecosystem

  - numpy
  - matplotlib
  - scipy.ndimage
  - numpy.cov
  - numpy.linalg.eig

to display the pixel energy map, to cluster pixels and to determine
cluster shapes and energies.

This example is meant as a starting point for use of the miniPIX in physics lab courses,
where transparent insights concerning the sensor data and subsequent analysis steps are
key learning objectives.


LICENSE

    Data acquisition, visualization and analysis for the miniPIX (EDU) device from Advacam
    Copyright (C) 2025, Günter Quast

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program. If not, see <https://www.gnu.org/licenses/>.

"""

# system packages
import argparse
import gzip
import os
import importlib
import pathlib
import sys
import time
import yaml
import zipfile

#
# special package requirements
import numpy as np
from multiprocessing import Queue, Event, Process
from queue import Empty
from threading import Thread
from scipy import ndimage

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from .mplhelpers import bhist, scatterplot
from .mpixhelpers import fileDecoders, shmManager


# set dark style
plt.style.use("dark_background")
# avoid grapics to jump to foreground on each update
plt.rcParams["figure.raise_window"] = False
from matplotlib.colors import LogNorm


# function for conditional import of ADVACAM libraries
def import_pixet():
    global pypixet
    global pixetVersion
    import platform

    global pixetVersion

    mach = platform.machine()  # machine type
    arch = platform.architecture()  # architecture and  linker format
    syst = platform.system()  # system (Linux x84 or arm, or Windows or Darwin)
    advacam_libs = None
    if syst == "Darwin":  # check first, as Intel Macs also report 'x86_64'
        if mach == "arm64":  # provided libraries only support Apple silicon
            advacam_libs = ".advacam_mac"
    elif mach == 'x86_64':
        advacam_libs = ".advacam_x86_64"
    elif mach == 'aarch64' and arch[0] == "32bit":
        exit("!!! 32bit arm no more supported")
    elif mach == 'aarch64' and arch[0] == "64bit":
        advacam_libs = ".advacam_arm64"
    elif "Windows" in arch[1]:
        if (arch[0] == '64bit') and ('3.12' in sys.version.split()[0]):
            advacam_libs = ".advacam_win64"
        else:
            print("warning - on MS Windows pypixet only works with 64-bit Python 3.12")
    if advacam_libs is None:
        exit(" !!! pypixet not available for architecture " + mach + arch[0])
    # import Advacam libraries
    pypixet = importlib.import_module(advacam_libs + ".pypixet", package=__package__)
    pixetVersion = importlib.import_module(advacam_libs + ".pixetVersion", package=__package__).pixetVersion
    print(f"*==* pypixet vers. {pixetVersion} for platform {mach}, architecture {arch} on system {syst}")


# function for conditional import from npy_append_array
def import_npy_append_array():
    global NpyAppendArray
    NpyAppendArray = importlib.import_module("npy_append_array").NpyAppendArray


#
#  main functions and classes - - - - -
#


class mpixControl:
    """Provides global variables containing Device Information
    as well as  Queues, Events, shared_memory and methods to control threads"""

    runActive = Event()  # run active
    mpixActive = Event()  # mPIX active
    endEvent = Event()  # end signal for all processes
    mplActive = Event()  # set while interactive plotting is active

    from_file = False  # set to True if data from  file
    clusters_to_file = False  # True if frames written to file
    frames_to_file = False  # True if cluster written to file

    # set up Queues
    cmdQ = Queue()  # form commands
    tempQ = Queue()  # sensor temperature

    # set default device information (assuming a miniPIX EDU is connected)
    #          overwritten when connecting a device or by deviceInfo block from input file
    deviceInfo = {"dn": "eduMiniPIX (?)", "id": None, "pitch": 55.0, "width": 256, "height": 256}

    # parameters for miniPIX data acquisition
    daqSettings = {"acq_time": 0.5, "acq_count": 10}

    # assume sensor has no bad pixels (overwritten in runDAQ)
    badpixel_list = None

    # define control method
    kbd_control = True

    @classmethod
    def keyboard_input(cls):
        """Read keyboard input and send to Queue, running as background thread to avoid blocking"""
        while cls.runActive.is_set():
            cls.cmdQ.put(input())
            time.sleep(0.5)  # leave some time for main process to react

    @classmethod
    def get_id(cls):
        """get chip id of device"""
        return cls.deviceInfo["id"]

    @classmethod
    def get_sn(cls):
        "get serial number of device"
        dn = cls.deviceInfo["dn"]
        return int(dn.split('sn:')[1]) if 'sn:' in dn else None

    # helpers to manage shared memory (for multiprocessing)
    shm_fbuffer = None
    nbuf = None

    @classmethod
    def get_fbuffer(cls, nbuf=8):
        """Create if necessary and  return link to buffer space for frames

        Parameter: number of buffers

        Returns: ndarray of shape (nbuf, npix**2) with data located in shared memory
        """
        if cls.nbuf is None:
            cls.nbuf = nbuf
        npix = cls.deviceInfo['width']

        if cls.shm_fbuffer is None:  # create new shared memory block
            cls.shm_fbuffer = shmManager.get_sharedMem('shared_fbuffer', cls.nbuf * npix * npix * np.float32().itemsize)
            #  print("created new shared memory, size ", cls.shm_fbuffer.size)
            return np.ndarray((cls.nbuf, npix * npix), dtype=np.float32, buffer=cls.shm_fbuffer.buf)
        else:  # link to existing shared memory block and return as properly shaped ndarray
            cls._shm = shmManager.get_sharedMem('shared_fbuffer')
            #  print("linked to shared memory, size ", _shm.size)
            return np.frombuffer(cls._shm.buf, dtype=np.float32).reshape(-1, npix * npix)

    @classmethod
    def close_sharedMem(cls):
        """
        Release link to shared memory of frame buffer
        """
        if cls.shm_fbuffer is not None:
            cls.shm_fbuffer.close()

    @classmethod
    def unlink_sharedMem(cls):
        """
        Release shared memory of frame buffer
        """
        if cls.shm_fbuffer is not None:
            cls.shm_fbuffer.unlink()

    def __init__(self):
        if mpixControl.kbd_control:  # start a background thread to check for keyboard input
            self.kbdthread = Thread(name="kbdInput", target=mpixControl.keyboard_input)
            self.kbdthread.start()


# - class handling data acquisition from the miniPIX device - - - - - - - - - -
class miniPIXdaq:
    """Initialize and retrieve data fom miniPIX device

    After initialization, the __call__() method of this class is executed
    in an infinite loop, storing data from the device in a ring buffer.
    The current buffer index is sent to the calling process via a Queue
    (dataQ, an instance of threading.Queue()). The loop ends when the flag
    endEvent (an instance of threading.Event() in class mpixControl) is set.

    DAQ parameters from class mpixControl:

      - ac_count: number of frames to read successively in call-back mode
      - ac_time: acquisition (=exposure) time per frame

    Queue for communication and synchronization

      - dataQ:  Queue to transfer data

    Data structure:

       - fBuffer: ring buffer with recent frame data

    """

    def __init__(self):
        """initialize miniPIX device and set up data acquisition"""

        # no device yet
        self.dev = None

        # import python interface to ADVACAM libraries
        try:
            import_pixet()
        except Exception as e:
            print("!!! failed to import pypixet library, error: ", str(e))
            return

        # start miniPIX software
        try:
            rc = pypixet.start()
            if not pypixet.isrunning():
                print("!!! pipixet did not start!")
                return
        except pypixet.PixetError as e:
            print(f"!!! error starting pypixet", e)

        self.pixet = pypixet.pixet
        devs = self.pixet.devicesByType(self.pixet.DevType.MPX2)  # miniPIX (EDU) uses the mediPIX2 chip
        if len(devs) == 0:
            print("!!! no miniPIX device found")
            return
        self.id = 0  # use first connected device
        self.dev = devs[self.id]
        print(f"*==* pixet vers. {self.pixet.VERSION} initialized")

        # load config for device
        try:
            self.dev.loadFactoryConfig()
            print(f"  *  loaded factory configuration for device {self.dev.fullName()}")
        except:
            print(f"*!!! failed loading factory configuration for device {self.dev.fullName()}")

        # collect device info
        self.get_device_info()
        mpixControl.deviceInfo = self.deviceInfo  # set mpixcontrol sensor info
        self.npx = self.deviceInfo["width"]
        # device initialization
        # - operation modes: 0: hit count, 1: time-over-threshold, 2: 1-hit, 3: time-of-arrival
        OPMs = {"count": 0, "ToT": 1, "1hit": 2, "ToA": 3}
        # - enable ToT (calibrated to become pixel energies)
        self.dev.pixcfg.setModeAll(OPMs["ToT"])
        # - check if calibration data (in .xml file) is available, exit if not
        if self.dev.hasCalibration():
            print("  *  running in ToT mode converted to keV")
        else:
            exit("*!!! no calibration data found - provide calibration XML file!")

        # - set parameters controlling data acquisition
        #    -  ac_count, ac_time, (fileName)
        self.ac_time = mpixControl.daqSettings['acq_time']
        self.ac_count = mpixControl.daqSettings['acq_count']

        # set up shared ring buffer for data collection ...
        self.Nbuf = 8
        # ... as numpy arrary from daq process ...
        ## self.fBuffer = np.zeros((self.Nbuf, self.npx * self.npx), dtype=np.float32)
        # ... or in shared system memory, accessible across processes
        self.fBuffer = mpixControl.get_fbuffer(nbuf=self.Nbuf)

        # creae Queue for synchronization & data transfer from buffer,
        #    with fewer slots than buffers to enforce blocking if no buffer space is left
        self.dataQ = Queue(self.Nbuf - 2)
        self._w_idx = 0

        # set up data acquisition mode
        #  - use call-back mode only for short acquisition times
        clbk_mode = True if self.ac_time < 0.5123 else False
        if self.ac_time < 0.5123:
            self.clbk_mode = True
            # register call-back function
            if self.ac_time < 0.1:
                self.ac_count = 20  # read more frames at once
                mpixControl.daqSettings['acq_count'] = self.ac_count  # store in global space
            self.dev.registerEvent(self.pixet.EventName.ACQ_FINISHED, self.clb_acq_done)
        else:
            self.clbk_mode = False
            # optimize number of frames to overay
            self.ac_count = int((self.ac_time + 0.25) / 0.5)  # approx. 0.5 s per frame
            self.ac_time /= self.ac_count  # overlay ac_count frames
            mpixControl.daqSettings['acq_count'] = self.ac_count  # store in global space
        print("  *  daq in call-back mode", clbk_mode)

    def get_device_info(self):
        """get and store device parameters in dictionary"""
        self.deviceInfo = {}

        self.deviceInfo["id"] = self.dev.deviceID()
        self.deviceInfo["frq"] = self.dev.timepixClock()
        self.deviceInfo["type"] = self.dev.sensorType(self.id)
        self.deviceInfo["pitch"] = self.dev.sensorPitch(self.id)
        self.deviceInfo["thickness"] = self.dev.sensorThickness(self.id)
        self.deviceInfo["width"] = self.dev.width()
        self.deviceInfo["height"] = self.dev.height()
        pars = self.dev.params
        self.deviceInfo["dn"] = pars.getValue("DeviceName")
        self.deviceInfo["fw"] = pars.getValue("Firmware")
        self.deviceInfo["temp"] = pars.getValue("Temperature")
        self.deviceInfo["bias"] = pars.getValue("BiasSense")

    def print_device_info(self):
        print("  miniPIX device info:")
        print(f"    {self.deviceInfo['dn']}, ID: {self.deviceInfo['id']}, Firmware: {self.deviceInfo['fw']}")
        print(
            f"    Temp: {self.deviceInfo['temp']:.1f}°, bias: {self.deviceInfo['bias']:.1f}, frequency: {self.deviceInfo['frq']:.2f} MHz"
            + f"  sensor type: {self.deviceInfo['type']}"
            + f"  pitch: {self.deviceInfo['pitch']} µm"
            + f"  thickness: {self.deviceInfo['thickness']} µm"
            + f"  width {self.deviceInfo['width']}  height: {self.deviceInfo['height']}"
        )
        rc, n_good, n_bad, frame = self.dev.doDigitalTest()
        print(f"    good pixels {n_good},  bad pixels {n_bad}") if rc == 0 else print("  Digital test failed")
        print(f"    acquisition time min: {self.dev.acqTimeMin()} s    max: {self.dev.acqTimeMax()} s")
        hasCalibration = self.dev.hasCalibration()
        npx = self.npx
        if hasCalibration:
            a, b, c, t = self.dev.calibrationDataAbct(self.id)
            a = np.array(a)
            b = np.array(b)
            c = np.array(c)
            t = np.array(t)
            print(
                "    calibration parameters:"
                + f"  a: {a.mean():.3g} +/- {a.std():.2g}"
                + f"  b: {b.mean():.3g} +/- {b.std():.2g}"
                + f"  c: {c.mean():.3g} +/- {c.std():.2g}"
                + f"  t: {t.mean():.3g} +/- {t.std():.2g}"
            )
        else:
            print("   No calibration parameters found on Chip")

    def clb_acq_done(self, n):
        """Callback function
        called by pixet.dev or __call__ when new frame is available

        Args:

            n: number of finished frames
        """

        # get frame and store in ring buffer
        frame = self.dev.lastAcqFrame()
        if mpixControl.mpixActive.is_set():
            # store data while running
            self.fBuffer[self._w_idx, :] = np.asarray(frame.data())[:]
            # remove noisy pixels from (linear) data frame based on bad-pixel list
            if mpixControl.badpixel_list is not None:
                self.fBuffer[self._w_idx][mpixControl.badpixel_list] = -1
            self.dataQ.put(self._w_idx)
            self._w_idx = self._w_idx + 1 if self._w_idx < self.Nbuf - 1 else 0

    def __call__(self):
        """Read *ac_count* frames with *ac_time* exposure time each;
        return pointer to data in buffer via Queue
        """

        # start readout-loop
        try:
            while not mpixControl.endEvent.is_set():  # keep running while active
                if mpixControl.tempQ.empty():  # update chip temperature
                    mpixControl.tempQ.put(self.dev.params.getValue("Temperature"))
                if mpixControl.mpixActive.is_set():  # read ac_count individual frames in one burst
                    if self.clbk_mode:
                        rc_clb = self.dev.doSimpleAcquisition(self.ac_count, self.ac_time)
                    else:
                        # add multiple frames into one
                        rc = self.dev.doSimpleIntegralAcquisition(self.ac_count, self.ac_time, "")
                        self.clb_acq_done(1)
                else:  # wait a bit if in paused mode
                    time.sleep(0.1)
        except Exception as e:
            # running in a background thread: signal end of run to main process
            print(f"\n!!! miniPIX error during data acquisition: {e}")
            mpixControl.runActive.clear()

        print("miniPIXdaq: endEvent seen")
        mpixControl.close_sharedMem()

    def __del__(self):
        if 'pypixet' in globals():  # only if library was successfully loaded
            pypixet.exit()


# - class and functions for data analysis  - - - - - - - - - -
class frameAnalyzer:
    def __init__(self):
        """Analyze frame data and produce a list of cluster objects,

        Args:  2d frame data, as obtained from miniPIXdaq.__call__()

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

        self.npx_x = mpixControl.deviceInfo["width"]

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

        # retrieve and store cluster data
        for _l in range(1, 1 + n_labels):
            pl = np.argwhere(f_labeled == _l)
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
            _xym, _npix, _energy, _e_mx, _bbox, _var, _angle, _xyEm, _varE = clusters[_i]
            if _npix == 0:
                continue
            # create list of cluster properties
            _c_props = [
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
            # concatenate cluster properties and list with [pixel, energy] values
            print(
                ' - ' + yaml.dump([_c_props] + [np.column_stack((_l, frame[_l])).tolist()], default_flow_style=True),
                file=file,
            )

    @staticmethod
    def write_csvheader(file):
        """Write csv header line to file"""
        csvHeader = (
            "time,x_mean,y_mean,n_pix,energy,e_mx,x_mn,y_mn,w,h,var_mx,var_mn,angle,xE_mean,yE_mean,varE_mx,varE_mn"
        )
        file.write(csvHeader + '\n')

    @staticmethod
    def write_clusterheader(file):
        """Write header for cluster data to file"""
        print("# format of list entry with cluster properties:", file=file)
        keylist = [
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
        print("keys: ", yaml.dump(keylist, default_flow_style=True), file=file)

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


# - class and functions for visualization  - - - - - - - - - -
class mpixGraphs:
    """Display of miniPIX frames and histograms for low-rate scenarios
    where on-line analysis is possible and animated graphs are meaningful

    Animated graph of (overlayed) pixel images, number of clusters per frame
    and histograms of cluster properties
    """

    def on_mpl_close(self, event):
        """call-back for matplotlib 'close_event'"""
        mpixControl.mplActive.clear()

    def on_end_button_clicked(self, event):
        # end
        # set paused mode and set state to "ending"
        mpixControl.cmdQ.put('E')
        # if still active, set pause mode and update Buttons
        if mpixControl.mpixActive.is_set():
            self.button_end.label.set_text('CLOSE')
            self.button_pr.label.set_text('ending')
            self.button_pr.set_active(False)
            if not mpixControl.from_file:
                self.stat_text.set_text("- - ending - -")

    def on_pr_button_clicked(self, event):
        # pause/resume
        if mpixControl.mpixActive.is_set():
            # in active mode, pause
            mpixControl.cmdQ.put('P')
            # toggle label of button
            self.button_pr.label.set_text('Resume')
            if not mpixControl.from_file:
                self.stat_text.set_text("- - paused - -")
        else:
            # in paused mode, resume
            mpixControl.cmdQ.put('R')
            self.button_pr.label.set_text('Pause')
            if not mpixControl.from_file:
                self.stat_text.set_text('')

    def __init__(self, nover=10, unit='keV', circ=0.5, flat=0.5, emx=250, acq_time=1.0, prescale=1):
        """initialize figure with pixel image, rate history and two histograms and a scatter plot

        Args:
           - npix: number of pixels per axis (256)
           - nover: number of frames to overlay
           - unit: unit of energy measurement ("keV" or "µs ToT")
           - circ: circularity of "round" clusters (0. - 1.)
           - flat: flatness of energy distribution of pixels in clusters (0. - 1.)
           - emx: minimum value of maximum pixel energy for alpha candidates (keV)
           - acq_time: accumulation time per read-out frame
           - prescale: prescale factor for frame analysis
        """

        # sensor properties
        self.npx = mpixControl.deviceInfo["width"]
        pitch = mpixControl.deviceInfo["pitch"] / 1000.0  # pixel size in mm
        size = pitch * mpixControl.deviceInfo["width"]
        # functions for transformations pixel number n <-> position x
        px2x = lambda n: n * pitch
        x2px = lambda x: x / pitch

        self.n_overlay = nover
        self.circularity_cut = circ
        self.flatness_cut = flat
        self.emx_cut = emx
        self.unit = unit
        self.acq_time = acq_time
        self.prescale = prescale

        # maximum number of frames in scatter plot
        self.max_n_frames_for_scatter_plot = 5000
        self.warning_issued = False

        # - data structure to store miniPIX frames and analysis results per frame
        self.framebuf = np.zeros((self.n_overlay, self.npx, self.npx), dtype=np.float32)
        self.i_buf = 0
        self.frame_count = 0
        # cumulative image
        self.cimage = np.zeros((self.npx, self.npx), dtype=np.float32)
        # frame summary statistics
        self.N_clusters = 0
        self.ClusterEnergy = 0.0
        self.N_singles = 0
        self.SingleEnergy = 0.0

        # variables for cluster statistics and histograms
        self.n_clusters = 0
        self.n_cpixels = np.array([])
        self.circularity = np.array([])
        self.flatness = np.array([])
        self.straightness = np.array([])
        self.cluster_energies = np.array([])
        self.single_energies = np.array([])
        self.n_singles_per_frame = np.array([])
        self.e_max = np.array([])

        # define colours:
        col_a = "red"
        col_b = "deepskyblue"
        col_g = "gold"

        # - prepare a figure with subplots
        self.fig = plt.figure('PIX data', figsize=(12.0, 8.5), facecolor="#1f1f1f")
        self.fig.suptitle("miniPiX Data Acquisition and Analysis", size="xx-large", color="cornsilk")
        self.fig.subplots_adjust(left=0.05, bottom=0.03, right=0.99, top=0.99, wspace=0.30, hspace=0.1)
        nrows = 16
        col1, col2, col3 = 20, 24, 30
        ncols = col3 + 1
        gs = self.fig.add_gridspec(nrows=nrows, ncols=ncols)
        plt.tight_layout()
        self.fig.canvas.mpl_connect('close_event', self.on_mpl_close)
        mpixControl.mplActive.set()

        #  add control buttons for end and pause/resume
        # End button
        self.ax_button_end = self.fig.add_axes([0.94, 0.9725, 0.05, 0.025])
        self.button_end = Button(self.ax_button_end, 'END', color='0.25', hovercolor="0.5")
        self.button_end.on_clicked(self.on_end_button_clicked)
        self.button_end.label.set_color('red')
        # pause/resume button
        self.ax_button_pr = self.fig.add_axes([0.88, 0.9725, 0.05, 0.025])
        self.button_pr = Button(self.ax_button_pr, 'Pause', color='0.25', hovercolor="0.5")
        self.id_button_pr = self.button_pr.on_clicked(self.on_pr_button_clicked)
        self.button_pr.label.set_color('wheat')

        # Print header
        # - HW info
        if mpixControl.from_file:
            _t = self.fig.text(0.0055, 0.960, "from file\n  " + mpixControl.from_filename, c='darkblue')
        else:
            _t = self.fig.text(0.0055, 0.960, "chip-id " + mpixControl.get_id() + '\n', c='darkblue')
            self.stat_text = self.fig.text(0.010, 0.958, "", color="lightblue")
        _t.set_bbox(dict(facecolor='linen', alpha=0.3, edgecolor='blue'))
        self.summary_txt = self.fig.text(0.80, 0.02, "Σ:", color="cornsilk")
        self.summary_txta = self.fig.text(0.82, 0.02, "", color=col_a)
        self.summary_txtb = self.fig.text(0.88, 0.02, "", color=col_b)
        self.summary_txtg = self.fig.text(0.94, 0.02, "", color=col_g)
        # - info on file I/O
        if mpixControl.frames_to_file:
            _t = self.fig.text(0.0055, 0.925, "writing frames: " + mpixControl.frame_filename, c='turquoise')
        if mpixControl.clusters_to_file:
            _t = self.fig.text(0.0055, 0.925, "writing clusters: " + mpixControl.cluster_filename, c='turquoise')

        # - 2d display for pixel map
        #  bad-pixel map for handling of bad pixels
        if mpixControl.badpixel_list is None:
            badpixel_map = None
        else:  # create bad-pixel map as masked array
            bp = np.zeros(self.npx * self.npx)
            bp[mpixControl.badpixel_list] = 1.0
            badpixel_map = np.ma.masked_where(bp == 1, bp).reshape((self.npx, self.npx))
            # badpixel_map = bp.reshape((self.npx, self.npx))
        #  pixel image
        self.axim = self.fig.add_subplot(gs[1:, :col1])
        self.axim.set_title("Pixel Energy Map " + self.unit, y=0.975, size="x-large")
        self.axim.set_xlabel("# x        ", loc="right")
        self.axim.set_ylabel("# y             ", loc="top")
        self.axim.set_frame_on(False)  # no default frame around graph
        if badpixel_map is not None:
            _ = self.axim.imshow(
                badpixel_map, origin="lower", cmap='gray', vmax=10.0, extent=[0, self.npx, 0, self.npx]
            )
        self.vmin, vmax = 0.5, 500
        self.img = self.axim.imshow(
            np.zeros((self.npx, self.npx)),
            origin="lower",
            cmap='hot',
            norm=LogNorm(vmin=self.vmin, vmax=vmax),
            extent=[0, self.npx, 0, self.npx],
        )
        cbar = self.fig.colorbar(self.img, shrink=0.6, aspect=40, pad=0.0075)
        self.img.set_clim(vmin=self.vmin, vmax=vmax)
        # cbar.set_label("Energy " + unit, loc="top", labelpad=-5
        txt_overlay = f"overlay of {int(self.n_overlay)} frames"
        if self.acq_time is not None and self.acq_time > 0.0:
            txt_overlay = txt_overlay + f", acquisition time {self.acq_time} s per frame"
        if self.prescale > 1:
            txt_overlay = txt_overlay + f", prescaling factor {self.prescale}"
        self.axim.text(0.01, -0.06, txt_overlay, transform=self.axim.transAxes, color="turquoise")
        self.im_text = self.axim.text(0.02, -0.085, "#", transform=self.axim.transAxes, color="bisque", alpha=0.75)
        #  show detector geometry
        col_geom = "gray"
        _rect = mpl.patches.Rectangle((0, 0), self.npx, self.npx, linewidth=1, edgecolor=col_geom, facecolor='none')
        self.axim.add_patch(_rect)
        #  show detector dimension in mm
        self.axim.arrow(146, 259.5, 110.0, 0, length_includes_head=True, width=1.5, color=col_geom)
        self.axim.arrow(110, 259.5, -110.0, 0, length_includes_head=True, width=1.5, color=col_geom)
        self.axim.text(113.0, 258, f"{size:.2f} mm")
        #    2nd x-axis in mm
        axim_x2 = self.axim.secondary_xaxis(0.935, functions=(px2x, x2px))
        axim_x2.set_frame_on(False)
        axim_x2.set_xlabel('Position [mm]', loc='right', color=col_geom)
        axim_x2.set_xlim((0.0, size))
        axim_x2.tick_params(colors=col_geom)

        # - a (vertical) rate display
        self.axRate = self.fig.add_subplot(gs[2 : nrows - 1, col1 : col2 - 1])
        pos = self.axRate.get_position()
        self.axRate.set_position([0.985 * pos.x0, pos.y0, pos.width, pos.height])
        self.axRate.xaxis.set_label_position('top')
        # self.axRate.set_ylabel('History [frame #]', rotation=-90, labelpad=15.0)
        self.axRate.set_xlabel('objects/frame')
        self.axRate.grid(linestyle='dotted', which='both')
        self.num_history_points = 300
        self.axRate.set_ylim(-self.num_history_points, 0.0)
        self.hrates = self.num_history_points * [None]
        _yplt = np.linspace(-self.num_history_points, 0.0, self.num_history_points)
        (self.line_rate,) = self.axRate.plot(
            self.hrates, _yplt, '.--', lw=1, markersize=4, color="#F0F0FC", mec="orange"
        )
        self.line_avrate = self.axRate.axvline(0.0, linestyle='--', lw=1, color="red")
        self.rate_mx = 5
        self.axRate.set_xlim(-0.25, self.rate_mx)
        self.rate_text = self.axRate.text(0.2, -0.06, "<>=", transform=self.axRate.transAxes, color="red", alpha=0.75)

        #  - histogram of pixel energies
        self.axh1 = self.fig.add_subplot(gs[1:5, col2:])
        nbins1 = 45
        min1 = 5
        max1 = 1300
        # be1 = np.linspace(min1, max1, nbins1 + 1, endpoint=True)
        # log scale
        be1 = np.geomspace(min1, max1, nbins1 + 1, endpoint=True)
        self.pxl_hist = bhist(
            ax=self.axh1,
            data=([],),
            binedges=be1,
            xlabel="pixel energies " + self.unit,
            ylabel="",
            xscale="log",
            yscale="log",
            labels=None,
            colors=('darkorange',),
        )

        # - histogram of cluster energies
        self.axh2 = self.fig.add_subplot(gs[6:10, col2:])
        nbins2 = 50
        min2 = 5  # 5keV
        max2 = 11999  # 12.5 MeV
        # be2 = np.linspace(min2, max2, nbins2 + 1, endpoint=True)
        be2 = np.geomspace(min2, max2, nbins2 + 1, endpoint=True)
        self.cl_hist = bhist(
            ax=self.axh2,
            data=([], [], []),
            binedges=be2,
            xlabel="cluster energies " + self.unit,
            ylabel="",
            xscale="log",
            yscale="log",
            labels=("linear (β)", "circular (α)", "singles"),
            colors=(col_b, col_a, col_g),
        )

        # - scatter plot: cluster energies & sizes
        self.ax3 = self.fig.add_subplot(gs[11 : nrows - 1, col2:])
        mxx = 11999
        bex = np.linspace(0.0, mxx, 300, endpoint=True)
        mxy = 55
        bey = np.linspace(0.0, mxy, mxy, endpoint=True)
        # initialize for 3 classes of ([x],[y]) pairs
        self.scpl = scatterplot(
            ax=self.ax3,
            data=(([], []), ([], []), ([], [])),
            binedges=(bex, bey),
            xlabel="cluster energies (keV)",
            ylabel="pixels per cluster",
            labels=("linear (β)", "circular (α)", "singles"),
            colors=(col_b, col_a, col_g),
        )

        # keep animated plotting active
        keep_alive_timer = self.fig.canvas.new_timer(interval=234)
        keep_alive_timer.add_callback(self.keep_alive)
        keep_alive_timer.start()

        # show plots in interactive mode
        plt.ion()
        plt.show()

        self.statistics = ""
        self.dt_last_plot = 0.0
        self.i_frame_l = 0
        self.dt_active_l = 0.0
        self.t_start = time.time()

    def keep_alive(self):
        #  dummy function called by keep_live_timer
        #     avoids blocking of animated figure observed on some systems
        return True

    def upd_histograms(self, pixel_energies, c_summary):
        """update histograms"""

        # unpack input
        n_clusters, n_cpixels, circularity, flatness, straightness, c_energies, n_singles, s_energies, e_max = c_summary

        # boolean indices for linear and circular, spiky objects
        #   (same selection of alphas as in mpixhelpers.clusterReader)
        is_round = circularity >= self.circularity_cut
        is_flat = flatness > self.flatness_cut
        is_alpha = is_round & ~is_flat & (e_max > self.emx_cut)
        is_muon = (straightness > 0.9) & is_flat

        # update histogram 1 with pixel energies
        self.pxl_hist.add((pixel_energies,))

        # update histogram 2 with cluster energies
        self.cl_hist.add((c_energies[~is_alpha], c_energies[is_alpha], s_energies))

        # update scatter
        #    protect because of large memory need of scatter plot
        if self.frame_count > self.max_n_frames_for_scatter_plot:
            if not self.warning_issued:
                print("!!! anaviz: stop updating scatter plot due to large number of frames")
                self.warning_issued = True
            return
        xlin = c_energies[~is_alpha]
        ylin = n_cpixels[~is_alpha]
        xcir = c_energies[is_alpha]
        ycir = n_cpixels[is_alpha]
        self.scpl.add([(xlin, ylin), (xcir, ycir), (s_energies, np.ones(len(s_energies)))])

    def __call__(self, frame2d, i_frame, c_summary, dt_active, dt_alive):
        """update cumulative pixel image and rate, analyze data
        and update histograms, scatter plot and status text
        """
        self.frame_count += 1
        # subtract oldest frame ...
        self.cimage -= self.framebuf[self.i_buf]
        # ... and store new one in ring-buffer
        self.framebuf[self.i_buf, :, :] = frame2d[:, :]
        # and add actual data to cumulated values
        self.cimage += frame2d
        # accumulate information on cluster properties
        if c_summary is not None:
            n_clusters, n_cpixels, circularity, flatness, straightness, cluster_energies, single_energies, e_max = (
                c_summary
            )
            n_single = n_cpixels[n_clusters]
            n_objects = n_clusters + n_single
            self.n_clusters += n_clusters
            self.n_cpixels = np.concatenate((self.n_cpixels, n_cpixels[:n_clusters]))
            self.circularity = np.concatenate((self.circularity, circularity))
            self.flatness = np.concatenate((self.flatness, flatness))
            self.straightness = np.concatenate((self.straightness, straightness))
            self.cluster_energies = np.concatenate((self.cluster_energies, cluster_energies[:n_clusters]))
            self.n_singles_per_frame = np.concatenate((self.n_singles_per_frame, [n_single]))
            # energies of all individual single pixels
            self.single_energies = np.concatenate((self.single_energies, single_energies))
            self.e_max = np.concatenate((self.e_max, e_max))
        else:
            n_objects = 0
            n_clusters = 0

        # update rate plot
        self.hrates[(self.frame_count - 1) % self.num_history_points] = np.float32(n_objects)
        k = self.frame_count % self.num_history_points
        self.line_rate.set_xdata(np.concatenate((self.hrates[k + 1 :], self.hrates[: k + 1])))
        # self.axRate.relim()
        # self.axRate.autoscale_view()
        _n = min(self.num_history_points, self.frame_count)
        _hrates = np.asarray(self.hrates)[:_n]
        _av_rate = _hrates.mean()
        _mx_rate = _hrates.max()
        self.line_avrate.set_xdata([_av_rate])
        self.rate_text.set_text(f"<> = {_av_rate:.1f}  ")
        #  adjust axis
        if _mx_rate > self.rate_mx:
            self.rate_mx = _mx_rate
            self.axRate.set_xlim(-0.1, 1.05 * self.rate_mx)
        elif 2 * _mx_rate < self.rate_mx:
            self.rate_mx = _mx_rate / 2
            self.axRate.set_xlim(-0.1, self.rate_mx)

        if self.i_buf < self.n_overlay - 1:
            self.i_buf += 1
        else:
            # buffer filled, visualize data
            summary = (
                self.n_clusters,
                self.n_cpixels,
                self.circularity,
                self.flatness,
                self.straightness,
                self.cluster_energies,
                self.n_singles_per_frame,
                self.single_energies,
                self.e_max,
            )

            pixel_energies = self.cimage[self.cimage > 0]
            self.upd_histograms(pixel_energies, summary)

            self.N_clusters = self.n_clusters
            self.ClusterEnergy = self.cluster_energies.sum()
            self.N_singles = self.n_singles_per_frame.sum()
            self.SingleEnergy = self.single_energies.sum()

            # reset buffer index and cumulative arrays
            self.i_buf = 0
            self.n_clusters = 0
            self.n_cpixels = np.array([])
            self.circularity = np.array([])
            self.flatness = np.array([])
            self.straightness = np.array([])
            self.cluster_energies = np.array([])
            self.n_singles_per_frame = np.array([])
            self.single_energies = np.array([])
            self.e_max = np.array([])

        # update, redraw and show all subplots in figure
        if dt_active - self.dt_last_plot > 0.08:  # limit number of graphics updates
            # daq alive
            _ta = "" if dt_alive == 0.0 else f" acq. alive {dt_alive:.1f}s"
            # live fraction
            _taf = "   " if mpixControl.from_file else f"|{100.0 * dt_alive / dt_active:.0f}%   "
            # object statistiscs
            self.statistics = (
                f"  clusters {self.N_clusters:.0f}|{self.ClusterEnergy:.0f}keV "
                + f"  single {self.N_singles:.0f}|{self.SingleEnergy:.0f}keV"
            )
            status = f"#{i_frame}  {dt_active:.1f}s " + _ta + _taf + self.statistics + 10 * " "
            self.img.set(data=self.cimage)
            self.im_text.set_text(status)
            if not mpixControl.tempQ.empty():  #  show frame rate and temperature
                di = i_frame - self.i_frame_l
                dt = dt_active - self.dt_active_l
                fps = di / dt
                self.i_frame_l = i_frame
                self.dt_active_l = dt_active
                self.stat_text.set_text(f"{fps:.1f} fps    {mpixControl.tempQ.get():.1f} °C")
            # collect object statistics
            n_classes, n_entries = self.cl_hist.stat()
            #            self.summary_txt.set_text(f"α: {n_entries[1]},  β: {n_entries[0]},  γ: {n_entries[2]}")
            self.summary_txta.set_text(f"{n_entries[1]}")
            self.summary_txtb.set_text(f"{n_entries[0]}")
            self.summary_txtg.set_text(f"{n_entries[2]}")

            self.fig.canvas.start_event_loop(0.001)  # better than plt.pause(), which would steal the focus
            # self.fig.canvas.draw_idle()
            # self.fig.canvas.flush_events()
            self.dt_last_plot = dt_active


# - class tying all of the above together - - - - - - - - - -
class runDAQ:
    """run miniPIX data acquisition, analysis and real-time graphics and data storage

    class to handle:

        - command-line arguments
        - initialization of miniPIX device of input file
        - real-time analysis of data frames
        - animated figures to show a live view of incoming data
        - event loop controlling data acquisition, data output to file and graphical display
    """

    @staticmethod
    def argparser():
        """parse command line arguments for mPIXdaq"""

        parser = argparse.ArgumentParser(description="Read, analyze & display miniPIX data")
        parser.add_argument('-v', '--verbosity', type=int, default=1, help='verbosity level (1)')
        parser.add_argument('-o', '--overlay', type=int, default=4, help='number of frames to overlay in graph (4)')
        parser.add_argument('-a', '--acq_time', type=float, default=0.5, help='acquisition time/frame in seconds (0.5)')
        parser.add_argument('-f', '--file', type=str, default='', help='file to store frame data')
        parser.add_argument('-w', '--writefile', type=str, default='', help='file to write cluster data')
        parser.add_argument('-t', '--time', type=int, default=36000, help='run time in seconds (36000)')
        parser.add_argument(
            '--circularity_cut', type=float, default=0.5, help='cut on circularity for alpha detection (0.5)'
        )
        parser.add_argument('--flatness_cut', type=float, default=0.5, help='cut on flatness for alpha detection (0.5)')
        parser.add_argument('--emx_cut', type=float, default=250, help='cut on maximum pixel energy (keV)')
        parser.add_argument('-p', '--prescale', type=int, default=1, help='prescaling factor for frame analysis')
        parser.add_argument('-r', '--readfile', type=str, default='', help='file to read frame data')
        parser.add_argument('-b', '--badpixels', type=str, default='', help='file with bad pixels to mask')
        parser.add_argument(
            '--no-kbdControl', dest='nkbdControl', action='store_true', help='switch off keyboard control'
        )

        return parser

    def __init__(self, wd_path=None):
        """initialize:

        - options from command line arguments
        - miniPIX detector or optionally input from file
        - graphics display
        """

        # - set current directory as working directory if no path given
        if wd_path is None:
            #    wd_path = os.getenv("HOME")
            wd_path = os.getcwd()
        self.wd_path = wd_path

        # parse command-line arguments
        args = self.argparser().parse_args()

        timestamp = time.strftime('%y%m%d-%H%M', time.localtime())

        # - set options
        self.verbosity = args.verbosity
        if args.file == '':
            self.out_filename = None
        else:
            self.out_filename = pathlib.Path(args.file).stem + '_' + timestamp + pathlib.Path(args.file).suffix
        self.read_filename = args.readfile if args.readfile != '' else None
        self.cluster_filename = args.writefile if args.writefile != '' else None
        self.fname_badpixels = args.badpixels
        self.acq_time = args.acq_time
        self.n_overlay = args.overlay
        self.circularity_cut = args.circularity_cut
        self.flatness_cut = args.flatness_cut
        self.emx_cut = args.emx_cut
        self.run_time = args.time
        self.prescale_analysis = args.prescale
        self.write_mode = "list"  # write pixel list, alternative "2d"

        # set global daq parameters
        if self.read_filename is None:
            mpixControl.from_file = False
        else:
            mpixControl.from_file = True
            mpixControl.from_filename = os.path.basename(self.read_filename)
        if self.out_filename is None:
            mpixControl.frames_to_file = False
        else:
            mpixControl.frames_to_file = True
            mpixControl.frame_filename = os.path.basename(self.out_filename)
        if self.cluster_filename is None:
            mpixControl.clusters_to_file = False
        else:
            mpixControl.clusters_to_file = True
            mpixControl.cluster_filename = os.path.basename(self.cluster_filename)
        mpixControl.daqSettings['acq_time'] = self.acq_time

        mpixControl.kbd_control = not args.nkbdControl  # keyboard control

        # - conditional import
        if self.out_filename is not None and '.npy' in self.out_filename:
            # data recording with npy_append_array()
            import_npy_append_array()

        if self.verbosity > 0:
            print(f"\n*==* script {sys.argv[0]} executing in working directory {self.wd_path}")

        if not mpixControl.from_file:
            # - load pypixet library and connect to miniPIX
            self.daq = miniPIXdaq()
            if self.daq.dev is None:
                _a = input("  Problem with miniPIX device - read data from file ? (y/n) > ")
                if _a in {'y', 'Y', 'j', 'J'}:
                    path = os.path.dirname(os.path.realpath(__file__)) + '/'
                    _fn = "BlackForestStone.yml.gz"
                    self.read_filename = path + "data/" + _fn
                    mpixControl.from_file = True
                    mpixControl.from_filename = _fn
                else:
                    exit("Exiting")
            else:  # library and device are ok
                # set path to working directory (config and output)
                os.chdir(self.wd_path)
                # check for bad-pixels file
                bpix_fn = f"{mpixControl.get_id()}_badpixels.txt"
                # bpix_fn = f"sn{mpixControl.get_sn()}_badpixels.txt"
                if mpixControl.badpixel_list is None and os.path.exists(bpix_fn):
                    mpixControl.badpixel_list = np.loadtxt(bpix_fn, dtype=np.int32).tolist()
                    print(f"*==* list of {len(mpixControl.badpixel_list)} bad pixels from file {bpix_fn}")
                self.npx = self.daq.npx
                self.unit = "(keV)" if self.daq.dev.isUsingCalibration() else "ToT (µs)"
                if self.verbosity > 1:
                    self.daq.print_device_info()
                if self.verbosity > 0:
                    print("  *  data acquisition initialized")
                    print(f"     -> frames of {self.acq_time} s duration")
                    print(f"     -> graphics overlay of {self.n_overlay} frames with {self.acq_time} s")
                    if self.prescale_analysis != 1:
                        print(f"      * analysis prescaling factor {self.prescale_analysis}")
                # access shared frame buffer !!! changed to link to shared memory if multi-processing
                # self.fBuffer = self.daq.fBuffer  # version from daq
                self.fBuffer = mpixControl.get_fbuffer()

        # set path to working directory (relative path for input and output files)
        os.chdir(self.wd_path)

        # - set-up input and output files

        if mpixControl.from_file:  # prepare reading from file
            if self.verbosity > 0:
                print("*==* reading pixel frames from file ", self.read_filename)
            self.frame_iterator = self.read_frames_from_file()
            if self.verbosity > 1:
                print(f"    Data recorded with device  {mpixControl.deviceInfo['dn']}")

        self.acq_count = mpixControl.daqSettings['acq_count']
        # file to save raw frame data
        self.out_file_yml = None
        self.out_file_npy = None
        if self.out_filename is not None:
            write_suffix = pathlib.Path(self.out_filename).suffix
            if write_suffix == '.npy':
                self.write_mode = "2d"
                self.out_file_npy = self.out_filename
            else:
                self.write_mode = "list"
                if write_suffix == '':
                    self.out_filename = self.out_filename + ".yml"
                self.out_file_yml = open(self.out_filename, "w", buffering=8192)
                print("--- #frame data", file=self.out_file_yml)  # header line
                meta_dict = dict(
                    meta_data=dict(
                        acq_time=self.acq_time,
                        acq_count=self.acq_count,
                        npixels_x=self.npx,
                        npixels_y=self.npx,
                        time=time.asctime(),
                    )
                )
                print(yaml.dump(meta_dict), file=self.out_file_yml)
                sensor_dict = dict(deviceInfo=mpixControl.deviceInfo)
                print(yaml.dump(sensor_dict), file=self.out_file_yml)
                if mpixControl.badpixel_list is not None:
                    print(
                        "badPixels:\n",
                        yaml.dump(mpixControl.badpixel_list, default_flow_style=True),
                        file=self.out_file_yml,
                    )
                # tag for data blocks
                print("frame_data:", file=self.out_file_yml)
            mpixControl.frame_filename = self.out_filename
            if self.verbosity > 0:
                print("*==* writing raw frames to file " + self.out_filename)

        # file to save cluster data from processed frames
        self.csvfile = None
        self.clusterfile = None
        if self.cluster_filename is not None:
            fn = None
            _suffix = pathlib.Path(self.cluster_filename).suffix
            if _suffix == '' or _suffix == '.yml':
                fn = self.cluster_filename + '.yml' if _suffix == '' else self.cluster_filename
                self.clusterfile = open(fn, "w", buffering=8192)
                print("--- #cluster data", file=self.clusterfile)  # header line
                frameAnalyzer.write_clusterheader(self.clusterfile)
                meta_dict = dict(
                    meta_data=dict(
                        acq_time=self.acq_time,
                        acq_count=self.acq_count,
                        npixels_x=self.npx,
                        npixels_y=self.npx,
                        time=time.asctime(),
                    )
                )
                print(yaml.dump(meta_dict), file=self.clusterfile)
                sensor_dict = dict(deviceInfo=mpixControl.deviceInfo)
                print(yaml.dump(sensor_dict), file=self.clusterfile)
                if mpixControl.badpixel_list is not None:
                    print(
                        "badPixels:\n",
                        yaml.dump(mpixControl.badpixel_list, default_flow_style=True),
                        file=self.clusterfile,
                    )
                # tag for data blocks
                print("cluster_data:", file=self.clusterfile)
            elif _suffix == '.csv':
                fn = self.cluster_filename
                self.csvfile = open(fn, "w", buffering=8192)
                frameAnalyzer.write_csvheader(self.csvfile)
            else:
                print("!!! unkown file format to store cluster data", _suffix)
            mpixControl.cluster_filename = fn
            if fn is not None and self.verbosity > 0:
                print("*==* writing clusters to file " + fn)

        # user-specified bad pixels (overrides other input sources)
        if self.fname_badpixels != '':
            mpixControl.badpixel_list = np.loadtxt(self.fname_badpixels, dtype=np.int32).tolist()
            print("*==* list of bad pixels from file ", self.fname_badpixels)

        # set-up frame analyzer
        self.frameAna = frameAnalyzer()
        if self.cluster_filename is not None and self.prescale_analysis != 1:
            print("*!!* analysis prescaling disabled to write cluster information for all frames")

        # set active flag
        mpixControl.runActive.set()
        self.mpixControl = mpixControl()

        # initialize visualizer
        self.mpixvis = mpixGraphs(
            nover=self.n_overlay,
            unit=self.unit,
            circ=self.circularity_cut,
            flat=self.flatness_cut,
            emx=self.emx_cut,
            acq_time=self.acq_time,
            prescale=self.prescale_analysis,
        )

    def read_frames_from_file(self):
        """Read frame data from file

        supports mPIXdaq .npy and .yml formats and Advacam .txt, .pmf and .clog formats,
        either raw, zipped or gzipped

        - 2d frame data from .npy or
        - (pixel energy) value pairs from .yml, .txt, .pmf or .clog

        provides:

        - frame_iterator: an iterator providing frame data
          as 2d array or list of [pixel number, value]
        - read_mode:  2d or list
        - meta-data (daq params, device info and bad pixels) if input is yaml
        """

        suffix = pathlib.Path(self.read_filename).suffix
        name = pathlib.Path(self.read_filename).stem
        suffix2 = pathlib.Path(name).suffix
        suffixes_list_mode = {'.yml', '.txt', '.pmf', '.clog'}
        if suffix in suffixes_list_mode or suffix2 in suffixes_list_mode:
            self.read_mode = 'list'
        elif suffix == '.npy' or suffix2 == '.npy':
            self.read_mode = '2d'
        else:
            exit(" Exit - unknown file extension " + suffix2 + suffix)

        meta_data = None
        self.infile = None
        # read uncompressed file formats
        if suffix == ".npy":
            fdata = np.load(self.read_filename, mmap_mode="r")
            frame_iterator = iter(fdata)
        elif suffix == ".yml":
            self.infile = open(self.read_filename, 'r')
            meta_data, frame_iterator = fileDecoders.mPIXdaq_yml(self.infile)
        elif suffix == ".txt" or suffix == ".pmf":
            self.infile = open(self.read_filename, 'r')
            frame_iterator = fileDecoders.Advacam_txt(self.infile)
        elif suffix == ".clog":
            self.infile = open(self.read_filename, 'r')
            frame_iterator = fileDecoders.Advacam_clog(self.infile)
        # read compressed input files
        elif suffix == ".gz":
            self.infile = gzip.GzipFile(self.read_filename, mode='r')
            if suffix2 == '.npy':
                fdata = np.load(self.infile)
                frame_iterator = iter(fdata)
            elif suffix2 == '.yml':
                meta_data, frame_iterator = fileDecoders.mPIXdaq_yml(self.infile)
            elif suffix2 == '.txt' or suffix2 == '.pmf':
                frame_iterator = fileDecoders.Advacam_txt(self.infile)
            elif suffix2 == '.clog':
                frame_iterator = fileDecoders.Advacam_clog(self.infile)
        elif suffix == ".zip":
            zf = zipfile.ZipFile(self.read_filename, 'r')
            # take first file with matching extension
            fnames = [_n for _n in zf.namelist() if _n.endswith(suffix2) and not _n.startswith('__MACOSX')]
            if not fnames:
                exit(f" Exit - no {suffix2} file found in archive {self.read_filename}")
            self.infile = zf.open(fnames[0])
            if suffix2 == '.yml':
                meta_data, frame_iterator = fileDecoders.mPIXdaq_yml(
                    self.infile
                )  # assume there is only one file in archive
            elif suffix2 == '.txt' or suffix2 == '.pmf':
                frame_iterator = fileDecoders.Advacam_txt(self.infile)
            elif suffix2 == '.clog':
                frame_iterator = fileDecoders.Advacam_clog(self.infile)
            else:
                fdata = np.load(self.infile)
                frame_iterator = iter(fdata)
        #
        if meta_data is not None:  # set meta data with run and device conditions
            mpixControl.daqSettings['acq_time'] = meta_data["meta_data"]['acq_time']
            mpixControl.daqSettings['acq_count'] = meta_data["meta_data"]['acq_count']
            if "deviceInfo" in meta_data.keys():
                mpixControl.deviceInfo = meta_data["deviceInfo"]
            if "badPixels" in meta_data.keys():
                mpixControl.badpixel_list = meta_data["badPixels"]

        # determine meta-data
        self.npx = mpixControl.deviceInfo["width"]
        if self.read_mode == '2d':
            shape = fdata.shape
            if len(shape) != 3 or shape[1] != self.npx or shape[2] != self.npx:
                exit(f"unexpected shape {shape} of array, expected (n_frames, {self.npx}, {self.npx})")
        if meta_data is None:
            # acquisition time not available from .npy, .txt, .pmf or .clog files: use value of option -a
            #   (a value > 0. is needed to assign different time stamps to frames)
            if self.acq_time <= 0.0:
                exit(" Exit - acquisition time (option -a) must be larger than zero")
            print(f"*==* no acquisition time in input file - assuming {self.acq_time} s per frame (set with option -a)")
        else:  # list of pixel number and energy value pairs + meta data
            self.acq_time = mpixControl.daqSettings["acq_time"]
            self.acq_count = mpixControl.daqSettings["acq_count"]
        self.unit = "(keV)"

        return frame_iterator

    def pause(self):
        """Pause data acquisition"""

        if not mpixControl.mpixActive.is_set():  # already in Paused state
            return
        mpixControl.mpixActive.clear()
        if not mpixControl.from_file:
            while not self.daq.dataQ.empty():  # drain dataQ of remaining events
                _ = self.daq.dataQ.get()
        self.t_pause = time.time()
        if mpixControl.kbd_control:
            print("  Paused - 'R' to resume     ", end="\r", flush=True)

    def resume(self):
        """Resume data acquisition"""

        if mpixControl.mpixActive.is_set():  # not in Paused state
            return
        mpixControl.mpixActive.set()
        self.dt_paused += time.time() - self.t_pause

    def end(self):
        """end data acquisition trough pause"""

        if mpixControl.mpixActive.is_set():  # set paused mode
            mpixControl.mpixActive.clear()
            if not mpixControl.from_file:
                while not self.daq.dataQ.empty():  # drain dataQ of remaining events
                    _ = self.daq.dataQ.get()
            self.t_pause = time.time()
            if mpixControl.kbd_control:
                print(
                    "  ending ...  type 'E', click 'CLOSE' or close gaphics window to terminate        ",
                    end="\r",
                    flush=True,
                )
        else:
            self.dt_paused += time.time() - self.t_pause
            # set end flag
            mpixControl.runActive.clear()

    def __call__(self):
        """run daq loop"""

        # put miniPIXdaq / frame reading  in active state
        mpixControl.mpixActive.set()

        # set up daq
        self.dt_alive = 0.0
        self.dt_active = 0.0
        self.dt_paused = 0.0
        self.t_pause = 0.0
        frame = np.zeros((self.npx * self.npx), dtype=np.int32)
        frame2d = np.zeros((self.npx, self.npx), dtype=np.int32)
        self.fps = 0.0
        i_frame = 0

        # start daq as a Thread ...
        daqProc = None
        if not mpixControl.from_file:
            daq_thread = Thread(target=self.daq, daemon=True)
            daq_thread.start()
        # ... or as a sub-process (no performance gain, unfortunately)
        #    daqProc = Process(name="daq", target=self.daq)
        #    daqProc.start()

        # link to main Figure
        self.mpixgraph_fig = self.mpixvis.fig  # keep graphics window alive

        # start daq loop
        self.t_start = time.time()
        if mpixControl.kbd_control:
            print(
                "\n" + 25 * ' ' + "\033[36m type 'E<ret>' or close graphics window to end" + "\033[31m",
                end='\r',
                flush=True,
            )
        try:
            while (self.dt_alive < self.run_time) and mpixControl.mplActive.is_set() and mpixControl.runActive.is_set():
                # check kbd input
                if not mpixControl.cmdQ.empty():
                    # decode keyboard input
                    _cmd = mpixControl.cmdQ.get()
                    if _cmd == 'E':
                        self.end()
                    if _cmd == 'P':  # pause daq
                        self.pause()
                    if _cmd == 'R':  # resume daq
                        self.resume()

                # wait here if paused
                if not mpixControl.mpixActive.is_set():
                    self.mpixgraph_fig.canvas.start_event_loop(0.01)  # keep graphics window alive
                    plt.pause(0.1)
                    continue

                # get next frame
                if self.read_filename is None:
                    try:
                        _idx = self.daq.dataQ.get(timeout=0.2)
                    except Empty:  # no data yet, keep graphics alive and check for end of run
                        self.mpixgraph_fig.canvas.start_event_loop(0.001)
                        continue
                    timestamp = time.time() - self.t_start
                    frame[:] = np.rint(self.fBuffer[_idx])  # round to integer keV
                    frame2d = frame.reshape(self.npx, self.npx)
                    self.dt_alive += self.acq_time
                    i_frame += 1
                else:  # from file
                    timestamp = i_frame * self.acq_time
                    self.dt_alive = timestamp
                    i_frame += 1
                    if self.read_mode == 'list':
                        frame[:] = 0  # empty frame
                        pixel_list = np.asarray(next(self.frame_iterator))
                        if len(pixel_list) > 0:
                            frame[pixel_list[:, 0]] = pixel_list[:, 1]  # set pixel energies
                        frame2d = frame.reshape(self.npx, self.npx)
                    else:
                        # 2d-frames as input
                        frame[:] = np.rint(next(self.frame_iterator)).reshape(self.npx * self.npx)
                        frame2d = frame.reshape(self.npx, self.npx)  # view of same data
                    if self.prescale_analysis == 1:
                        if self.acq_time > 0.0:  # wait between frames for better impression in play-back mode
                            time.sleep(max(0.0, self.acq_time - 0.2))
                        else:
                            time.sleep(0.2)

                    # mask bad pixels if requested
                    if self.fname_badpixels != '':
                        frame[mpixControl.badpixel_list] = -1

                # store frame data
                if self.out_file_yml is not None:
                    pixel_idxs = np.argwhere(frame > 0)
                    print(
                        '  - '
                        + yaml.dump(np.column_stack((pixel_idxs, frame[pixel_idxs])).tolist(), default_flow_style=True),
                        file=self.out_file_yml,
                    )
                elif self.out_file_npy is not None:
                    # write 2d frame to file in .npy format
                    with NpyAppendArray(self.out_file_npy) as npa:
                        npa.append(np.array([frame2d]))

                # further process (subset of) frames (given by prescaling factor)
                do_processing = (self.prescale_analysis == 0) or (i_frame - 1) % self.prescale_analysis == 0

                # analyze frame if writing to cluster file or for prescaled fraction of events
                if do_processing or self.cluster_filename is not None:
                    clusters, clustered_pixels = self.frameAna(frame2d)
                    # store analysis results (if requested)
                    if self.csvfile is not None:
                        self.frameAna.write_csv(self.csvfile, timestamp, clusters)
                    if self.clusterfile is not None:
                        self.frameAna.write_clusters(self.clusterfile, timestamp, frame, clusters, clustered_pixels)

                # animated visualization for prescaled fraction of events
                if do_processing:
                    cluster_summary = frameAnalyzer.get_cluster_summary(clusters)
                    self.mpixvis(frame2d, i_frame, cluster_summary, self.dt_active, self.dt_alive)
                # -- endif  analysis and visualization

                # print heart beat
                self.dt_active = time.time() - self.t_start - self.dt_paused
                self.fps = i_frame / self.dt_active
                stat = f"#{i_frame}  {self.dt_active:.0f}s  {self.fps:0.1f}fps "
                if mpixControl.kbd_control:
                    print(stat, end='\r')
            else:  # normal end of while
                if not mpixControl.mplActive.is_set():
                    mpixControl.runActive.clear()
                    print("\033[36m\n" + 20 * ' ' + " Graphics window closed, tpye <ret> ")
                else:
                    # end daq loop, print reason for end and clean up
                    if not mpixControl.runActive.is_set():
                        if mpixControl.kbd_control:
                            print("\033[36m\n" + 20 * ' ' + "'E'nd command received, type <ret>")
                        else:
                            print("\033[36m\n" + 20 * ' ' + "'E'nd command received ")
                    else:
                        mpixControl.runActive.clear()
                    if self.dt_active > self.run_time:
                        print("\033[36m\n" + 20 * ' ' + f"end after {self.dt_active:.1f} s, type <ret> ")

        except KeyboardInterrupt:
            mpixControl.runActive.clear()  # also ends thread for keyboard input
            print("\n keyboard interrupt, type <ret> " if mpixControl.kbd_control else "\n keyboard interrupt ")
        except StopIteration:
            mpixControl.runActive.clear()
            print("\033[36m\n" + 25 * ' ' + "'end-of-file reached, type <ret> ", end='')
        except Exception as e:
            mpixControl.runActive.clear()
            print("\n exception in daq loop: ", str(e))

        finally:  # end everything cleanly
            if not mpixControl.from_file:  # minipix is still active, pause reading and send end-signal
                mpixControl.mpixActive.clear()
                mpixControl.endEvent.set()
                # drain dataQ of remaining events
                while not self.daq.dataQ.empty():
                    _ = self.daq.dataQ.get()
            else:  #  reading from file, close it
                if self.infile is not None:  # (None for memory-mapped .npy)
                    self.infile.close()

            # write ond-of-run record and close all output files
            eor_dict = dict(
                eor_data=dict(Nframes=i_frame, Twall=round(self.dt_active, 1), Talive=round(self.dt_alive, 1))
            )
            if self.out_file_yml is not None:
                print(yaml.dump(eor_dict), file=self.out_file_yml)
                print("... #end", file=self.out_file_yml)  # footer line
                self.out_file_yml.flush()
                self.out_file_yml.close()
                if self.verbosity > 1:
                    print("*== yml output file closed")
            if self.csvfile is not None:
                self.csvfile.flush()
                self.csvfile.close()
                if self.verbosity > 1:
                    print("*== csv output file closed")
            if self.clusterfile is not None:
                print(yaml.dump(eor_dict), file=self.clusterfile)
                print("... #end", file=self.clusterfile)  # footer line
                self.clusterfile.flush()
                self.clusterfile.close()
                if self.verbosity > 1:
                    print("*== cluster output file closed")

            time.sleep(1.5)  # give time for processes to finish
            if not mpixControl.from_file:
                # last chance to drain dataQ
                while not self.daq.dataQ.empty():
                    _ = self.daq.dataQ.get()

            # wait for kbd control to exit
            if mpixControl.kbd_control:
                while self.mpixControl.kbdthread.is_alive():
                    time.sleep(0.2)

            # finally, close down pypixet and exit
            if not mpixControl.from_file:
                # shut-down pypixet and daq process
                pypixet.exit()
                if daqProc is not None and daqProc.is_alive():
                    daqProc.terminate()

                # release link to shared frame buffer (array must be released first)
                self.fBuffer = None
                mpixControl._shm.close()

            # finally, release access and unlink shared memory
            mpixControl.close_sharedMem()
            mpixControl.unlink_sharedMem()

            sys.exit(0)


if __name__ == "__main__":  # -  - - - - - - - - - -
    # start daq
    rD = runDAQ()
    rD()
