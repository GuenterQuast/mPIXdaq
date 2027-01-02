#!/usr/bin/env python3
"""
mpix_deadtime.py: measure frame rate and dead time of the miniPIX read-out

Uses only the ADVACAM library pypixet as shipped with the package mpixdaq;
no buffer, queue, analysis or graphics of mPIXdaq is involved.

Steps of increasing work in the call-back function:
  empty : count frames only             -> limit of SDK and device
  frame : + dev.lastAcqFrame()
  data  : + frame.data()
  copy  : + copy to float32 numpy array -> as done by mPIXdaq

Each step is measured with few and with many frames per burst, i.e. per call
of doSimpleAcquisition(), to see the time needed to restart the acquisition.

Usage:  python mpix_deadtime.py [-a 0.028] [-n 200] [-b 20 200]
"""

import argparse
import os
import sys
import time

# pypixet needs '.' in LD_LIBRARY_PATH on some systems: set and restart script
if __name__ == "__main__" and not sys.platform.startswith("win"):
    ldp = os.environ.get("LD_LIBRARY_PATH", "")
    if "." not in ldp.split(":"):
        os.environ["LD_LIBRARY_PATH"] = ldp + ":." if ldp else "."
        os.execv(sys.executable, [sys.executable, *sys.argv])

import numpy as np

from mpixdaq import mpixdaq as mp

STEPS = ("empty", "frame", "data", "copy")


class Callback:
    """called by the SDK for each finished frame"""

    def __init__(self, dev):
        self.dev = dev
        self.buffer = np.zeros(dev.width() * dev.height(), dtype=np.float32)
        self.data_type = None
        self.reset("empty")

    def reset(self, step):
        self.level = STEPS.index(step)
        self.t_end = []  # time at end of each call
        self.t_busy = 0.0  # total time spent in call-back
        self.error = None

    def __call__(self, n):
        t0 = time.perf_counter()
        try:
            if self.level >= 1:
                frame = self.dev.lastAcqFrame()
            if self.level >= 2:
                data = frame.data()
                self.data_type = type(data).__name__
            if self.level >= 3:
                self.buffer[:] = np.asarray(data)
        except Exception as e:  # noqa: BLE001  (must not get lost inside the SDK)
            self.error = e
        t1 = time.perf_counter()
        self.t_busy += t1 - t0
        self.t_end.append(t1)


def measure(dev, clb, step, acq_time, n_frames, burst):
    """read n_frames in bursts, print result"""
    clb.reset(step)
    n_bursts = max(1, round(n_frames / burst))
    n_expected = n_bursts * burst
    t_start = time.perf_counter()
    for _ in range(n_bursts):
        rc = dev.doSimpleAcquisition(burst, acq_time)
        if rc:  # SDK returns None (or 0) if o.k.
            sys.exit(f"!!! doSimpleAcquisition failed, return code {rc}")
    t_stop = time.perf_counter()
    # call-backs may still be pending if executed asynchronously
    while len(clb.t_end) < n_expected and time.perf_counter() - t_stop < 2.0:
        time.sleep(0.01)
    if clb.error is not None:
        raise clb.error
    n = len(clb.t_end)
    if n == 0:
        sys.exit("!!! no call-back received")

    period = (max(t_stop, clb.t_end[-1]) - t_start) / n_expected
    note = "" if n == n_expected else f"   !!! only {n} of {n_expected} call-backs"
    print(
        f"{step:>6} {burst:7d} {1 / period:9.1f} {1e3 * period:10.1f} {1e3 * (period - acq_time):9.1f}"
        + f" {100 * (1 - acq_time / period):8.0f} {1e3 * clb.t_busy / n:12.2f}{note}"
    )


def main():
    parser = argparse.ArgumentParser(description="measure dead time of miniPIX read-out")
    parser.add_argument("-a", "--acq_time", type=float, default=0.028, help="exposure time per frame in s (0.028)")
    parser.add_argument("-n", "--n_frames", type=int, default=200, help="frames per measurement (200)")
    parser.add_argument("-b", "--burst", type=int, nargs="+", default=[20, 200], help="frames per burst (20 200)")
    args = parser.parse_args()
    if args.acq_time <= 0 or args.n_frames < 1 or min(args.burst) < 1:
        parser.error("all values must be positive")

    # initialize library and first miniPIX device, same settings as in mPIXdaq
    mp.import_pixet()
    pypixet = mp.pypixet
    pypixet.start()
    try:
        pixet = pypixet.pixet
        devs = pixet.devicesByType(pixet.DevType.MPX2)
        if len(devs) == 0:
            sys.exit("!!! no miniPIX device found")
        dev = devs[0]
        dev.loadFactoryConfig()
        dev.pixcfg.setModeAll(1)  # time-over-threshold
        print(f"*==* {dev.fullName()}, exposure time {1e3 * args.acq_time:.1f} ms per frame\n")

        clb = Callback(dev)
        dev.registerEvent(pixet.EventName.ACQ_FINISHED, clb)
        dev.doSimpleAcquisition(5, args.acq_time)  # warm-up, not counted
        time.sleep(0.5)

        print("  step   burst  rate(Hz) period(ms)  dead(ms)  dead(%)  callback(ms)")
        for burst in args.burst:
            for step in STEPS:
                measure(dev, clb, step, args.acq_time, args.n_frames, burst)
        print(f"\ntype returned by frame.data(): {clb.data_type}")
    finally:
        pypixet.exit()


if __name__ == "__main__":
    main()
