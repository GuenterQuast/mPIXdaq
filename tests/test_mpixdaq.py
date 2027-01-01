"""Tests for mPIXdaq; no miniPIX device or ADVACAM libraries needed

run with:  python -m pytest
"""

import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

os.environ["MPLBACKEND"] = "agg"

import numpy as np
import pytest
import yaml

from mpixdaq import mpixdaq as mp
from mpixdaq.analysis import classify
from mpixdaq.fileio import fileDecoders, frameFile
from mpixdaq.mpixhelpers import clusterReader, frameReader

ROOT = Path(__file__).resolve().parents[1]


def line_frame(deg, n=40, e=20):
    """frame with a straight track at given angle w.r.t. x-axis"""
    f = np.zeros((256, 256), dtype=np.int32)
    s = np.linspace(-n / 2, n / 2, 4 * n)
    f[
        np.rint(128 + s * np.sin(np.radians(deg))).astype(int), np.rint(128 + s * np.cos(np.radians(deg))).astype(int)
    ] = e
    return f


@pytest.fixture
def frames():
    """line, empty frame, alpha, single pixels only, line + single"""
    f = np.zeros((5, 256, 256), dtype=np.int32)
    f[0, 100, 50:70] = 20
    f[2, 28:35, 28:35] = 20
    f[2, 30:33, 30:33] = 900
    f[3, 10, 10], f[3, 200, 200] = 30, 40
    f[4], f[4, 5, 5] = line_frame(60), 50
    return f


def write_clog(fn, frames):
    with open(fn, "w") as file:
        for i, f in enumerate(frames):
            file.write(f"Frame {i + 1} ({i * 0.5}, 0.5 s)\n")
            pxl = " ".join(f"[{x}, {y}, {f[y, x]}]" for y, x in np.argwhere(f > 0))
            file.write(pxl + "\n\n" if pxl else "\n")


RUNNER = """
import sys
from mpixdaq import mpixdaq
r = mpixdaq.runDAQ()
try:
    r()
finally:
    print("ENTRIES", *[int(n) for n in r.mpixvis.n_classified])
"""


def run(cwd, *args):
    """play back file, return number of (beta, alpha, gamma, other) clusters in live display"""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    cmd = [sys.executable, "-c", RUNNER, "--no-kbdControl", "-o1", *map(str, args)]
    p = subprocess.run(cmd, cwd=cwd, env=env, input="\n\n", capture_output=True, text=True, timeout=100)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "exception" not in p.stdout, p.stdout
    return [int(n) for n in p.stdout.split("ENTRIES")[1].split()]


@pytest.mark.parametrize("deg", [-75, -45, -20, 0, 20, 45, 75, 90])
def test_angle(deg):
    clusters, _ = mp.frameAnalyzer()(line_frame(deg))
    diff = np.degrees(clusters[0][6]) - deg
    assert abs((diff + 90) % 180 - 90) < 1.5


def test_summary(frames):
    ana = mp.frameAnalyzer()
    s = mp.frameAnalyzer.get_cluster_summary(ana(frames[3])[0])
    assert s[0] == 0 and sorted(s[6]) == [30, 40]


@pytest.mark.parametrize("ext", [".clog", ".npy", ".npz", ".npy.gz", ".clog.zip"])
def test_playback_without_metadata(tmp_path, frames, ext):
    import gzip

    inp = tmp_path / ("in" + ext)
    if "clog" in ext:
        write_clog(tmp_path / "in.clog", frames)
    elif ext == ".npz":
        np.savez(inp, frames)
    else:
        np.save(tmp_path / "in.npy", frames)
    if ext.endswith(".zip"):
        with zipfile.ZipFile(inp, "w") as z:
            z.write(tmp_path / "in.clog", "in.clog")
        os.remove(tmp_path / "in.clog")
    elif ext.endswith(".gz"):
        inp.write_bytes(gzip.compress((tmp_path / "in.npy").read_bytes()))

    assert run(tmp_path, "-r", inp, "-a", 0.25, "-w", "out.yml") == [2, 1, 3, 0]
    with open(tmp_path / "out.yml") as f:
        data = yaml.load(f, Loader=yaml.CSafeLoader)["cluster_data"]
    assert sorted({c[0][0] for c in data}) == [0.0, 0.25, 0.5, 0.75, 1.0]
    # live and off-line analysis must agree
    reader = clusterReader(str(tmp_path / "out.yml"))
    reader()
    assert reader.n_frames == 5 and reader.T_alive == 1.25 and reader.N_alpha == 1
    # direct analysis of input file must give the same clusters
    direct = frameReader(str(inp), acq_time=0.25)
    direct()
    assert direct.n_frames == 5 and direct.T_alive == 1.25
    assert direct.df["pixels"].tolist() == reader.df["pixels"].tolist()
    columns = mp.frameAnalyzer.keys
    assert np.array_equal(direct.df[columns].to_numpy(float), reader.df[columns].to_numpy(float))
    # replay of cluster file reproduces original frames
    with open(tmp_path / "out.yml") as f:
        replay = list(fileDecoders.mPIXdaq_yml(f)[1])
    assert [len(f) for f in replay] == [(f > 0).sum() for f in frames]


@pytest.mark.parametrize("name", ["c.xyz", "c", "c.npz", "c.yml"])
def test_invalid_input(tmp_path, name):
    if name == "c.npz":  # ambiguous contents
        np.savez(tmp_path / name, a=np.zeros((2, 256, 256)), b=np.zeros((2, 256, 256)))
    else:
        (tmp_path / name).write_text("x: 1\n")
    with pytest.raises(SystemExit):
        frameFile(str(tmp_path / name))


def test_npy_output_and_mask(tmp_path, frames):
    np.save(tmp_path / "in.npy", frames)
    np.savetxt(tmp_path / "bad.txt", [100 * 256 + x for x in range(50, 70)], fmt="%d")
    assert run(tmp_path, "-r", "in.npy", "-b", "bad.txt", "-f", "raw.npy") == [1, 1, 3, 0]
    (out,) = tmp_path.glob("raw_*.npy")
    expected = frames.copy()
    expected[:, 100, 50:70] = -1  # masked pixels are marked by -1
    assert np.array_equal(np.load(out), expected)


def test_badpixels_in_headers(tmp_path, frames):
    """bad pixels given by option -b are documented in frame and cluster files"""
    np.save(tmp_path / "in.npy", frames)
    bad = [100 * 256 + x for x in range(50, 70)]
    np.savetxt(tmp_path / "bad.txt", bad, fmt="%d")
    run(tmp_path, "-r", "in.npy", "-b", "bad.txt", "-f", "raw.yml", "-w", "c.yml")
    (raw,) = tmp_path.glob("raw_*.yml")
    for fn in (raw, tmp_path / "c.yml"):
        assert yaml.load(fn.read_text(), Loader=yaml.CSafeLoader)["badPixels"] == bad


@pytest.mark.parametrize("ext", [".yml", ".npy"])
def test_frame_output_directory(tmp_path, frames, ext):
    """directory given with option -f is respected"""
    np.save(tmp_path / "in.npy", frames)
    (tmp_path / "sub").mkdir()
    run(tmp_path, "-r", "in.npy", "-f", "sub/raw" + ext)
    assert len(list((tmp_path / "sub").glob("raw_*" + ext))) == 1
    assert not list(tmp_path.glob("raw_*"))


def test_advacam_txt(tmp_path):
    (tmp_path / "a.txt").write_text("5\t10.6\n7\t3\n#\n#\n9\t4.0\n")
    with open(tmp_path / "a.txt") as f:
        assert list(fileDecoders.Advacam_txt(f)) == [[[5, 11], [7, 3]], [], [[9, 4]]]


def test_live_counts_agree_with_reader(tmp_path):
    """identical classification in live display and clusterReader for recorded data"""
    src, n = ROOT / "mpixdaq" / "data" / "BlackForestStone.yml.gz", 0
    import gzip

    with gzip.open(src, "rt") as f, open(tmp_path / "s.yml", "w") as out:
        for line in f:
            out.write(line)
            n += line.startswith("  - ") or line.startswith("- ")
            if n == 40 and line == "\n":
                break
    beta, alpha, gamma, other = run(tmp_path, "-r", "s.yml", "-w", "c.yml")
    reader = clusterReader(str(tmp_path / "c.yml"))
    reader()
    assert (alpha, beta, gamma) == (reader.N_alpha, reader.N_beta, reader.N_gamma)
    assert alpha + beta + gamma + other == reader.n_clusters


def test_classify():
    """alpha, beta, muon, gamma, single pixel, small and large clusters with high ionization"""
    n_pix = np.array([30, 5, 40, 4, 1, 1, 10])
    circ = np.array([0.9, 0.1, 0.0, 0.1, 0.0, 0.0, 0.1])
    flat = np.array([0.2, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    e_mx = np.array([800, 90, 60, 90, 30, 400, 400])
    straight = np.array([0.2, 0.8, 1.0, 0.5, 0, 0, 0.8])
    s = classify(n_pix, circ, flat, e_mx, straight)
    assert np.flatnonzero(s["alpha"]).tolist() == [0]
    assert np.flatnonzero(s["beta"]).tolist() == [1, 2]
    assert np.flatnonzero(s["gamma"]).tolist() == [3, 4]
    assert np.flatnonzero(s["muon"]).tolist() == [2]


def test_yaml_is_safe(tmp_path):
    (tmp_path / "evil.yml").write_text(f'x: !!python/object/apply:os.mkdir ["{tmp_path}/marker"]\n')
    with pytest.raises(yaml.YAMLError):
        clusterReader(str(tmp_path / "evil.yml")).read_data()
    assert not (tmp_path / "marker").exists()


# ---- live mode with simulated device ----

LIVE = """
import sys, time, types, signal, threading, os
import numpy as np
from mpixdaq import mpixdaq as mp
signal.signal(signal.SIGINT, signal.default_int_handler)
mode = sys.argv.pop(1)

class Err(Exception): pass
class Dev:
    n = 0
    pixcfg = types.SimpleNamespace(setModeAll=lambda m: 0)
    params = types.SimpleNamespace(getValue=lambda k: "sim sn: 1" if k == "DeviceName" else 30.0)
    def __getattr__(self, name):
        val = dict(deviceID="SIM", timepixClock=10.0, sensorType="Si", sensorPitch=55.0, sensorThickness=300,
                   width=256, height=256, hasCalibration=True, isUsingCalibration=True, fullName="sim").get(name)
        return lambda *a: val
    def registerEvent(self, name, clb): self.clb = clb
    def lastAcqFrame(self):
        f = np.zeros(65536); f[2560:2570] = 19.6; f[99] = 7.4
        return types.SimpleNamespace(data=lambda: f)
    def doSimpleAcquisition(self, n, t):
        for _ in range(n):
            if mode == "error" and Dev.n > 5: raise Err("usb connection lost")
            time.sleep(t); Dev.n += 1; self.clb(1)
pix = types.SimpleNamespace(VERSION="sim", devicesByType=lambda t: [Dev()],
    DevType=types.SimpleNamespace(MPX2=0), EventName=types.SimpleNamespace(ACQ_FINISHED=0))
def fake():
    mp.pypixet = types.SimpleNamespace(start=lambda: 0, isrunning=lambda: True, exit=lambda: 0, pixet=pix, PixetError=Err)
mp.import_pixet = fake
r = mp.runDAQ()
if mode == "sigint":
    threading.Timer(3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
r()
"""


@pytest.mark.parametrize("mode", ["normal", "error", "sigint"])
def test_live(tmp_path, mode):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    cmd = [sys.executable, "-c", LIVE, mode, "-a0.1", "-o1", "-w", "c.yml", "-t", "2" if mode == "normal" else "60"]
    p = subprocess.Popen(cmd, cwd=tmp_path, env=env, text=True, stdin=-1, stdout=-1, stderr=subprocess.STDOUT)

    def press_return():
        try:
            while p.poll() is None:
                p.stdin.write("\n")
                p.stdin.flush()
                time.sleep(0.5)
        except OSError:
            pass

    threading.Thread(target=press_return, daemon=True).start()
    timer = threading.Timer(40, p.kill)
    timer.start()
    out = p.stdout.read()
    rc = p.wait()
    timer.cancel()
    assert rc == 0, out
    assert "Traceback" not in out, out
    assert ("usb connection lost" in out) == (mode == "error")
    data = yaml.load((tmp_path / "c.yml").read_text(), Loader=yaml.CSafeLoader)["cluster_data"]
    assert [c[0][4] for c in data[:2]] == [200.0, 7.0]  # 10 pixels of 19.6 -> 20 keV, 7.4 -> 7 keV


def test_pause_does_not_spin():
    class params:
        calls = 0

        @classmethod
        def getValue(cls, _):
            cls.calls += 1
            return 30.0

    class pypixet:
        exit = staticmethod(lambda: None)

    mp.pypixet = pypixet
    daq = mp.miniPIXdaq.__new__(mp.miniPIXdaq)
    daq.dev = type("Dev", (), {"params": params})()
    daq.clbk_mode, daq.ac_count, daq.ac_time = True, 1, 0.1
    mp.mpixControl.mpixActive.clear()
    t = threading.Thread(target=daq, daemon=True)
    t.start()
    t0 = time.process_time()
    time.sleep(1)
    cpu = time.process_time() - t0
    mp.mpixControl.endEvent.set()
    t.join(2)
    mp.mpixControl.endEvent.clear()
    assert not t.is_alive() and cpu < 0.3
