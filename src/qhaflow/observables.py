"""Observables evaluated on the ensemble configurations, and their average.

Parser specifications (``observable.parser`` in the config):

* ``energy``                 total energy of pw.out (eV)
* ``pyzfs`` / ``pyzfs:path`` D tensor (3x3, MHz) from a pyzfs ``zfs.xml``
                             (default path ``zfs.xml`` inside the config folder)
* ``loadtxt:file``           ``numpy.loadtxt`` of a file written by your commands
* ``python:module:function`` any function ``f(config_dir: Path) -> array-like``
"""

from __future__ import annotations

import importlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .qe import pwoutput


def _pyzfs(path: Path) -> np.ndarray:
    """Read the D tensor from pyzfs' zfs.xml."""
    root = ET.parse(path).getroot()
    for el in root.iter():
        if el.tag.lower() in ("d_tensor", "dtensor", "d_tensor_mhz"):
            vals = [float(x) for x in re.split(r"[\s,\[\]]+", el.text or "") if x]
            return np.array(vals).reshape(3, 3)
    raise ValueError(f"{path}: no D_tensor element found")


def get_parser(spec: str):
    kind, _, arg = spec.partition(":")
    if kind == "energy":
        return lambda d: np.array(pwoutput.read_energy(Path(d) / "pw.out"))
    if kind == "pyzfs":
        rel = arg or "zfs.xml"
        return lambda d: _pyzfs(Path(d) / rel)
    if kind == "loadtxt":
        if not arg:
            raise ValueError("loadtxt parser needs a file name: 'loadtxt:zfs.dat'")
        return lambda d: np.loadtxt(Path(d) / arg)
    if kind == "python":
        mod, _, func = arg.rpartition(":")
        if not mod:
            raise ValueError("use 'python:package.module:function'")
        return getattr(importlib.import_module(mod), func)
    raise ValueError(f"unknown observable parser '{spec}'")


def d_e_from_tensor(t: np.ndarray) -> dict:
    """Axial D and rhombic E from a (traceless part of a) 3x3 ZFS tensor."""
    t = 0.5 * (t + t.T)
    t = t - np.trace(t) / 3 * np.eye(3)
    w, v = np.linalg.eigh(t)
    idx = np.argsort(np.abs(w))          # |Dxx| <= |Dyy| <= |Dzz|
    dxx, dyy, dzz = w[idx]
    return {"D": float(1.5 * dzz), "E": float(abs(dxx - dyy) / 2),
            "principal_values": w[idx].tolist(), "principal_axis_z": v[:, idx[2]].tolist()}


def average(values: np.ndarray, antithetic: bool) -> dict:
    """Mean and standard error. With antithetic sampling the independent
    samples are the pair means (+u, -u), so the error is computed on those."""
    values = np.asarray(values, float)
    n = len(values)
    if antithetic and n >= 4 and n % 2 == 0:
        samples = 0.5 * (values[0::2] + values[1::2])
    else:
        samples = values
    mean = samples.mean(axis=0)
    err = samples.std(axis=0, ddof=1) / np.sqrt(len(samples)) if len(samples) > 1 else np.zeros_like(mean)
    return {"n_configs": n, "n_independent": len(samples), "mean": np.asarray(mean).tolist(),
            "stderr": np.asarray(err).tolist()}


def plot_convergence(values: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = np.asarray(values, float).reshape(len(values), -1)
    cum = np.cumsum(v, axis=0) / np.arange(1, len(v) + 1)[:, None]
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in range(min(v.shape[1], 9)):
        ax.plot(np.arange(1, len(v) + 1), cum[:, k], lw=1, label=f"component {k}")
    ax.set_xlabel("number of configurations")
    ax.set_ylabel("cumulative mean")
    ax.set_title(title)
    if v.shape[1] > 1:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_json(path: Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, indent=2))
