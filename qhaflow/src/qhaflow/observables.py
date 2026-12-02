"""Observables evaluated on the ensemble configurations, and their average.

Parser specifications (``observable.parser`` in the config):

* ``energy``                 total energy (eV), from pw.out or result.extxyz (MLIP)
* ``pyzfs`` / ``pyzfs:path`` D tensor (3x3) from a pyzfs ``zfs.xml``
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

from .backends import for_dir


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
        return lambda d: np.array(for_dir(Path(d)).read_energy(Path(d)))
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


def group_samples(values: np.ndarray, displacements: np.ndarray | None = None):
    """Group the configurations into independent samples.

    Antithetic (+u, -u) pairs are recognised from the displacements actually
    used, whatever generated them: consecutive pairs (native backend) or the
    two halves of the ensemble. Without pairs (or without displacements)
    every configuration is its own sample.

    Returns (groups, pairing) with groups of shape (M, k, *value_shape),
    k = 2 for pairs and 1 otherwise; pairing is 'consecutive', 'halves' or 'none'.
    """
    values = np.asarray(values, float)
    n = len(values)
    if displacements is not None and n >= 2 and n % 2 == 0 and len(displacements) == n:
        u = np.asarray(displacements, float).reshape(n, -1)
        tol = 1e-8 * max(np.abs(u).max(), 1e-12)
        if np.allclose(u[1::2], -u[0::2], rtol=0, atol=tol):
            return values.reshape(n // 2, 2, *values.shape[1:]), "consecutive"
        if np.allclose(u[n // 2:], -u[: n // 2], rtol=0, atol=tol):
            return np.stack([values[: n // 2], values[n // 2:]], axis=1), "halves"
    return values.reshape(n, 1, *values.shape[1:]), "none"


def average(groups: np.ndarray, pairing: str = "none") -> dict:
    """Mean and standard error; the independent samples are the group means
    (pair means for antithetic sampling)."""
    groups = np.asarray(groups, float)
    samples = groups.mean(axis=1)
    m = len(samples)
    mean = samples.mean(axis=0)
    err = samples.std(axis=0, ddof=1) / np.sqrt(m) if m > 1 else np.zeros_like(mean)
    return {"n_configs": int(groups.shape[0] * groups.shape[1]), "n_independent": m,
            "pairing": pairing, "mean": np.asarray(mean).tolist(), "stderr": np.asarray(err).tolist()}


def mean_tensor_de(t: np.ndarray):
    """D, E, principal values (sorted by |.|) and eigenvectors of the
    symmetric, traceless part of a 3x3 tensor."""
    t = np.asarray(t, float).reshape(3, 3)
    t = 0.5 * (t + t.T)
    t = t - np.trace(t) / 3.0 * np.eye(3)
    w, v = np.linalg.eigh(t)
    idx = np.argsort(np.abs(w))                 # |Dxx| <= |Dyy| <= |Dzz|
    w, v = w[idx], v[:, idx]
    return 1.5 * w[2], 0.5 * abs(w[0] - w[1]), w, v


def d_e_from_tensor(groups: np.ndarray, n_bootstrap: int = 1000,
                    rng: np.random.Generator | None = None) -> dict:
    """D and E of the *mean* tensor, with bootstrap errors.

    ``groups``: (M, k, 3, 3) or (M, k, 9) from :func:`group_samples`. The
    bootstrap resamples whole groups (pairs, for antithetic sampling), which
    keeps the +u/-u correlation inside each resampled sample.
    """
    g = np.asarray(groups, float)
    g = g.reshape(g.shape[0], g.shape[1], 3, 3)
    samples = g.mean(axis=1)                    # (M, 3, 3)
    m = len(samples)
    D, E, w, v = mean_tensor_de(samples.mean(axis=0))
    out = {"D": float(D), "E": float(E), "principal_values": w.tolist(),
           "principal_axis_z": v[:, 2].tolist()}
    if n_bootstrap and m > 1:
        rng = rng or np.random.default_rng()
        boot = np.empty((n_bootstrap, 2))
        for b in range(n_bootstrap):
            Db, Eb, _, _ = mean_tensor_de(samples[rng.integers(0, m, size=m)].mean(axis=0))
            boot[b] = Db, Eb
        err = boot.std(axis=0, ddof=1)
        out.update({"D_err": float(err[0]), "E_err": float(err[1]), "n_bootstrap": int(n_bootstrap)})
    return out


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
