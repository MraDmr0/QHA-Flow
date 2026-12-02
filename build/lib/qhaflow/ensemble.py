"""Atomic configurations distributed according to the (quantum or classical)
harmonic density matrix at temperature T.

For each normal mode nu of the supercell (Gamma point of the supercell =
all phonons of the supercell), the mass-weighted coordinate Q_nu is Gaussian
with variance

    quantum:   sigma^2 = hbar / (2 omega) * coth(hbar omega / 2 k_B T)
    classical: sigma^2 = k_B T / omega^2

and the Cartesian displacement of atom i is u_i = sum_nu e_{i,nu} Q_nu / sqrt(m_i).
The 3 rigid translations are excluded. With ``antithetic=True`` the
configurations come in pairs (+u, -u): odd terms cancel exactly in averages,
which strongly reduces the statistical error (this is also what
python-sscha does by default).

Backend 'sscha' reproduces the original example (cellconstructor +
sscha.Ensemble from the QE-like dynmat file) and is kept for comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .constants import AMU, ANG, HBAR, KB
from .dynmat import omega2_to_thz, supercell_gamma_modes


def mode_sigmas(omega2: np.ndarray, temperature: float, classical: bool,
                n_translations: int = 3, imaginary: str = "error"):
    """Standard deviation of each mass-weighted normal coordinate (amu^1/2 A).

    Returns (sigma, mask_of_sampled_modes, info).
    """
    order = np.argsort(np.abs(omega2))
    sampled = np.ones(len(omega2), bool)
    sampled[order[:n_translations]] = False
    neg = sampled & (omega2 < 0)
    if neg.any():
        lowest = omega2_to_thz(omega2[neg]).min()
        if imaginary == "error":
            raise ValueError(f"{neg.sum()} imaginary modes (lowest {lowest:.4f} THz): "
                             "fix the phonons or set ensemble.imaginary = 'abs'")
    omega = np.sqrt(np.abs(omega2))
    sigma2 = np.zeros_like(omega)
    w = omega[sampled]
    if classical:
        if temperature <= 0:
            raise ValueError("classical sampling at T = 0 gives no displacements")
        s2 = KB * temperature / w**2
    else:
        if temperature > 0:
            x = HBAR * w / (2 * KB * temperature)
            s2 = HBAR / (2 * w) / np.tanh(x)
        else:
            s2 = HBAR / (2 * w)
    sigma2[sampled] = s2 / (AMU * ANG**2)              # -> amu A^2
    info = {"n_imaginary": int(neg.sum()),
            "translations_THz": omega2_to_thz(omega2[order[:n_translations]]).tolist()}
    return np.sqrt(sigma2), sampled, info


def sample_displacements(fc: np.ndarray, masses: np.ndarray, temperature: float,
                         n_configs: int, rng: np.random.Generator, classical=False,
                         antithetic=True, n_translations=3, imaginary="error"):
    """Return (u, info) with u of shape (n_configs, N, 3) in Angstrom."""
    omega2, evecs = supercell_gamma_modes(fc, masses)
    sigma, sampled, info = mode_sigmas(omega2, temperature, classical, n_translations, imaginary)
    n_draw = n_configs // 2 if antithetic else n_configs
    q = rng.standard_normal((n_draw, len(sigma))) * sigma
    u = (q @ evecs.T) / np.sqrt(np.repeat(masses, 3))
    if antithetic:
        u = np.stack([u, -u], axis=1).reshape(2 * n_draw, -1)
    n = len(masses)
    # analytic mean square displacement per atom (A^2), for a sanity check
    msd = ((evecs**2) * sigma**2).sum(axis=1) / np.repeat(masses, 3)
    info.update({
        "frequencies_THz": omega2_to_thz(omega2).tolist(),
        "msd_analytic_A2": msd.reshape(n, 3).sum(axis=1).tolist(),
    })
    return u.reshape(-1, n, 3), info


def sscha_displacements(dynmat_file: Path, workdir: Path, temperature: float, n_configs: int,
                        antithetic: bool = True, env_setup: str = ""):
    """Displacements generated with python-sscha, as in the original example.

    The generation runs ``data/sscha_generate.py`` in a subprocess. With
    ``env_setup`` (shell lines, e.g. ``conda activate sscha``) it runs in that
    environment, so sscha/cellconstructor need not be installed next to
    phonopy; without it, the current python is used.
    """
    import shutil
    import subprocess
    import sys
    from importlib import resources

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(dynmat_file, workdir / "matdyn1")
    script = workdir / "sscha_generate.py"
    with resources.as_file(resources.files("qhaflow") / "data" / "sscha_generate.py") as f:
        shutil.copy(f, script)
    out = workdir / "displacements_sscha.npy"
    args = f"matdyn {temperature!r} {int(n_configs)} {out.name} {int(bool(antithetic))}"
    if env_setup:
        cmd = ["bash", "-c", f"{env_setup}\npython sscha_generate.py {args}"]
    else:
        cmd = [sys.executable, "sscha_generate.py", *args.split()]
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
    (workdir / "sscha_generate.log").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    if res.returncode != 0 or not out.is_file():
        tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-15:])
        raise RuntimeError(f"sscha generation failed (log: {workdir / 'sscha_generate.log'}):\n{tail}")
    return np.load(out), {"backend": "sscha", "sscha_environment": bool(env_setup)}


def write_ensemble_info(path: Path, info: dict, u: np.ndarray, **extra) -> None:
    sample_msd = (u**2).sum(axis=2).mean(axis=0)
    info = dict(info)
    info.update(extra)
    info["msd_sample_A2"] = sample_msd.tolist()
    if "msd_analytic_A2" in info:
        a = np.array(info["msd_analytic_A2"])
        info["msd_relative_deviation_mean"] = float(np.mean(np.abs(sample_msd - a) / np.maximum(a, 1e-12)))
    Path(path).write_text(json.dumps(info, indent=1))
