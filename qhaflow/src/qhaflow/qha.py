"""Quasi-harmonic analysis with PhonopyQHA, plus the automatic checks that in
the original procedure were done by looking at helmholtz-volume.pdf."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from phonopy import PhonopyQHA  # noqa: E402
from phonopy.file_IO import read_thermal_properties_yaml  # noqa: E402


def write_eos_data(path: Path, volumes, energies) -> None:
    np.savetxt(path, np.column_stack([volumes, energies]), fmt="%.8f",
               header="volume[A^3]  E_DFT[eV]  (relaxed internal coordinates)")


def run_qha(volumes, energies, thermal_files, pressure: float, eos: str, t_max: float,
            outdir: Path, thin_number: int = 3, edge_margin: float = 0.1,
            requested_temperatures=()) -> dict:
    """Run PhonopyQHA, write all the phonopy-qha outputs into ``outdir`` and
    check that V(T) stays well inside the volume grid.

    Returns a summary dict with errors/warnings and the V(T) table.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    order = np.argsort(volumes)
    volumes = np.asarray(volumes)[order]
    energies = np.asarray(energies)[order]
    thermal_files = [str(thermal_files[i]) for i in order]
    temps, cv, entropy, fe, n_modes, n_int = read_thermal_properties_yaml(thermal_files)

    errors, warnings = [], []
    imin = int(np.argmin(energies))
    if imin in (0, len(energies) - 1):
        errors.append("the minimum of E_DFT(V) is at the edge of the volume grid: extend the grid")

    import warnings as _w
    _w.filterwarnings("ignore", category=DeprecationWarning, module="phonopy")
    qha = PhonopyQHA(volumes=volumes, electronic_energies=energies, temperatures=temps,
                     free_energy=fe, cv=cv, entropy=entropy, pressure=pressure,
                     eos=eos, t_max=t_max, verbose=False)

    def out(name):
        return str(outdir / name)

    qha.write_helmholtz_volume(filename=out("helmholtz-volume.dat"))
    qha.write_helmholtz_volume_fitted(thin_number, filename=out("helmholtz-volume_fitted.dat"))
    qha.write_volume_temperature(filename=out("volume-temperature.dat"))
    qha.write_thermal_expansion(filename=out("thermal_expansion.dat"))
    qha.write_gibbs_temperature(filename=out("gibbs-temperature.dat"))
    qha.write_bulk_modulus_temperature(filename=out("bulk_modulus-temperature.dat"))
    qha.write_heat_capacity_P_numerical(filename=out("Cp-temperature.dat"))
    qha.write_heat_capacity_P_polyfit(filename=out("Cp-temperature_polyfit.dat"),
                                      filename_ev=out("entropy-volume.dat"),
                                      filename_cvv=out("Cv-volume.dat"),
                                      filename_dsdvt=out("dsdv-temperature.dat"))
    qha.write_gruneisen_temperature(filename=out("gruneisen-temperature.dat"))
    for fn, name in [
        (lambda f: qha.plot_pdf_helmholtz_volume(thin_number=thin_number, filename=f), "helmholtz-volume.pdf"),
        (lambda f: qha.plot_pdf_volume_temperature(filename=f), "volume-temperature.pdf"),
        (lambda f: qha.plot_pdf_thermal_expansion(filename=f), "thermal_expansion.pdf"),
        (lambda f: qha.plot_pdf_gibbs_temperature(filename=f), "gibbs-temperature.pdf"),
        (lambda f: qha.plot_pdf_bulk_modulus_temperature(filename=f), "bulk_modulus-temperature.pdf"),
    ]:
        try:
            fn(out(name))
        except Exception as exc:  # plotting must never break the workflow
            warnings.append(f"could not plot {name}: {exc}")
    import matplotlib.pyplot as plt
    plt.close("all")

    v_t = np.asarray(qha.volume_temperature)
    t_qha = np.asarray(temps)[: len(v_t)]
    span = volumes[-1] - volumes[0]
    lo = volumes[0] + edge_margin * span
    hi = volumes[-1] - edge_margin * span
    safe = (v_t >= lo) & (v_t <= hi)
    t_safe_max = float(t_qha[safe].max()) if safe.any() else None
    if not safe.all():
        bad = t_qha[~safe]
        warnings.append(f"V(T) closer than {edge_margin:.0%} to the grid edge for "
                        f"T in [{bad.min():g}, {bad.max():g}] K")
    for t in requested_temperatures:
        if t > t_qha.max():
            errors.append(f"T = {t} K is beyond the QHA temperature range ({t_qha.max():g} K)")
            continue
        v = float(np.interp(t, t_qha, v_t))
        if not lo <= v <= hi:
            errors.append(f"V(T={t} K) = {v:.3f} A^3 is too close to the edge of the volume "
                          f"grid [{volumes[0]:.3f}, {volumes[-1]:.3f}]: extend the grid")

    nimag = [int(a - b) for a, b in zip(n_modes, n_int)] if n_modes else []
    summary = {
        "pressure_GPa": pressure,
        "eos": eos,
        "volumes": volumes.tolist(),
        "temperatures": t_qha.tolist(),
        "volume_temperature": v_t.tolist(),
        "max_safe_temperature": t_safe_max,
        "modes_below_cutoff": nimag,
        "errors": errors,
        "warnings": warnings,
    }
    (outdir / "qha_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def volume_at(summary: dict, temperature: float) -> float:
    return float(np.interp(temperature, summary["temperatures"], summary["volume_temperature"]))
