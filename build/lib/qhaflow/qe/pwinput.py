"""Reading and writing pw.x input files.

Design choices
--------------
* Namelist values are kept as *raw Fortran strings* (``"1d-10"``, ``".true."``,
  ``"'bfgs'"``): nothing is converted to float and back, so the input that
  reaches pw.x is exactly what the user wrote (no ``nspin = 2.0``).
* The structure is always written as ``ibrav = 0`` with ``CELL_PARAMETERS
  angstrom`` and ``ATOMIC_POSITIONS angstrom``; cell-related SYSTEM keys
  (celldm, A, B, C, cosAB, ...) are dropped.
* Species labels (e.g. ``Fe1``/``Fe2`` with different magnetisations), masses
  from ATOMIC_SPECIES and ``if_pos`` flags are carried with the structure as
  ASE per-atom arrays (``qe_labels``, ``qe_ifpos``).
* Cards other than species/positions/cell/k-points (HUBBARD, OCCUPATIONS, ...)
  are passed through verbatim.
"""

from __future__ import annotations

import copy
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

NAMELIST_ORDER = ["CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL"]
CARD_NAMES = (
    "ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "ADDITIONAL_K_POINTS",
    "CELL_PARAMETERS", "OCCUPATIONS", "CONSTRAINTS", "ATOMIC_VELOCITIES",
    "ATOMIC_FORCES", "SOLVENTS", "HUBBARD",
)
CELL_KEYS = {"celldm(1)", "celldm(2)", "celldm(3)", "celldm(4)", "celldm(5)",
             "celldm(6)", "a", "b", "c", "cosab", "cosac", "cosbc", "ibrav",
             "nat", "ntyp"}
# integer-valued keys: "2.0" would make the Fortran read fail
INTEGER_KEYS = {"nspin", "nbnd", "nstep", "iprint", "nr1", "nr2", "nr3", "nr1s",
                "nr2s", "nr3s", "nqx1", "nqx2", "nqx3", "lda_plus_u_kind",
                "electron_maxstep", "mixing_ndim", "diago_david_ndim",
                "bfgs_ndim", "nraise", "edir", "report", "max_seconds"}
RELAX_CALCS = {"relax", "md", "vc-relax", "vc-md"}
VC_CALCS = {"vc-relax", "vc-md"}


# --------------------------------------------------------------------------- #
# low level helpers
# --------------------------------------------------------------------------- #
def _strip_comment(line: str) -> str:
    """Remove a Fortran '!' comment that is not inside quotes."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch in ("!", "#"):
            return line[:i]
    return line


def _split_assignments(text: str) -> list[str]:
    """Split on commas outside quotes and parentheses."""
    parts, buf, depth, quote = [], [], 0, None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def to_fortran(value) -> str:
    """Convert a Python/YAML value to a Fortran namelist literal.

    Strings that already look like Fortran literals (quoted strings, logicals,
    numbers with d/e exponents) are passed through unchanged; other strings
    are quoted.
    """
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    s = str(value).strip()
    if s.startswith(("'", '"')):
        return s
    if s.lower() in (".true.", ".false.", ".t.", ".f."):
        return s
    if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([dDeE][-+]?\d+)?", s):
        return s
    return f"'{s}'"


def fortran_to_str(raw: str) -> str:
    """Strip quotes from a raw Fortran string literal."""
    return raw.strip().strip("'\"")


# --------------------------------------------------------------------------- #
# template object
# --------------------------------------------------------------------------- #
@dataclass
class Species:
    label: str
    mass: float
    pseudo: str


@dataclass
class PWTemplate:
    """Parsed pw.x input: namelists (raw values) + cards (raw lines)."""

    namelists: "OrderedDict[str, OrderedDict[str, str]]" = field(default_factory=OrderedDict)
    cards: "OrderedDict[str, tuple[str, list[str]]]" = field(default_factory=OrderedDict)
    source: Path | None = None

    # -- accessors --------------------------------------------------------- #
    def get(self, namelist: str, key: str, default=None):
        return self.namelists.get(namelist.upper(), {}).get(key.lower(), default)

    def set(self, namelist: str, key: str, value) -> None:
        nl = self.namelists.setdefault(namelist.upper(), OrderedDict())
        nl[key.lower()] = to_fortran(value)

    def remove(self, namelist: str, key: str) -> None:
        self.namelists.get(namelist.upper(), {}).pop(key.lower(), None)

    @property
    def species(self) -> list[Species]:
        if "ATOMIC_SPECIES" not in self.cards:
            raise ValueError("ATOMIC_SPECIES card missing from the QE input")
        out = []
        for line in self.cards["ATOMIC_SPECIES"][1]:
            tok = line.split()
            if len(tok) >= 3:
                out.append(Species(tok[0], float(tok[1].replace("d", "e").replace("D", "e")), tok[2]))
        return out

    def mass_of(self, label: str) -> float:
        for sp in self.species:
            if sp.label == label:
                return sp.mass
        raise KeyError(f"species '{label}' not in ATOMIC_SPECIES")

    def copy(self) -> "PWTemplate":
        return copy.deepcopy(self)

    # -- mutation helpers -------------------------------------------------- #
    def apply_overrides(self, overrides: dict | None) -> None:
        """overrides = {namelist: {key: value or None}}; None deletes the key."""
        for nl, kv in (overrides or {}).items():
            for k, v in (kv or {}).items():
                if v is None:
                    self.remove(nl, k)
                else:
                    self.set(nl, k, v)

    def set_kpoints(self, spec: str | None) -> None:
        """spec: 'gamma' or e.g. 'automatic 2 2 2 0 0 0' (options + data)."""
        if not spec:
            return
        tok = str(spec).split()
        opt = tok[0]
        data = " ".join(tok[1:])
        self.cards["K_POINTS"] = (opt, [data] if data else [])

    def resolve_pseudo_dir(self, base: Path) -> None:
        """Make a relative pseudo_dir absolute (tasks run in nested folders)."""
        raw = self.get("CONTROL", "pseudo_dir")
        if raw is None:
            return
        p = Path(fortran_to_str(raw)).expanduser()
        if not p.is_absolute():
            p = (base / p).resolve()
        self.set("CONTROL", "pseudo_dir", f"'{p}'")


def parse_pw_input(path: str | Path) -> PWTemplate:
    path = Path(path)
    lines = path.read_text().splitlines()
    tpl = PWTemplate(source=path)
    i = 0
    n = len(lines)
    while i < n:
        raw = _strip_comment(lines[i]).strip()
        if not raw:
            i += 1
            continue
        if raw.startswith("&"):
            name = raw[1:].split()[0].upper()
            body = []
            rest = raw[1 + len(name):].strip()
            if rest:
                body.append(rest)
            i += 1
            while i < n:
                l = _strip_comment(lines[i]).strip()
                if l == "/" or l.startswith("/"):
                    break
                if l.endswith("/"):
                    body.append(l[:-1])
                    break
                body.append(l)
                i += 1
            nl: OrderedDict[str, str] = OrderedDict()
            last_key = None
            for piece in _split_assignments(",".join(b for b in body if b)):
                if "=" in piece:
                    k, v = piece.split("=", 1)
                    last_key = k.strip().lower()
                    nl[last_key] = v.strip()
                elif last_key is not None:      # array continuation
                    nl[last_key] += ", " + piece
            for k, v in nl.items():
                if k in INTEGER_KEYS and re.fullmatch(r"[-+]?\d+\.0*", v):
                    nl[k] = str(int(float(v)))
            tpl.namelists[name] = nl
            i += 1
            continue
        head = raw.split()[0].upper()
        if head in CARD_NAMES:
            opts = raw[len(head):].strip().strip("{}()").strip()
            data = []
            i += 1
            while i < n:
                l = _strip_comment(lines[i]).rstrip()
                if l.strip() and l.strip().split()[0].upper() in CARD_NAMES:
                    break
                if l.strip():
                    data.append(l.strip())
                i += 1
            tpl.cards[head] = (opts, data)
            continue
        i += 1
    return tpl


# --------------------------------------------------------------------------- #
# structures
# --------------------------------------------------------------------------- #
def read_structure(path: str | Path, template: PWTemplate | None = None) -> Atoms:
    """Read the structure of a pw.x input with ASE (handles ibrav/celldm/units)
    and attach QE species labels, masses and if_pos flags."""
    path = Path(path)
    tpl = template or parse_pw_input(path)
    atoms = ase_read(str(path), format="espresso-in")
    pos_lines = tpl.cards.get("ATOMIC_POSITIONS", ("", []))[1]
    labels, ifpos = [], []
    for line in pos_lines:
        tok = line.split()
        if len(tok) < 4:
            continue
        labels.append(tok[0])
        flags = [int(x) for x in tok[4:7]] if len(tok) >= 7 else [1, 1, 1]
        ifpos.append(flags)
    if len(labels) != len(atoms):
        raise ValueError(f"{path}: {len(labels)} position lines but ASE read {len(atoms)} atoms")
    attach_qe_arrays(atoms, labels, np.array(ifpos, dtype=int), tpl)
    return atoms


def read_structure_with_template(path: str | Path, template: PWTemplate) -> Atoms:
    """Read a structure written by another tool (e.g. the 'relaxed.out' files
    of the original GPAW/ASE scripts, in espresso-in format) and attach labels,
    masses and if_pos consistent with ``template`` (the project's pw.x input).

    Labels unknown to the template are mapped by chemical symbol.
    """
    path = Path(path)
    own = parse_pw_input(path)
    atoms = ase_read(str(path), format="espresso-in")
    labels, ifpos = [], []
    for line in own.cards.get("ATOMIC_POSITIONS", ("", []))[1]:
        tok = line.split()
        if len(tok) >= 4:
            labels.append(tok[0])
            ifpos.append([int(x) for x in tok[4:7]] if len(tok) >= 7 else [1, 1, 1])
    if len(labels) != len(atoms):
        raise ValueError(f"{path}: cannot match labels to atoms")
    known = [sp.label for sp in template.species]
    by_symbol: dict[str, list[str]] = {}
    for lab in known:
        m = re.match(r"[A-Z][a-z]?", lab.capitalize())
        by_symbol.setdefault(m.group(0) if m else lab, []).append(lab)
    out = []
    for lab, sym in zip(labels, atoms.get_chemical_symbols()):
        if lab in known:
            out.append(lab)
        elif len(by_symbol.get(sym, [])) == 1:
            out.append(by_symbol[sym][0])
        else:
            raise ValueError(f"{path}: cannot map species '{lab}' onto ATOMIC_SPECIES {known}")
    attach_qe_arrays(atoms, out, np.array(ifpos, dtype=int), template)
    return atoms


def attach_qe_arrays(atoms: Atoms, labels, ifpos, tpl: PWTemplate) -> Atoms:
    labels = np.array(labels, dtype="<U16")
    atoms.set_array("qe_labels", labels)
    atoms.set_array("qe_ifpos", np.asarray(ifpos, dtype=int).reshape(len(atoms), 3))
    atoms.set_masses([tpl.mass_of(l) for l in labels])
    return atoms


def scale_to_volume(atoms: Atoms, volume: float) -> Atoms:
    """Isotropic rescaling of cell and positions (fractional coords fixed)."""
    new = atoms.copy()
    s = (volume / atoms.get_volume()) ** (1.0 / 3.0)
    new.set_cell(atoms.cell[:] * s, scale_atoms=True)
    return new


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def _write_namelist(name: str, kv: dict) -> str:
    out = [f"&{name}"]
    for k, v in kv.items():
        out.append(f"   {k} = {v}")
    out.append("/")
    return "\n".join(out) + "\n"


def write_pw_input(
    path: str | Path,
    template: PWTemplate,
    atoms: Atoms,
    calculation: str,
    overrides: dict | None = None,
    kpoints: str | None = None,
    outdir: str | None = None,
) -> None:
    """Write a complete pw.x input for ``atoms`` using ``template`` settings."""
    tpl = template.copy()
    tpl.set("CONTROL", "calculation", calculation)
    tpl.set("CONTROL", "tprnfor", True)
    if calculation in VC_CALCS or calculation == "scf":
        tpl.set("CONTROL", "tstress", True)
    if outdir is not None:
        tpl.set("CONTROL", "outdir", outdir)
    tpl.apply_overrides(overrides)
    tpl.set_kpoints(kpoints)

    sysnl = tpl.namelists.setdefault("SYSTEM", OrderedDict())
    for k in list(sysnl):
        if k in CELL_KEYS:
            sysnl.pop(k)
    species = tpl.species
    new_sys = OrderedDict([("ibrav", "0"), ("nat", str(len(atoms))), ("ntyp", str(len(species)))])
    new_sys.update(sysnl)
    tpl.namelists["SYSTEM"] = new_sys

    labels = atoms.arrays.get("qe_labels")
    if labels is None:
        labels = np.array(atoms.get_chemical_symbols())
    known = {sp.label for sp in species}
    missing = set(labels) - known
    if missing:
        raise ValueError(f"labels {missing} not present in ATOMIC_SPECIES")
    ifpos = atoms.arrays.get("qe_ifpos")

    text = []
    for name in NAMELIST_ORDER:
        if name == "IONS" and calculation not in RELAX_CALCS:
            continue
        if name == "CELL" and calculation not in VC_CALCS:
            continue
        text.append(_write_namelist(name, tpl.namelists.get(name, OrderedDict())).rstrip("\n"))
    for name, kv in tpl.namelists.items():
        if name not in NAMELIST_ORDER and kv:
            text.append(_write_namelist(name, kv).rstrip("\n"))
    text.append("")

    text.append("ATOMIC_SPECIES")
    text.extend(tpl.cards["ATOMIC_SPECIES"][1])
    text.append("")
    kp_opts, kp_data = tpl.cards.get("K_POINTS", ("gamma", []))
    text.append(f"K_POINTS {kp_opts}".rstrip())
    text.extend(kp_data)
    text.append("")
    text.append("CELL_PARAMETERS angstrom")
    for v in atoms.cell[:]:
        text.append(f"  {v[0]:20.14f} {v[1]:20.14f} {v[2]:20.14f}")
    text.append("")
    text.append("ATOMIC_POSITIONS angstrom")
    write_flags = ifpos is not None and (ifpos != 1).any() and calculation in RELAX_CALCS
    for i, (lab, p) in enumerate(zip(labels, atoms.positions)):
        line = f"{lab:<4s} {p[0]:18.12f} {p[1]:18.12f} {p[2]:18.12f}"
        if write_flags:
            line += " " + " ".join(str(int(x)) for x in ifpos[i])
        text.append(line)
    text.append("")
    for name, (opts, data) in tpl.cards.items():
        if name in ("ATOMIC_SPECIES", "K_POINTS", "CELL_PARAMETERS", "ATOMIC_POSITIONS"):
            continue
        text.append(f"{name} {opts}".rstrip())
        text.extend(data)
        text.append("")
    Path(path).write_text("\n".join(text))
