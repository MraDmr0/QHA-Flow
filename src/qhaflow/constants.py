"""Physical constants (QE 7.x / CODATA 2018 values, so that QE outputs are
converted exactly as pw.x itself would)."""

RY_EV = 13.605693122990          # 1 Ry in eV
BOHR_ANG = 0.529177210903        # 1 bohr in Angstrom
RY_BOHR_TO_EV_ANG = RY_EV / BOHR_ANG          # force conversion
EV_ANG2_TO_RY_BOHR2 = BOHR_ANG**2 / RY_EV     # force-constant conversion

HBAR = 1.054571817e-34           # J s
KB = 1.380649e-23                # J / K
EV = 1.602176634e-19             # J
AMU = 1.66053906660e-27          # kg
ANG = 1.0e-10                    # m
AMU_TO_ME = 1822.888486209       # amu -> electron masses
THZ_TO_CM = 33.3564095198        # THz -> cm^-1
