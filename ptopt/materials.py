"""Material models: constant index or tabulated n,k (wavelength in nm)."""
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

MATERIALS_DIR = Path(__file__).resolve().parent.parent / "materials"


class TabulatedMaterial:
    def __init__(self, path):
        self.path = Path(path)
        data = np.loadtxt(path)
        self.lam, self.n, self.k = data[:, 0], data[:, 1], data[:, 2]
        self._n = interp1d(self.lam, self.n, kind="cubic")
        self._k = interp1d(self.lam, self.k, kind="cubic")

    def nk(self, lam_nm):
        # no silent extrapolation (same rule as the refractiveindex.info pages in ptopt/rii.py)
        lam = float(lam_nm)
        if lam < self.lam[0] - 1e-6 or lam > self.lam[-1] + 1e-6:
            raise ValueError(f"[materials] {self.path.name}: {lam:.1f} nm is outside the data range "
                             f"{self.lam[0]:.1f}-{self.lam[-1]:.1f} nm. Use a refractiveindex.info page "
                             f"({{\"material\": \"rii:<shelf>/<book>/<page>\"}}) or a new table that covers it.")
        return complex(self._n(lam) + 1j * self._k(lam))


_RII = {}


def refractive_index(spec, lam_nm):
    """spec: {"n": 1.46} | {"n": 3.5, "k": 0.01} | {"material": "aSiH"} (file materials/aSiH.txt)
    | {"material": "rii:main/Si/nk/Schinke"} (refractiveindex.info database, see ptopt/rii.py)."""
    if "material" in spec and str(spec["material"]).startswith("rii:"):
        page = spec["material"][4:]
        if page not in _RII:
            from .rii import RIIMaterial
            _RII[page] = RIIMaterial(page)
        return _RII[page].nk(lam_nm)
    if "material" in spec:
        path = Path(spec["material"])
        if not path.suffix:
            path = MATERIALS_DIR / f"{spec['material']}.txt"
        return TabulatedMaterial(path).nk(lam_nm)
    return complex(spec.get("n", 1.0), spec.get("k", 0.0))


def permittivity(spec, lam_nm):
    return refractive_index(spec, lam_nm) ** 2
