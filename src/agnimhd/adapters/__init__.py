"""Adapters from equilibrium codes to :class:`agnimhd.EquilibriumData`.

Optional equilibrium packages are imported lazily or guarded at module scope,
so :mod:`agnimhd.adapters` remains importable without them: DESC is required
only by the DESC adapters, and optional netCDF4/h5py readers are guarded in
the VMEC adapter.
"""

from .desc import from_desc
from .eqdsk import desc_from_eqdsk
from .vmec import from_vmec, load_vmec_wout, vmec_diagnostics

__all__ = [
    "desc_from_eqdsk",
    "from_desc",
    "from_vmec",
    "load_vmec_wout",
    "vmec_diagnostics",
]
