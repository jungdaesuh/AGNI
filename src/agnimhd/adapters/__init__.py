"""Adapters from equilibrium codes to :class:`agnimhd.EquilibriumData`.

The DESC adapters and the VMEC HDF5 reader import their optional
dependencies only when needed.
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
