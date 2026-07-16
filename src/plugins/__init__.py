"""Every plugin the pipeline knows about, imported so it registers itself.

Importing this module populates the registries in `core.registry`. Discovery is
explicit, so a missing plugin is an ImportError at load.
"""

from __future__ import annotations

from plugins.datasets import miplib2017, toy_synthetic
from plugins.features import mip_hutter, toy_features
from plugins.solvers import cplex, gurobi, toy_solver
from plugins.tasks import runtime_aft
