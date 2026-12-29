"""Synthetic reference car shared by benchmark and creator workflows."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReferenceVehicle:
    """Controlled point-mass fixture. Constant power, no aerodynamic load or hybrid."""

    mu_lat0: float = 1.0
    k_load: float = 0.0
    mu_drv0: float = 1.0
    mu_brk0: float = 1.0
    q_aero: float = 0.0
    wheelbase_k: float = 0.0
    eta_trans: float = 1.0
    eta_brake: float = 1.0
    deploy_limit_j: float = 0.0

    def aero_coefficients(self, setup, *, front_open, rear_open):
        return 0.0, 0.0

    def ice_cut_cell(self):
        return -1, None, None, None

    def max_mechanical_brake_force_n(self):
        return 20000.0

    def drive(self, **kwargs):
        return np.full(1401, 200000.0)
