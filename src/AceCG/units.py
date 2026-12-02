"""Physical constants in AceCG's internal LAMMPS ``real`` unit convention."""

# Boltzmann constant in kcal/(mol K) (exact SI k_B * N_A / 4184). This is the
# only definition in AceCG; every beta = 1/(k_B T) derivation imports it.
K_B_KCAL_PER_MOL_K = 0.00198720425864083

__all__ = ["K_B_KCAL_PER_MOL_K"]
