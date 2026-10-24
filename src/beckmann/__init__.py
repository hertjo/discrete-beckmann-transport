"""Discrete Beckmann transport on products of simplices.

Modules
  fields     exact autonomous fields on products of simplices
  posterior  exact block posteriors, the commitment threshold and the commitment time t*
  schedules  the schedule rule a* and the window packing of power schedules
  language   synthetic hierarchical language with known likelihood
  model      the transformer transport map
  training   losses and the training loop (torch)
  sampling   coarse-to-fine refinement samplers (torch)

The torch-based modules are not imported here, so the exact computations run without torch.
"""

__version__ = "1.0.0"
