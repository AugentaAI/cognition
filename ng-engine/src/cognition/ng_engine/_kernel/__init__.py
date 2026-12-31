"""Self-contained mathematical kernel for the spectral memory engine.

  models      — Observation / Cluster dataclasses (vendored clustering scratch types)
  activation  — ISO-8601 timestamp parsing (parse_timestamp)
  srit        — Subspace-Residual Informativeness Test (srit_test)
  knn         — exact symmetric bucket top-k by inner product (topk_symmetric)
  weights     — cosine-kNN semantic bond weights (built on knn)
  laplacian   — normalized graph Laplacian
  spectral    — smallest-eigenpair spectral embedding of L_sym
  eigcount    — one interior eigenvalue by Chebyshev eigenvalue counting (the retention probe's lambda_m)
  membrane_topology — low-permeability metastable regions (the membrane extraction kernel)

Import submodules directly (e.g. ``from ._kernel import weights``); this package
intentionally does not eagerly import them, so heavy deps load only where actually
used.
"""
