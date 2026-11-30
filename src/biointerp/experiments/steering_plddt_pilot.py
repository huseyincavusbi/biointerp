"""Entry point for the pLDDT steering pilot design.

The pilot reuses the steering-matrix implementation. This module exists so the
config name maps to a module under the repository's experiment naming
convention.
"""

from biointerp.experiments.steering_matrix import main, parse_args

__all__ = ["main", "parse_args"]

if __name__ == "__main__":
    main()
