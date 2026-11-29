"""Entry point for ``python -m DRP_Fitness_Functions.gpdrp``: a setup check.

Prints every path this package resolved on the local machine and whether it is
usable, then exits non-zero if anything a search needs is missing.
"""

import sys

from .config import doctor

if __name__ == '__main__':
    sys.exit(doctor())
