"""synthpop: cheap empirical population synthesis of DES griz photometry.

Models the conditional density p(y | c), with y = (m_i, g−r, r−i, i−z) and
c = (z, u′), learned from DES Y6 Gold. See CLAUDE.md for the design.
"""

__version__ = "0.1.0"
