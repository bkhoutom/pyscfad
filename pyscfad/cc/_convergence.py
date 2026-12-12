"""Opt-in convergence checks for calculations that require accurate gradients."""

from contextlib import contextmanager
from contextvars import ContextVar


_STRICT = ContextVar('pyscfad_cc_strict_convergence', default=False)


@contextmanager
def strict_convergence():
    """Raise on DF-CCSD convergence failure in solves and callbacks staged here."""
    token = _STRICT.set(True)
    try:
        yield
    finally:
        _STRICT.reset(token)


def convergence_required():
    return _STRICT.get()
