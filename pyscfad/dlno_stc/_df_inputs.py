"""Select direct, batched LIS, or resident half-transformed integrals."""
import os


DEFAULT_CC_CACHE_MODE = 'batched'


def cache_mode(*, default=DEFAULT_CC_CACHE_MODE):
    mode = os.environ.get('PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE', default).lower()
    if mode not in ('direct', 'batched', 'half'):
        raise ValueError('PYSCFAD_LNO_SHARED_LOCAL_DF_CACHE_MODE must be direct, batched or half')
    return mode


def configure_cache(scope, *, default=DEFAULT_CC_CACHE_MODE):
    """Choose the forward cache, preserving explicit user configuration."""
    mode = cache_mode(default=default)
    scope.receipt['cache_mode'] = mode
    if mode == 'half':
        from pyscfad.lno._df_half import HalfTransformedDFCache
        scope.half = HalfTransformedDFCache(scope)
