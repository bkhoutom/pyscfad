"""Native SCF density checkpoints shared by single- and two-stage solves."""
import numpy as np
from pyscf import lib


class NativeSCFCheckpoint:
    """Wrap native SCF without changing its equations or building extra J/K."""
    _keys = {'_scf_stage_checkpoint'}

    def _saved_density(self, stage, source):
        checkpoint = getattr(self, '_scf_stage_checkpoint', None)
        saved = None if checkpoint is None else checkpoint.load_record(stage)
        if saved is None:
            return None
        dm = np.asarray(saved.scalars['density'])
        if (saved.scalars.get('schema') != 1 or dm.shape != (self.mol.nao, self.mol.nao)
                or dm.dtype.kind != 'f' or not np.isfinite(dm).all()
                or not np.allclose(dm, dm.T, atol=1e-12, rtol=0)):
            from pyscfad.tools._response_checkpoint import corruption_error
            raise corruption_error(checkpoint, f'invalid saved {source} SCF density')
        lib.logger.info(self, 'Restored %s SCF density; continuing with fresh DIIS', source)
        return dm

    def _checkpointed_scf(self, dm, *, fresh_diis=True, **kwargs):
        diis = self.diis
        callback, post_kernel = self.callback, self.post_kernel
        checkpoint = getattr(self, '_scf_stage_checkpoint', None)

        def save_density(envs, *, final=False):
            density = np.asarray(envs['dm'])
            if not np.isfinite(density).all() or not np.isfinite(envs['e_tot']):
                raise RuntimeError('refusing to checkpoint nonfinite SCF state')
            # Keep the existing stage name so earlier fine-grid checkpoints
            # remain usable. It now also represents single-stage iterations.
            checkpoint.save_record('scf-fine-iterate', scalars=dict(
                schema=1, density=density, cycle=int(envs['cycle']) + 1,
                energy=float(envs['e_tot']), final=final))

        def checkpoint_iteration(envs):
            save_density(envs)
            if callable(callback):
                callback(envs)

        def checkpoint_final(envs):
            # The extra convergence-check cycle has no iteration callback.
            save_density(envs, final=True)
            post_kernel(envs)

        try:
            if fresh_diis:
                self.diis = bool(diis)
            if checkpoint is not None:
                self.callback = checkpoint_iteration
                self.post_kernel = checkpoint_final
            return super().scf(dm0=dm, **kwargs)
        finally:
            self.diis = diis
            self.callback, self.post_kernel = callback, post_kernel

    def scf(self, dm0=None, **kwargs):
        if getattr(self, '_scf_stage_checkpoint', None) is None or self.max_cycle <= 0:
            return super().scf(dm0=dm0, **kwargs)
        saved = self._saved_density('scf-fine-iterate', 'single-stage')
        return self._checkpointed_scf(dm0 if saved is None else saved,
                                      fresh_diis=saved is not None, **kwargs)
