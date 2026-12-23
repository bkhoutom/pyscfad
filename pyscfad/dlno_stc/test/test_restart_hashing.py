"""Checkpoint hashing keeps the existing byte format and corruption checks."""
import hashlib
import json

import h5py
import numpy as np
import pytest

from pyscfad.dlno_stc import _restart as storage


@pytest.mark.parametrize('array', [
    np.asarray(1.25),
    np.empty((0, 3)),
    np.arange(24.).reshape(4, 6)[:, ::2],
    np.asfortranarray(np.arange(12.).reshape(3, 4)),
    np.arange(6, dtype='>f8'),
    np.array([1+2j, 3-4j]),
])
def test_array_digest_preserves_existing_format(array):
    canonical = storage._as_c_array(array)
    digest = hashlib.sha256()
    digest.update(canonical.dtype.str.encode('ascii'))
    digest.update(json.dumps(list(canonical.shape), separators=(',', ':')).encode('ascii'))
    digest.update(canonical.tobytes(order='C'))
    assert storage._array_digest(array) == digest.hexdigest()


def test_written_array_hashed_once_and_corruption_detected(tmp_path, monkeypatch):
    array = np.arange(24.).reshape(4, 6)[:, ::2]
    calls = []
    original = storage._array_digest

    def record(value):
        calls.append(value.shape)
        return original(value)

    monkeypatch.setattr(storage, '_array_digest', record)
    with h5py.File(tmp_path/'record.h5', 'w') as handle:
        node = storage._encode_value(array, storage._DatasetWriter(handle))
        assert calls == [array.shape]
        reader = storage._DatasetReader(handle)
        np.testing.assert_array_equal(storage._decode_value(node, reader), array)
        handle['arrays'][node['dataset']][0, 0] = -1
        with pytest.raises(storage.RestartCorruptionError):
            storage._decode_value(node, reader)
