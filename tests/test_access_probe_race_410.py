"""The writability probe of the settings folder must survive parallel processes that share it (molass-library#410):
runs of one script share ~/.KekTools/<script name>, and a fixed probe name failed some of them at start-up with a bare AssertionError."""
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from molass_legacy.KekLib.PersistentPy import make_py_file_path
from molass_legacy.KekLib.PersistentInfo import make_pickle_file_path


def test_the_probe_leaves_nothing_behind_and_reports_a_missing_folder(tmp_path):
    from molass_legacy.KekLib.BasicUtils import check_folder_writable
    check_folder_writable(str(tmp_path))
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(OSError):
        check_folder_writable(str(tmp_path / "does-not-exist"))


@pytest.mark.parametrize("make_path", [make_py_file_path, make_pickle_file_path])
def test_parallel_callers_of_one_folder_do_not_collide(tmp_path, monkeypatch, make_path):
    monkeypatch.setenv("MOLASS_SETTINGS_NAME", "shared_by_all_workers")
    n = 16
    barrier = Barrier(n)

    def worker(_):
        barrier.wait()                                  # start together, as the workers of a batch do
        for i in range(60):
            make_path(str(tmp_path), "settings_%d" % (i % 3))
        return True

    with ThreadPoolExecutor(n) as ex:
        assert all(ex.map(worker, range(n)))
    assert not [p for p in os.listdir(tmp_path / "shared_by_all_workers") if p.startswith("access_test")]
