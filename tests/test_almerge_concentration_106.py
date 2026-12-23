"""
ALMERGE expects concentration-normalized input; AlmergeExecutor gets frames as measured (molass-legacy#106).
"""
import os

import numpy as np
import pytest

import molass_legacy.KekLib        # these two put the folders of the bare imports in ATSAS/Almerge.py on sys.path
import molass_legacy.AutorgKek
from molass_legacy.ATSAS import Almerge

Q = np.linspace(0.0075, 0.4, 750)


def profile():
    x = 42.6 * Q
    return (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2 + 1e-4


def write_frames(folder, concentrations, beta):
    files = []
    for k, c in enumerate(concentrations):
        y = c * profile() * (1 + c * beta)       # as measured: proportional to c
        path = str(folder / ("frame%d.dat" % k))
        np.savetxt(path, np.c_[Q, y, 0.001 * y])
        files.append(path)
    return files


def test_almerge_gets_divided_frames_and_returns_the_scale_of_the_highest_concentration(tmp_path, monkeypatch):
    c_vector = np.array([0.0, 2.0, 4.0])
    files = write_frames(tmp_path, c_vector, 0.0 * Q)
    given = []

    def fake_almerge(cmd, shell=False):
        inputs = [a for a in cmd[1:cmd.index('-z')] if a.endswith('.dat')]
        given.extend(np.loadtxt(p) for p in inputs)
        with open(cmd[-1], 'w') as fh:
            fh.write('Parent(s): %s\n' % ' '.join(inputs))
            np.savetxt(fh, given[-1])
        return '', ''

    monkeypatch.setattr(Almerge, 'exec_subprocess', fake_almerge)
    executor = Almerge.AlmergeExecutor()
    executor.exe_path = 'almerge.exe'
    out_file = str(tmp_path / 'out.dat')
    result = executor.execute(c_vector, files, [0, 1, 2], out_file)

    assert len(given) == 2                       # the frame with c = 0 is left out
    for data in given:
        assert np.allclose(data[:, 1], profile(), rtol=1e-5)
    assert np.allclose(result.exz_array[:, 1], 4.0 * profile(), rtol=1e-5)
    with open(out_file) as fh:
        assert fh.readline().split()[1:] == files[1:]


@pytest.mark.skipif(Almerge.AlmergeExecutor().exe_path is None, reason="ATSAS is not installed")
def test_almerge_removes_the_interparticle_term(tmp_path):
    c_vector = np.array([5.0, 10.0])
    beta = -0.03 * np.exp(-(Q / 0.012) ** 2)
    files = write_frames(tmp_path, c_vector, beta)
    result = Almerge.AlmergeExecutor().execute(c_vector, files, [0, 1], str(tmp_path / 'out.dat'))

    q, y = result.exz_array[:, 0], result.exz_array[:, 1]
    ratio = y / (10.0 * np.interp(q, Q, profile()))
    ratio /= np.median(ratio[(q >= 0.04) & (q <= 0.07)])
    # about 0.93 when the frames are not divided by c
    assert abs(np.median(ratio[q < 0.009]) - 1) < 0.03
    assert np.median((y / np.interp(q, Q, profile()))[(q >= 0.04) & (q <= 0.07)]) == pytest.approx(10.0, rel=0.02)
