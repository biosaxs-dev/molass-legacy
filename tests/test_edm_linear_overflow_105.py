"""edm_func in the linear (b = 0) branch must not overflow before the injection reaches the outlet (molass-legacy#105),
and must give the same values as before."""
import warnings

import numpy as np

from molass_legacy.SecTheory.Edm import edm_func

PARAMS = (0.855, 5.471, 0.0, 0.803, 0.418, 3.867)       # u, a, b, e, Dz, c_inj of a pinned-tailing EDM component


def _reference(t, u, a, b, e, Dz, c_inj, t_inj=1.0, L=30, z=30):
    """The linear branch as it was written before the mask (values only; its overflow is silenced here)."""
    F = (1 - e)/e
    R = 1 + a*F
    RPe = R*L*u/Dz
    tau = u*t/L
    xi = z/L - tau/R
    with np.errstate(all='ignore'):
        y = c_inj * (u*t_inj/L) * np.exp(-xi**2 * RPe / (4*tau)) / (2*np.sqrt(np.pi*tau/RPe))
    y[np.isnan(y)] = 0
    return y


def test_no_overflow_warning_before_the_injection_reaches_the_outlet():
    t = np.arange(-60.0, 300.0)                         # negative times: the shift x - t0 of the fitted curves
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # any RuntimeWarning fails the test
        y = edm_func(t, *PARAMS)
    assert np.all(np.isfinite(y)) and np.all(y[t <= 0] == 0)


def test_values_are_those_of_the_formula_without_the_mask():
    t = np.arange(-60.0, 400.0, 0.5)
    for params in (PARAMS, (0.3, 0.2, 0.0, 0.5, 0.05, 1.0), (1.2, 2.0, 1e-12, 0.4, 0.02, 0.5)):
        np.testing.assert_allclose(edm_func(t, *params), _reference(t, *params), rtol=1e-12, atol=0)
    assert edm_func(t, *PARAMS).max() > 0


def test_a_scalar_time_is_still_accepted_as_an_array_of_one():
    y = edm_func(np.array([100.0]), *PARAMS)
    assert y.shape == (1,) and y[0] > 0
