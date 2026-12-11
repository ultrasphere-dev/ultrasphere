from typing import Literal

import array_api_extra as xpx
import array_api_random as xpr
import numpy as np
import pytest
from array_api._2024_12 import ArrayNamespaceFull
from scipy.special import hankel1, hankel2, jv, jvp, spherical_jn, spherical_yn, yv, yvp

from ultrasphere.special._bessel import shn1, shn2, sjv, syv


@pytest.mark.parametrize("derivative", [True, False])
@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("type", ["j", "y", "h1", "h2"])
def test_sjyn(
    d: Literal[2, 3],
    type: Literal["j", "y", "h1", "h2"],
    derivative: bool,
    xp: ArrayNamespaceFull,
) -> None:
    stream = xpr.RngStream(0)
    n_xp = xpr.integers(stream(), (10, 10), low=0, high=5, xp=xp, device=None, dtype=xp.int64)
    z_xp = xpr.uniform(stream(), (10, 10), low=0.1, high=1.0, xp=xp, device=None, dtype=xp.float64)
    n = np.asarray(n_xp)
    z = np.asarray(z_xp)
    if type == "j":
        if d == 2:
            expected = np.sqrt(np.pi / 2) * (jvp(n, z) if derivative else jv(n, z))
        elif d == 3:
            expected = spherical_jn(n, z, derivative=derivative)
        else:
            raise ValueError("d must be 2 or 3")
        expected = xp.asarray(expected)
        actual = sjv(n_xp, xp.asarray(d), z_xp, derivative=derivative)
    elif type == "y":
        if d == 2:
            expected = np.sqrt(np.pi / 2) * (yvp(n, z) if derivative else yv(n, z))
        elif d == 3:
            expected = spherical_yn(n, z, derivative=derivative)
        else:
            raise ValueError("d must be 2 or 3")
        expected = xp.asarray(expected)
        actual = syv(n_xp, xp.asarray(d), z_xp, derivative=derivative)
    elif type == "h1":
        if d == 2:
            expected = np.sqrt(np.pi / 2) * (
                jvp(n, z) + 1j * yvp(n, z) if derivative else hankel1(n, z)
            )
        elif d == 3:
            expected = spherical_jn(n, z, derivative=derivative) + 1j * spherical_yn(
                n, z, derivative=derivative
            )
        expected = xp.asarray(expected)
        actual = shn1(n_xp, xp.asarray(d), z_xp, derivative=derivative)
    elif type == "h2":
        if d == 2:
            expected = np.sqrt(np.pi / 2) * (
                jvp(n, z) - 1j * yvp(n, z) if derivative else hankel2(n, z)
            )
        elif d == 3:
            expected = spherical_jn(n, z, derivative=derivative) - 1j * spherical_yn(
                n, z, derivative=derivative
            )
        expected = xp.asarray(expected)
        actual = shn2(n_xp, xp.asarray(d), z_xp, derivative=derivative)
    else:
        raise ValueError("type must be 'j' or 'y'")
    assert xp.all(xpx.isclose(actual, expected, rtol=1e-6, atol=1e-6))
