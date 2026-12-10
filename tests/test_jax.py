import numpy as np
import pytest

pytest.importorskip("jax")

from python_vpp.AeroMod import AeroMod  # noqa: E402
from python_vpp.HydroMod import HydroMod  # noqa: E402
from python_vpp.JaxMod import make_equilibrium  # noqa: E402
from python_vpp.VPPMod import VPP, _equilibrium  # noqa: E402
from tests.test_utils import return_YD41_particulars  # noqa: E402


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("waves", [False, True])
def test_jax_residual_matches_numpy(n, waves):
    yacht = return_YD41_particulars()
    if waves:
        yacht.Hs, yacht.Ts, yacht.roughness = 1.5, 6.0, 50e-6
    aero, hydro = AeroMod(yacht), HydroMod(yacht)
    aero.sails[1] = yacht.sails[n + 1]
    aero.up = yacht.sails[n + 1].up
    fun, jac = make_equilibrium(yacht, n)

    rng = np.random.default_rng(1)
    for _ in range(50):
        x = np.array([rng.uniform(0, 8), rng.uniform(0, 40), rng.uniform(-2, 6),
                      rng.uniform(0.53, 1), rng.uniform(0.5, 2)])
        tws, twa = rng.uniform(2, 18), rng.uniform(20, 180)
        np.testing.assert_allclose(fun(x, tws, twa), _equilibrium(x, aero, hydro, tws, twa),
                                   rtol=1e-10, atol=1e-12)
        # central differences on the numpy model
        J = np.empty((3, 5))
        for k in range(5):
            e = np.zeros(5)
            e[k] = 1e-6
            J[:, k] = (_equilibrium(x + e, aero, hydro, tws, twa)
                       - _equilibrium(x - e, aero, hydro, tws, twa)) / 2e-6
        np.testing.assert_allclose(jac(x, tws, twa), J, rtol=1e-5, atol=1e-6)


def test_jax_backend_runs():
    vpp = VPP(return_YD41_particulars())
    vpp.set_analysis(np.array([6.0, 12.0]), np.linspace(40.0, 170.0, 5))
    vpp.run(backend="jax")
    assert (vpp.store[..., 0] > 0).sum() > 0


def test_unknown_backend_raises():
    vpp = VPP(return_YD41_particulars())
    vpp.set_analysis(np.array([6.0]), np.array([90.0]))
    with pytest.raises(ValueError, match="backend"):
        vpp.run(backend="torch")


def test_batched_matches_sequential():
    """The batched solver finds the same equilibria as SLSQP, or faster ones,
    and every one satisfies the numpy model within tolerance and bounds."""
    from python_vpp.UtilsMod import KNOTS_TO_MPS
    from python_vpp.VPPMod import FLAT_MIN, RESID_TOL

    tws, twa = np.array([5.0, 12.0, 20.0]), np.linspace(40.0, 170.0, 6)
    res = {}
    for method, backend in [("sequential", "jax"), ("batched", "numpy")]:
        vpp = VPP(return_YD41_particulars())
        vpp.set_analysis(tws, twa)
        vpp.run(method=method, backend=backend)
        res[method] = vpp
    a, b = res["sequential"].store, res["batched"].store
    np.testing.assert_array_equal(a[..., 0] > 0, b[..., 0] > 0)
    solved = a[..., 0] > 0
    assert (b[..., 0][solved] - a[..., 0][solved]).min() > -0.01  # knots

    vpp = res["batched"]
    for n in range(vpp.Nsails):
        sail = vpp.yacht.sails[n + 1]
        aero, hydro = AeroMod(vpp.yacht), HydroMod(vpp.yacht)
        aero.sails[1], aero.up = sail, sail.up
        phi_max = min(vpp.phi_max, getattr(sail, "max_heel", vpp.phi_max))
        red = (0.5, 2.0) if sail.up else (sail.min_reef, 1.0)
        for i, t in enumerate(vpp.tws_range):
            for j, w in enumerate(vpp.twa_range):
                x = vpp.store[i, j, n].copy()
                if x[0] == 0:
                    continue
                x[0] *= KNOTS_TO_MPS
                assert np.abs(_equilibrium(x, aero, hydro, t, w)).max() < RESID_TOL
                assert 0.0 <= x[1] <= phi_max + 1e-9 and -2.0 <= x[2] <= 6.0
                assert FLAT_MIN - 1e-9 <= x[3] <= 1.0 + 1e-9
                assert red[0] - 1e-9 <= x[4] <= red[1] + 1e-9
