#!/usr/bin/env python3
"""Compare the numpy, JAX and batched-JAX VPP solvers on YD41.

    uv run --extra jax python benchmark/jax_benchmark.py [--skip-numpy] [--cache DIR]

Runs the same polar (7 TWS x 30 TWA, upwind + A2 kite) three ways:
  numpy    : SLSQP with finite-difference Jacobians (reference)
  jax      : SLSQP with the jitted JAX residual and exact Jacobians
  batched  : one vmapped JAX solve per sail set over the whole grid
The batched solver is timed twice: first call (trace + XLA compile + run)
and a second call reusing the compiled function (run only).
"""
import argparse
import time

import numpy as np

from python_vpp.SailMod import Jib, Kite, Main
from python_vpp.VPPMod import VPP
from python_vpp.YachtMod import Keel, Rudder, Yacht

TWS = np.array([4, 6, 8, 10, 12, 16, 20])  # knots
TWA = np.linspace(35, 180, 30)  # degrees


def yd41():
    return Yacht(
        Name="YD41", Lwl=11.90, Vol=6.05, Bwl=3.18, Tc=0.4, WSA=28.20,
        Tmax=2.30, Amax=1.051, Mass=6500, Ff=1.5, Fa=1.5, Boa=4.2, Loa=12.5,
        App=[Keel(Cu=1.00, Cl=0.78, Span=1.90), Rudder(Cu=0.48, Cl=0.22, Span=1.15)],
        Sails=[
            Main("M1", P=16.60, E=5.60, Roach=0.1, BAD=1.0),
            Jib("J1", I=16.20, J=5.10, LPG=5.40, HBI=1.8),
            Kite("A2", area=150.0, vce=9.55),
        ],
    )


def run(**kw):
    vpp = VPP(yd41())
    vpp.set_analysis(TWS, TWA)
    t0 = time.perf_counter()
    vpp.run(**kw)
    return vpp, time.perf_counter() - t0


def batched_split(vpp):
    """Time compile+run vs run-only for each sail set, outside VPP.run."""
    from python_vpp.JaxSolver import make_batched_solver

    tws, twa = np.meshgrid(vpp.tws_range, vpp.twa_range, indexing="ij")
    for n in range(vpp.Nsails):
        sail = vpp.yacht.sails[n + 1]
        mask = (twa < vpp.lim_dn) if sail.up else (twa > vpp.lim_up)
        red = (0.5, 2.0) if sail.up else (sail.min_reef, 1.0)
        phi_max = min(vpp.phi_max, getattr(sail, "max_heel", vpp.phi_max))
        m = int(mask.sum())
        args = (tws[mask], twa[mask], np.full(m, phi_max),
                np.full(m, red[0]), np.full(m, red[1]))
        solve = make_batched_solver(vpp.yacht, n)
        t0 = time.perf_counter()
        solve(*args)[0].block_until_ready()
        t1 = time.perf_counter()
        solve(*args)[0].block_until_ready()
        t2 = time.perf_counter()
        print(f"  sail set {n}: {m:3d} points, first call {t1 - t0:5.2f} s, "
              f"second call {t2 - t1:5.2f} s")


def compare(name, store, ref, ref_name):
    a, b = ref[..., 0] > 0, store[..., 0] > 0
    both = a & b
    dv = store[..., 0] - ref[..., 0]
    print(f"  {name:8s} vs {ref_name}: solved {b.sum()} / {a.sum()}, "
          f"only-ref {(a & ~b).sum()}, only-{name} {(b & ~a).sum()}, "
          f"dvb kts: mean|.| {np.abs(dv[both]).mean():.4f}, "
          f"worst under {-dv[both].min():.4f}, max over {dv[both].max():.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skip-numpy", action="store_true",
                   help="skip the slow numpy reference (~30 s)")
    p.add_argument("--cache", metavar="DIR",
                   help="enable JAX's persistent compilation cache in DIR")
    args = p.parse_args()

    import jax
    if args.cache:
        jax.config.update("jax_compilation_cache_dir", args.cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    print(f"YD41, {TWS.size} TWS x {TWA.size} TWA, jax {jax.__version__}")
    runs = {}
    if not args.skip_numpy:
        runs["numpy"] = run(backend="numpy")
    runs["jax"] = run(backend="jax")
    runs["batched"] = run(method="batched")
    for name, (_, t) in runs.items():
        print(f"  {name:8s} run(): {t:6.2f} s")

    print("batched solver, compile vs run:")
    batched_split(runs["batched"][0])

    ref_name = "numpy" if "numpy" in runs else "jax"
    print("accuracy:")
    for name in ("jax", "batched"):
        if name != ref_name:
            compare(name, runs[name][0].store, runs[ref_name][0].store, ref_name)


if __name__ == "__main__":
    main()
