#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batched JAX solver for the VPP (prototype).

Solves every (TWS, TWA) point of one sail set at once, in place of one SLSQP
call per point. Same problem as VPPMod._solve_point: maximise vb over
x = [vb, phi, leeway, flat, red] subject to force/moment equilibrium, with
phi <= phi_max and the same bounds. Split as

* inner: for fixed controls c = (flat, red), solve the 3 equilibrium
  equations for y = (vb, phi, leeway) with a damped Newton iteration;
* outer: maximise vb over the (flat, red) box. A pattern search (a grid of
  controls around the best feasible point, shrunk every round) finds the
  basin, then a trust-region sequential LP polishes it with the exact
  sensitivities d(vb, phi)/d(flat, red) from the implicit function theorem.
  The optimum often sits on the heel limit and a control bound at once,
  which the grid alone only approaches slowly.

Both levels are vmapped over the points and the control grid, so a whole
sail set is one compiled call.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .JaxMod import make_residual

# same as VPPMod (not imported, to keep VPPMod free of a jax import)
RESID_TOL = 1e-4
FLAT_MIN = 0.53
LEEWAY_BOUNDS = (-2.0, 6.0)
# largest Newton step on (vb [m/s], phi [deg], leeway [deg])
MAX_STEP = np.array([1.0, 5.0, 1.0])
# the heel-limit correction aims this far inside phi_max (deg)
PHI_MARGIN = 1e-4


def make_batched_solver(yacht, n, grid=5, rounds=8, shrink=0.6, polish=20, newton_iters=30):
    """Build ``solve(tws, twa, phi_max, red_lo, red_hi) -> (x, ok)`` for the
    main + yacht.sails[n + 1] set, jitted and vmapped over 1-D arrays of
    points (tws in m/s, twa in degrees). x is (N, 5) as VPPMod (vb in m/s),
    ok marks the points with an equilibrium.

    grid is the number of controls per direction of the search grid, rounds
    the number of search rounds after the first, shrink the factor on the
    grid size each round, and polish the number of trust-region steps."""
    residual = make_residual(yacht, n)
    y_lo = jnp.array([1e-3, 0.0, LEEWAY_BOUNDS[0]])
    y_hi = jnp.array([jnp.inf, 90.0, LEEWAY_BOUNDS[1]])
    max_step = jnp.asarray(MAX_STEP)

    def F(y, c, tws, twa):
        r = residual(jnp.concatenate([y, c]), tws, twa)
        return r, r

    # one pass gives the residual and its Jacobian in y
    JF = jax.jacfwd(F, has_aux=True)

    def newton(y0, c, tws, twa):
        """Damped Newton on F(., c) = 0 from y0; returns (y, converged)."""

        def step(state):
            k, y, _ = state
            J, r = JF(y, c, tws, twa)
            dy = jnp.linalg.solve(J, -r)
            dy = jnp.where(jnp.all(jnp.isfinite(dy)), dy, 0.0)
            # limit the step, keeping its direction
            s = jnp.minimum(1.0, jnp.min(max_step / jnp.maximum(jnp.abs(dy), 1e-12)))
            y_new = jnp.clip(y + s * dy, y_lo, y_hi)
            # the residual is that of y, so keep y once it has converged
            done = jnp.max(jnp.abs(r)) < 1e-2 * RESID_TOL
            return k + 1, jnp.where(done, y, y_new), r

        def cond(state):
            k, _, r = state
            return (k < newton_iters) & ~(jnp.max(jnp.abs(r)) < 1e-2 * RESID_TOL)

        _, y, r = jax.lax.while_loop(cond, step, (0, y0, jnp.full(3, jnp.inf)))
        # r is the residual of the returned y unless the iteration ran out;
        # then y moved once more, accept the (slightly stale) test either way
        ok = jnp.all(jnp.isfinite(r)) & (jnp.max(jnp.abs(r)) < RESID_TOL)
        return y, ok

    # unit grid of offsets in [-1, 1]^2
    u = np.linspace(-1.0, 1.0, grid)
    unit = jnp.asarray(np.stack(np.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2))
    newton_grid = jax.vmap(newton, in_axes=(0, 0, None, None))

    def pick(ys, oks, cs, phi_max, best_x, best_vb):
        """Keep the fastest feasible grid point if it beats the best so far."""
        vb = jnp.where(oks & (ys[:, 1] <= phi_max), ys[:, 0], -jnp.inf)
        i = jnp.argmax(vb)
        better = vb[i] > best_vb
        best_x = jnp.where(better, jnp.concatenate([ys[i], cs[i]]), best_x)
        return best_x, jnp.maximum(best_vb, vb[i])

    def solve_point(tws, twa, phi_max, red_lo, red_hi):
        c_lo = jnp.array([FLAT_MIN, red_lo])
        c_hi = jnp.array([1.0, red_hi])
        half = 0.5 * (c_hi - c_lo)

        # first round: the whole box, from a few generic starts
        starts = jnp.array([[0.6 * tws, 10.0, 3.0], [3.5, 20.0, 3.0], [0.4 * tws, 5.0, 3.0]])
        cs = c_lo + half * (unit + 1.0)
        ys, oks = jax.vmap(lambda y0: newton_grid(
            jnp.broadcast_to(y0, cs.shape[:1] + (3,)), cs, tws, twa))(starts)
        best_x, best_vb = pick(ys.reshape(-1, 3), oks.reshape(-1),
                               jnp.tile(cs, (starts.shape[0], 1)), phi_max,
                               jnp.zeros(5), -jnp.inf)

        # then a shrinking grid around the best point, warm-started from it
        def round_(carry, _):
            half, best_x, best_vb = carry
            half = half * shrink
            cs = jnp.clip(best_x[3:] + half * unit, c_lo, c_hi)
            y0 = jnp.where(jnp.isfinite(best_vb), best_x[:3], starts[0])
            ys, oks = newton_grid(jnp.broadcast_to(y0, cs.shape[:1] + (3,)), cs, tws, twa)
            best_x, best_vb = pick(ys, oks, cs, phi_max, best_x, best_vb)
            return (half, best_x, best_vb), None

        (half, best_x, best_vb), _ = jax.lax.scan(round_, (half, best_x, best_vb), None, rounds)
        found = jnp.isfinite(best_vb)

        # trust-region sequential LP on the controls
        def tr_step(carry, _):
            x, rad = carry
            y, c = x[:3], x[3:]
            J = jax.jacfwd(lambda x: F(x[:3], x[3:], tws, twa)[0])(x)
            S = -jnp.linalg.solve(J[:, :3], J[:, 3:])  # dy/dc, (3, 2)
            S = jnp.where(jnp.all(jnp.isfinite(S)), S, 0.0)
            d = _lp2(S[0], S[1], phi_max - y[1],
                     jnp.maximum(c_lo - c, -rad), jnp.minimum(c_hi - c, rad))
            c_new = c + d
            y_new, ok = newton(jnp.clip(y + S @ d, y_lo, y_hi), c_new, tws, twa)
            # second-order correction: a step along a curved heel limit ends
            # up slightly over it, so pull the controls back along grad(phi),
            # aiming just inside the limit as the correction is first order
            h = S[1]
            over = y_new[1] - (phi_max - PHI_MARGIN)
            dc = -jnp.maximum(over, 0.0) * h / jnp.maximum(h @ h, 1e-12)
            c_new = jnp.clip(c_new + dc, c_lo, c_hi)
            y_new, ok2 = newton(jnp.clip(y_new + S @ dc, y_lo, y_hi), c_new, tws, twa)
            ok = ok & ok2
            accept = ok & (y_new[1] <= phi_max) & (y_new[0] > y[0])
            x = jnp.where(accept, jnp.concatenate([y_new, c_new]), x)
            rad = jnp.where(accept, jnp.minimum(2.0 * rad, c_hi - c_lo), 0.5 * rad)
            return (x, rad), None

        (best_x, _), _ = jax.lax.scan(tr_step, (best_x, 2.0 * half), None, polish)
        return best_x, found

    return jax.jit(jax.vmap(solve_point))


def _lp2(g, a, b, lo, hi):
    """Solve the 2-D LP max g.d s.t. a.d <= b, lo <= d <= hi, by enumerating
    the vertices: the box corners and the crossings of a.d = b with the box
    edges. Assumes b >= 0 (d = 0 feasible), so a feasible vertex exists."""
    corners = jnp.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])
    cross = []
    for i in range(2):  # edges with d_i fixed, solve for the other component
        j = 1 - i
        for v in (lo[i], hi[i]):
            dj = (b - a[i] * v) / jnp.where(a[j] != 0, a[j], 1.0)
            pt = jnp.zeros(2).at[i].set(v).at[j].set(dj)
            cross.append(jnp.where(a[j] != 0, pt, jnp.zeros(2)))
    cand = jnp.concatenate([corners, jnp.stack(cross), jnp.zeros((1, 2))])
    tol = 1e-12
    feas = (jnp.all(cand >= lo - tol, axis=1) & jnp.all(cand <= hi + tol, axis=1)
            & (cand @ a <= b + 1e-9))
    val = jnp.where(feas, cand @ g, -jnp.inf)
    return jnp.clip(cand[jnp.argmax(val)], lo, hi)
