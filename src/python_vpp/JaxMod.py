#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pure-JAX version of the VPP equilibrium residual (prototype).

``make_equilibrium(yacht, n)`` returns jitted ``fun(x, tws, twa)`` and
``jac(x, tws, twa)`` for the main + ``yacht.sails[n + 1]`` sail set, with
x = [vb, phi, leeway, flat, red]. ``fun`` reproduces
``VPPMod._equilibrium`` (AeroMod.update and HydroMod.update) to round-off,
and ``jac`` is its exact Jacobian (forward-mode AD), so SLSQP needs no
finite differences.

The yacht geometry is frozen into the compiled function when it is built:
rebuild it if the yacht or its sails change.

Requires the optional ``jax`` extra; float64 is switched on at import.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from .AeroMod import Z_0, Z_REF, AeroMod  # noqa: E402
from .HydroMod import HydroMod  # noqa: E402


# interpolation helpers matching the scipy objects used by the numpy model
def _bspline(spl):
    """JAX evaluator of a scipy BSpline (extrapolate=True), by de Boor."""
    t = jnp.asarray(spl.t)
    c = jnp.asarray(spl.c)
    k = int(spl.k)
    n = len(spl.c)

    def ev(x):
        i = jnp.clip(jnp.searchsorted(t, x, side="right") - 1, k, n - 1)
        d = [c[i - k + j] for j in range(k + 1)]
        for r in range(1, k + 1):
            for j in range(k, r - 1, -1):
                left = t[i + j - k]
                alpha = (x - left) / (t[i + 1 + j - r] - left)
                d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j]
        return d[k]

    return ev


def _linear(xp, fp):
    """Piecewise-linear interpolation with linear extrapolation at both ends
    (as interp1d(fill_value="extrapolate") and RegularGridInterpolator(fill_value=None))."""
    xp = jnp.asarray(xp, dtype=float)
    fp = jnp.asarray(fp, dtype=float)

    def ev(x):
        i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
        w = (x - xp[i]) / (xp[i + 1] - xp[i])
        return fp[i] + w * (fp[i + 1] - fp[i])

    return ev


def _wind_triangle(tws, twa, vb, phi, z):
    """jnp version of AeroMod.wind_triangle."""
    twa_rad = jnp.radians(twa)
    vt = tws * jnp.log(jnp.maximum(z, 10 * Z_0) / Z_0) / np.log(Z_REF / Z_0)
    vy = vt * jnp.sin(twa_rad) * jnp.cos(jnp.radians(phi))
    vx = vt * jnp.cos(twa_rad) + vb
    aws = jnp.hypot(vx, vy)
    calm = aws < 1e-12
    awa = jnp.where(calm, twa, jnp.degrees(jnp.arctan2(vy, vx)))
    return awa, jnp.where(calm, 0.0, aws)


def _safe_div(a, b):
    """a / b, or 0 where b == 0 (with a gradient that stays finite)."""
    nz = b != 0
    return jnp.where(nz, a / jnp.where(nz, b, 1.0), 0.0)


# aerodynamics
def _build_aero(yacht, n):
    # a real AeroMod for the constants, including the state it keeps from the
    # jib when a kite is set (overlap, HBI), so the results are identical
    aero = AeroMod(yacht)
    sail = yacht.sails[n + 1]
    aero.sails[1] = sail
    up = bool(sail.up)
    rho = aero.rho
    fbav, boa, loa, z_hull = aero.fbav, aero.boa, aero.loa, aero.z_hull
    overlap0, hbi0 = aero.overlap, aero.HBI
    fcdmult = _bspline(aero.fcdmult)
    kheff = _bspline(aero.kheff)

    specs = []
    for s in aero.sails:
        spec = dict(type=s.type, kp=float(s.kp), bk=float(s.bk),
                    cl=_bspline(s.interp_cl), cd=_bspline(s.interp_cd))
        if s.type == "main":
            spec.update(P=s.P, BAD=s.BAD, roach=s.roach, area0=s.area0, CE=s.CE)
        elif s.type == "jib":
            spec.update(I=s.I, J=s.J, LPG=s.LPG, IG=s.IG, HBI=s.HBI, vce=s.vce)
        else:
            spec.update(area=s.area, vce=s.vce)
        specs.append(spec)

    def measure(rfm, ftj):
        frac, b1, b2 = 1.0, 0.0, 0.0
        overlap, hbi, roach, tf = overlap0, hbi0, 0.0, 0.0
        areas, vces = [], []
        for s in specs:
            if s["type"] == "main":
                p_r = s["P"] * rfm
                vces.append(p_r / 3.0 * (1 + s["roach"]) + s["BAD"])
                areas.append(s["area0"] * rfm ** 2)
                frac = frac / (p_r + s["BAD"])
                b1 = p_r + s["BAD"]
                roach = s["roach"]
                tf = (0.16 * (s["CE"] - 0.024) / s["P"] + 0.94) * s["P"] + s["BAD"]
            elif s["type"] == "jib":
                lpg_r = min(s["LPG"], s["J"]) + max(s["LPG"] - s["J"], 0.0) * ftj
                areas.append(0.5 * s["I"] * jnp.maximum(s["J"], lpg_r))
                vces.append(s["vce"])
                frac = frac * s["IG"]
                b2 = s["I"]  # I * IG_r / IG
                overlap = lpg_r / s["J"]
                hbi = s["HBI"]
            else:
                areas.append(s["area"])
                vces.append(s["vce"])
        frac = jnp.minimum(frac, 1.0)
        eff_span_corr = (1.1 + 0.08 * (roach - 0.2)
                         + 0.5 * (0.68 + 0.31 * frac + 0.075 * overlap - 1.1))
        b = jnp.maximum(b1, b2)
        z_sails = hbi + sum(a * v for a, v in zip(areas, vces)) / sum(areas)
        h_max_spi = jnp.maximum(tf + hbi, 0.0)
        return dict(areas=areas, vces=vces, frac=frac, overlap=overlap, hbi=hbi,
                    eff_span_corr=eff_span_corr, b=b, z_sails=z_sails, h_max_spi=h_max_spi)

    def update(vb, phi, tws, twa, flat, red):
        vb = jnp.maximum(0.0, vb)
        phi = jnp.maximum(0.0, phi)
        if up:
            ftj, rfm, reef = jnp.maximum(red - 1.0, 0.0), jnp.minimum(red, 1.0), 1.0
        else:
            ftj, rfm, reef = 1.0, 1.0, jnp.minimum(red, 1.0)
        m = measure(rfm, ftj)
        awa_deg, aws = _wind_triangle(tws, twa, vb, phi, m["z_sails"])
        _, aws_hull = _wind_triangle(tws, twa, vb, phi, z_hull)
        area = sum(m["areas"]) * reef ** 2

        # sail coefficients (_get_coeffs)
        a_c = jnp.clip(awa_deg, 0.0, 180.0)
        cls = [s["cl"](a_c) for s in specs]
        cds = [s["cd"](a_c) for s in specs]
        cl = sum(c * a * s["bk"] for c, a, s in zip(cls, m["areas"], specs))
        cd = sum(c * a * s["bk"] for c, a, s in zip(cds, m["areas"], specs))
        kpp = sum(c ** 2 * a * s["bk"] * s["kp"] for c, a, s in zip(cls, m["areas"], specs))
        a0 = sum(m["areas"])
        cl_raw, cd_raw = cl, cd  # sums, before / a0 (used by _vce)
        cl, cd = cl / a0, cd / a0
        a_h = jnp.clip(awa_deg, 0.0, 90.0)
        if up:
            cheff = m["eff_span_corr"] * kheff(a_h)
        else:
            cheff = 1.0 / m["b"] * reef * m["h_max_spi"]
        heff = (m["b"] + m["hbi"]) * cheff
        ce = _safe_div(kpp, a0 * cl ** 2) + _safe_div(area, np.pi * heff ** 2)
        fcdj = 0.0
        for c, a, s in zip(cds, m["areas"], specs):
            if s["type"] == "jib":
                fcdj = s["bk"] * c * a / (cd * a0)
        fm = fcdmult(flat)
        cd = cd * (flat * fm * fcdj + (1 - fcdj)) + ce * cl ** 2 * flat ** 2 * fm
        cl = flat * cl

        # forces (_compute_forces)
        awa = awa_deg / 180.0 * np.pi
        q = 0.5 * rho * aws ** 2 * area
        d = 0.5 * (1 - jnp.cos(2.0 * awa))
        rw = 0.5 * rho * aws_hull ** 2 * fbav * ((1 - d) * boa + d * loa) * 0.816
        lift, drag = q * cl, q * cd + rw
        fx = lift * jnp.sin(awa) - drag * jnp.cos(awa)
        fy = lift * jnp.cos(awa) + drag * jnp.sin(awa)

        # centre of effort (_vce); the per-sail sums equal cl_raw, cd_raw
        zsum = sum(a * v * s["bk"] * jnp.sqrt(c ** 2 + e ** 2)
                   for a, v, s, c, e in zip(m["areas"], m["vces"], specs, cls, cds))
        zce = zsum / jnp.sqrt(cl_raw ** 2 + cd_raw ** 2)
        olap = 1.0 - jnp.clip((m["overlap"] - 0.9) / 0.6, 0.0, 1.0) / 3.0
        twist = 1.0 - (0.5 * (1 - flat) + 0.902 * (1 - flat) * (1 - m["frac"])) * olap
        mx = fy * (m["hbi"] + zce * twist * reef)
        fy = fy * jnp.cos(jnp.radians(phi))
        return fx, fy, mx

    return update


# hydrodynamics
def _build_hydro(yacht):
    hydro = HydroMod(yacht)
    rho, g, nu = hydro.rho, hydro.g, hydro.nu
    lsm, lvr, btr = yacht.measureLSM()
    mass, bwl, tc, wsa, vol, lwl = hydro.mass, hydro.bwl, hydro.tc, hydro.wsa, hydro.vol, hydro.l
    ks = float(yacht.roughness)
    Hs, Ts, wave_dir = float(yacht.Hs), float(yacht.Ts), yacht.wave_direction

    # Rr: the trilinear surface at fixed (lvr, btr) is linear in Fn between
    # the Fn nodes, so slice it once here and interpolate in Fn only
    fn_nodes = hydro._interp_Rr.grid[0]
    rr_nodes = hydro._interp_Rr(np.column_stack(
        [fn_nodes, np.full_like(fn_nodes, lvr), np.full_like(fn_nodes, btr)]))
    rr = _linear(fn_nodes, rr_nodes)

    # righting arm curve
    gz = _linear(yacht._interp_rm.x, yacht._interp_rm.y)

    apps = []
    for app in yacht.appendages:
        root = getattr(app, "cu", app.chord)
        tip = getattr(app, "cl", app.chord)
        if app.type == "bulb":
            tcr = min(app.tc_ratio, 0.25)
            kf = -13.1753 * tcr ** 3 + 9.3842 * tcr ** 2 - 0.7581 * tcr + 0.1442
        elif app.type == "short_keel":
            kf = app.cof - 1
        else:
            tcr = min(app.tc_ratio, 0.18)
            kf = 1.75 * tcr + 30 * tcr ** 4
        cr = None
        if app.type in ("keel", "bulb"):
            cr = _bspline(app._interp_cr)
        apps.append(dict(
            chords=root + (tip - root) * (np.arange(5) + 0.5) / 5,
            kf=kf, wsa=app.wsa, area=app.area, vol=app.vol, cla=app.cla,
            teff=app.teff, rudder=app.type == "rudder", cr=cr,
        ))
    lifting = np.array([yacht.teff > 0] + [a["teff"] > 0 for a in apps])

    def roughness(L):
        return (105.0 * (ks / L) ** (1.0 / 3.0) - 0.64) * 1e-3 if ks > 0 else 0.0

    def cf_hull(vb, L):
        re = jnp.maximum(1e4, vb * L / nu)
        return 0.066 * (jnp.log10(re) - 2.03) ** (-2) + roughness(L)

    def cf_app(vb, L):
        lr = jnp.log10(jnp.maximum(1e5, vb * L / nu))
        return (0.0000853 * lr ** 4 - 0.0025252 * lr ** 3 + 0.0278513 * lr ** 2
                - 0.1363492 * lr + 0.2539752) + roughness(L)

    def update(vb, phi, leeway, twa, tws):
        vb = jnp.maximum(0.0, vb)
        phi = jnp.maximum(0.0, phi)
        fn = vb / np.sqrt(g * lsm)
        q = 0.5 * rho * vb ** 2
        q_ok = q > 0
        q_safe = jnp.where(q_ok, q, 1.0)

        # span multiplier (free surface and funsteady)
        tws_kn = tws / 0.5144
        hdyn = -0.087641 * lsm * fn * np.exp(-0.417 * lvr)
        ew = tws_kn * (1 - 0.8375 * 1.174 ** (-0.00248 * tws_kn ** 3.5))
        hw = 0.25 * tws_kn * jnp.sqrt(2 * ew / (rho * g))
        beff = 0.0
        for dist in (tc + hdyn + 0.5 * hw, tc + hdyn - 0.5 * hw):
            tratio = jnp.clip(2 * dist / (0.15 * lsm), 0.0, 0.5)
            beff = beff + 0.5 * (0.5 + 0.5 * jnp.sin(np.pi * tratio))
        span_mult = beff * jnp.maximum(0.9, 1 - ((tws_kn - 10) / (vol + 3)) ** 2 / 200)

        # induced drag and side force
        ksff_r = jnp.where(phi <= 30, 1 - jnp.cos(phi / 30.0 * np.pi), 2.0)
        cla = jnp.stack([jnp.asarray(yacht.cla, dtype=float)]
                        + [a["cla"] * (ksff_r if a["rudder"] else 1.0) for a in apps])
        teff = jnp.stack([jnp.asarray(yacht.teff, dtype=float)]
                         + [a["teff"] * span_mult for a in apps])
        ksfj = q * cla * jnp.radians(leeway)
        ksf = jnp.sum(ksfj)
        ri_terms = ksfj[lifting] ** 2 / (q_safe * np.pi * teff[lifting] ** 2)
        ri = jnp.where(q_ok, jnp.sum(ri_terms), 0.0)

        # residuary resistance
        fn_c = jnp.maximum(0.0, fn)
        Rr = rr(fn_c) * mass * g * 1e-3
        for a in apps:
            if a["cr"] is not None:
                Rr = Rr + a["cr"](jnp.clip(fn_c, 0.0, 0.6)) * a["vol"] * rho * g * 1e-3
        Rr = Rr * jnp.where(phi >= 30.0, 1 + 0.0004 * (phi - 30.0) ** 2, 1.0)

        # viscous resistance
        Rv = q * wsa * cf_hull(vb, 0.85 * lsm) * 1.05
        for a, sf in zip(apps, ksfj[1:]):
            cl = jnp.where(q_ok & (a["area"] > 0),
                           jnp.minimum(jnp.abs(sf) / (q_safe * a["area"]), 0.5), 0.0)
            dcd = 0.0016 * cl + 0.0032 * cl ** 2
            Rv = Rv + q * sum(a["wsa"] / 5 * (cf_app(vb, c) * (1 + a["kf"]) + dcd)
                              for c in a["chords"])

        # added resistance in waves
        Raw = 0.0
        if Hs > 0 and Ts > 0:
            mu = jnp.radians(twa - wave_dir) if wave_dir is not None else jnp.radians(twa)
            omega_0 = 2.0 * np.pi / Ts
            omega_e = jnp.abs(omega_0 - omega_0 ** 2 * vb * jnp.cos(mu) / g)
            r = omega_e / np.sqrt(g / lwl)
            f_omega = jnp.where(r > 0, r ** 2 * jnp.exp(1.0 - r ** 2), 0.0)
            Raw = 6.0 * (Hs ** 2 / lwl) * (bwl ** 2 / tc) * f_omega * jnp.cos(mu) ** 2
            Raw = jnp.maximum(0.0, Raw * rho * g / 1000.0)

        fx = Rr + Rv + Raw
        ratio = fx / jnp.maximum(ksf, 1e-6)
        di = 1 + 0.56 * jnp.maximum(0.0, 1 - phi / 16.0) ** 2
        w = 0.5 * (1 + jnp.cos(np.pi * jnp.clip((ratio - 0.2) / 0.2, 0.0, 1.0)))
        fx = fx + ri * (1 + (di - 1) * w)
        fy = ksf * jnp.cos(phi / 180.0 * np.pi)

        # righting moment: hydrostatic, dynamic, crew, keel lift
        rmh = gz(phi) * mass * yacht.g
        slr = (vb / 0.5144) / np.sqrt(lsm / 0.3048)
        rmv = ((5.955e-5 / 3.0) * mass * g * lsm
               * (1 - 6.25 * bwl / np.sqrt(yacht.amax) - 2.1) * slr * phi)
        rmc = yacht.carm * (yacht.cw + 0.7 * yacht.bmax * yacht.bdwt) * jnp.cos(jnp.radians(phi))
        rmc = rmc * jnp.where(
            phi <= 7.5, 0.5 * (1 - jnp.cos(jnp.maximum(0, phi - 2.5) / 5.0 * np.pi)), 1.0)
        mx = rmh + rmv + rmc - ksf * yacht.Rm4
        return fx, fy, mx

    return update


# public API
def make_residual(yacht, n, resid_scale=(1e3, 1e3, 1e4)):
    """Pure-JAX residual ``residual(x, tws, twa) -> (3,)`` for the main +
    yacht.sails[n + 1] set: the scaled (Fx, Fy, Mx) imbalance of
    VPPMod._equilibrium, at x = [vb, phi, leeway, flat, red]. Not jitted, so it
    can be composed with jax.vmap, jax.jacfwd, etc."""
    aero = _build_aero(yacht, n)
    hydro = _build_hydro(yacht)
    scale = jnp.asarray(resid_scale, dtype=float)

    def residual(x, tws, twa):
        vb, phi, leeway, flat, red = x[0], x[1], x[2], x[3], x[4]
        fxh, fyh, mxh = hydro(vb, phi, leeway, twa, tws)
        fxa, fya, mxa = aero(vb, phi, tws, twa, flat, red)
        return jnp.stack([fxh - fxa, fyh - fya, mxh - mxa]) / scale

    return residual


def make_equilibrium(yacht, n, resid_scale=(1e3, 1e3, 1e4)):
    """Jitted residual and Jacobian for the main + yacht.sails[n + 1] set.

    Returns
    -------
    fun, jac
        ``fun(x, tws, twa) -> (3,)`` scaled (Fx, Fy, Mx) imbalance, as
        VPPMod._equilibrium; ``jac(x, tws, twa) -> (3, 5)``. Both return numpy
        arrays so they can be handed straight to scipy.
    """
    residual = make_residual(yacht, n, resid_scale)

    # one compiled call gives both the residual and its Jacobian
    def with_value(x, tws, twa):
        r = residual(x, tws, twa)
        return r, r

    both = jax.jit(jax.jacfwd(with_value, has_aux=True))
    last = {"key": None}

    def evaluate(x, tws, twa):
        x = np.asarray(x, dtype=np.float64)
        key = (x.tobytes(), float(tws), float(twa))
        if key != last["key"]:
            J, r = both(x, float(tws), float(twa))
            last.update(key=key, r=np.asarray(r), J=np.asarray(J))
        return last["r"], last["J"]

    def fun(x, tws, twa):
        return evaluate(x, tws, twa)[0]

    def jac(x, tws, twa):
        return evaluate(x, tws, twa)[1]

    return fun, jac


@functools.lru_cache(maxsize=64)
def _cached_equilibrium(yacht, n):
    """make_equilibrium cached on the (yacht object, sail) pair, so each process
    compiles once per sail set."""
    return make_equilibrium(yacht, n)
