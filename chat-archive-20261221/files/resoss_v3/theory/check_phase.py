"""CPU only. Verify the free prediction law for a noisy rotating phase.

Run with Python + NumPy. Time is in samples and angular quantities in radians.
The synthetic coefficients are illustrative, not fitted to measured signals.
"""
import json
import math
from pathlib import Path

import numpy as np


P0 = np.array([[0.04, 0.0002], [0.0002, 0.000004]])
Q_PHI = 0.04**2
Q_OMEGA = 3.0/128**3
OBS_VAR = 0.3**2
GAPS = (16, 64, 128)
M = 200_000
SEED = 59021


def transition(h, rho):
    r = rho*math.sqrt(Q_PHI*Q_OMEGA)
    a = np.array([[1., h], [0., 1.]])
    q = np.array([[Q_PHI*h+r*h*h+Q_OMEGA*h**3/3, r*h+Q_OMEGA*h*h/2],
                  [r*h+Q_OMEGA*h*h/2, Q_OMEGA*h]])
    return a, q


def phase_variance(t, rho):
    r = rho*math.sqrt(Q_PHI*Q_OMEGA)
    return P0[0, 0]+(2*P0[0, 1]+Q_PHI)*t+(P0[1, 1]+r)*t*t+Q_OMEGA*t**3/3


def coherent(v, k):
    return math.exp(-k*k*v/2)


def simulate(rho, seed):
    rng = np.random.default_rng(seed)
    phi, omega = np.linalg.cholesky(P0) @ rng.normal(size=(2, M))
    out = []
    h = 8
    for t in range(h, max(GAPS)+1, h):
        # The Brownian area uses a bridge independent of both endpoints.
        u, v, bridge = rng.normal(size=(3, M))
        dw = math.sqrt(h)*u
        db = math.sqrt(h)*(rho*u+math.sqrt(1-rho*rho)*v)
        area = h*dw/2+math.sqrt(h**3/12)*bridge
        phi += h*omega+math.sqrt(Q_PHI)*db+math.sqrt(Q_OMEGA)*area
        omega += math.sqrt(Q_OMEGA)*dw
        if t not in GAPS:
            continue
        var = phase_variance(t, rho)
        a, q = transition(t, rho)
        cov = a @ P0 @ a.T+q
        assert abs(cov[0, 0]-var) < 1e-13
        assert np.linalg.eigvalsh(q).min() >= 0
        # Independent Gaussian observation of *unwrapped* terminal phase.
        y = phi+math.sqrt(OBS_VAR)*rng.normal(size=M)
        gain = var/(var+OBS_VAR)
        for scenario, x, v_theory in (("open", phi, var),
                                      ("observed", phi-gain*y, (1-gain)*var)):
            v_mc = float(x.var())
            assert abs(v_mc/v_theory-1) < 6*math.sqrt(2/(M-1))
            for k in (1, 2):
                target = coherent(v_theory, k)
                # Signed projection avoids the positive bias of abs(mean).
                c_mc = float(np.cos(k*x).mean())
                se = (1-math.exp(-k*k*v_theory))/math.sqrt(2*M)
                assert abs(c_mc-target) < 6*se
                out.append(dict(rho=rho, t=t, k=k, scenario=scenario,
                                var=v_theory, var_mc=v_mc, C=target,
                                C_mc=c_mc, C_mc_se=se))
    return out


def discretization(rho):
    t = max(GAPS)
    r = rho*math.sqrt(Q_PHI*Q_OMEGA)
    out = []
    for h in (32, 8, 2, 1, .5):
        a, q = transition(h, rho)
        left = h*np.array([[Q_PHI, r], [r, Q_OMEGA]])
        # Trapezoidal velocity interpolation omits the Brownian bridge.
        b = np.array([[1., h/2], [0., 1.]])
        trap = b @ left @ b.T
        value = {}
        for name, step in (("exact", q), ("left", left), ("trap", trap)):
            p = P0.copy()
            for _ in range(round(t/h)):
                p = a @ p @ a.T+step
            value[name] = float(p[0, 0])
        assert abs(value["exact"]-phase_variance(t, rho)) < 1e-12
        err = r*t*h+Q_OMEGA*(t*t*h/2-t*h*h/6)
        assert abs(value["exact"]-value["left"]-err) < 1e-12
        assert abs(value["exact"]-value["trap"]-Q_OMEGA*t*h*h/12) < 1e-12
        out.append(dict(rho=rho, h=h, **value))
    return out


def comparisons():
    # Pure frequency diffusion with known initial phase and frequency.
    # An exponential with the correct C(0) and C(64) predicts C(128)=C(64)^2.
    c64 = coherent(Q_OMEGA*64**3/3, 1)
    c128 = coherent(Q_OMEGA*128**3/3, 1)
    assert abs(c128-c64**8) < 1e-12
    # A finite mixture of exponentials with nonnegative weights summing
    # to one must also have C(128) >= C(64)^2 by Jensen's inequality.
    assert c128 < c64**2
    # Exact two-horizon minimax absolute discrepancy. Achieved by a single
    # exponential with F(64)=c64-delta and F(128)=c128+delta.
    delta = (2*c64+1-math.sqrt(4*c64+1+4*c128))/2
    assert 0 < delta < c64 and abs((c64-delta)**2-c128-delta)<1e-12
    # Negative initial phase/frequency covariance can first increase C.
    p = np.array([[.25, -.015], [-.015, .001]])
    assert np.linalg.eigvalsh(p).min() > 0
    c = [coherent(float(np.array([1., t]) @ p @ np.array([1., t])), 1)
         for t in (0, 15, 30)]
    assert c[1] > c[0] and abs(c[0]-c[2]) < 1e-12
    # Different characteristic functions at the same initial variance.
    return dict(pure_frequency_C64=c64, C128=c128,
                matched_exponential_C128=c64**2, exponential_excess_mse=(c64**2-c128)**2,
                minimax_abs_error=delta, minimax_excess_mse=delta**2,
                initial_refocusing_C_0_15_30=c,
                same_variance_C_gaussian=coherent((math.pi/2)**2, 1),
                same_variance_C_binary=math.cos(math.pi/2))


if __name__ == "__main__":
    sim, disc = [], []
    for j, rho in enumerate((-.5, 0., .5)):
        sim.extend(simulate(rho, SEED+j))
        disc.extend(discretization(rho))
    result = dict(parameters=dict(P0=P0.tolist(), q_phi=Q_PHI, q_omega=Q_OMEGA,
                                   n=M, seed=SEED, obs_var=OBS_VAR),
                  max_abs_C_error=max(abs(s["C_mc"]-s["C"]) for s in sim),
                  max_standardized_error=max(abs(s["C_mc"]-s["C"])/s["C_mc_se"] for s in sim),
                  checks=sim, discretization=disc, comparisons=comparisons())
    Path(__file__).with_name("phase_checks.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(len(sim), "coherence checks,", len(disc), "discretization checks")
    print("Maximum absolute/standardized errors",result["max_abs_C_error"],
          result["max_standardized_error"])
    for s in sim:
        if s["t"]==128:
            print(s["rho"],s["scenario"],s["k"],round(s["var"],6),
                  round(s["C"],6),round(s["C_mc"],6))
    print(result["comparisons"])
