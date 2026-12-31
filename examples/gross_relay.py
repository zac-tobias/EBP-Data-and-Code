#!/usr/bin/env python3
"""Z-memory experiment with the [[144,12,12]] gross code under uniform circuit-level depolarising noise, with 12 rounds
of syndrome extraction: XZ Relay-BP and EBP XZ Relay-BP (Fig. 6(a)).

  base : XZ Relay-BP, i.e. Relay-BP on the Z component of the target DEM with static weights
  ebp  : EBP XZ Relay-BP, the same with EBP preprocessing (T = 5, alpha = 0.5)

Relay-BP settings: Relay-BP-5 of arXiv:2506.01779 (601 legs, gamma0 = 0.125, gamma interval (-0.24, 0.66),
80 pre-iterations, 60 iterations per leg, stop after 5 solutions). A shot is counted as successful only if all 12
logical observables are decoded correctly.

  python gross_relay.py --relay-repo ~/relay --p 0.005 --shots 200 --seed 1
"""
import argparse, os, sys, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ebp import EBP
from common import relay_circuit, memory_basis_rows, paired

RELAY_KW = dict(pre_iter=80, num_sets=601, set_max_iter=60, stop_nconv=5, gamma0=0.125, gamma_dist_interval=(-0.24, 0.66))


def main(a):
    import relay_bp
    from relay_bp.stim.sinter.check_matrices import CheckMatrices
    c = relay_circuit(a.relay_repo, "gross", a.basis, a.p)
    rowsP, fc = memory_basis_rows(c, a.basis, a.relay_repo)
    CM = CheckMatrices.from_dem(fc.detector_error_model(decompose_errors=False), decomposed_hyperedges=None)
    HP, LP = sp.csc_matrix(CM.check_matrix), sp.csc_matrix(CM.observables_matrix)
    cols = [(tuple(HP.indices[HP.indptr[m]:HP.indptr[m + 1]]), tuple(LP.indices[LP.indptr[m]:LP.indptr[m + 1]]))
            for m in range(HP.shape[1])]
    E = EBP(c.detector_error_model(decompose_errors=False), rowsP, cols=cols)    # same order of target mechanisms as relay_bp
    assert np.abs(E.pm - CM.error_priors).max() < 1e-9                             # same static weights
    Hcsr = sp.csr_matrix(CM.check_matrix)
    base = relay_bp.RelayDecoderF64(Hcsr, error_priors=CM.error_priors, **RELAY_KW)
    det, obs = c.compile_detector_sampler(seed=a.seed).sample(a.shots, separate_observables=True)
    det, obs = det.astype(np.uint8), obs.astype(np.uint8)
    logical = lambda e: (np.asarray(E.LP @ np.asarray(e, np.int64)) % 2).astype(np.uint8)
    fb, fe = np.zeros(a.shots, bool), np.zeros(a.shots, bool); tb = tp = te = 0.0
    for i in range(a.shots):
        sP = np.ascontiguousarray(det[i, rowsP])
        t0 = time.perf_counter(); fb[i] = (logical(base.decode(sP)) != obs[i]).any(); tb += time.perf_counter() - t0
        t0 = time.perf_counter(); pr = np.clip(E.priors(det[i], T=a.T, alpha=a.alpha)[0], 1e-13, 1 - 1e-13); tp += time.perf_counter() - t0
        t0 = time.perf_counter()
        fe[i] = (logical(relay_bp.RelayDecoderF64(Hcsr, error_priors=pr, **RELAY_KW).decode(sP)) != obs[i]).any()
        te += time.perf_counter() - t0
    B, X, ob, oe = paired(fb, fe)
    print(f"gross p={a.p} memory {a.basis}, {a.shots} shots: XZ Relay-BP {B} logical failures, EBP XZ Relay-BP {X} "
          f"(only XZ Relay-BP {ob}, only EBP XZ Relay-BP {oe}); ms/shot: Relay-BP {1e3*tb/a.shots:.0f}, EBP {1e3*tp/a.shots:.0f} + "
          f"rebuild/decode {1e3*te/a.shots:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--relay-repo", default="~/relay"); ap.add_argument("--p", default="0.005")
    ap.add_argument("--basis", default="Z"); ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5)
    main(ap.parse_args())
