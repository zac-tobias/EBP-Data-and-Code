#!/usr/bin/env python3
"""Z-memory experiment with the [[144,12,12]] gross code under uniform circuit-level depolarising noise, with 12 rounds
of syndrome extraction: XZ Tesseract and EBP XZ Tesseract (Fig. 6(b)).

  base : XZ Tesseract, i.e. Tesseract on the Z component of the target DEM with static weights
  ebp  : EBP XZ Tesseract, the same with EBP preprocessing (T = 5, alpha = 0.5); the decoder is rebuilt for each shot

Tesseract: long-beam settings of arXiv:2503.10988 (det_beam 20, beam climbing, no revisits, merged errors,
pqlimit 1e6, 21 index detector orders, seed 2384753). Detector orders are built once and reused.

  python gross_tesseract.py --relay-repo ~/relay --p 0.005 --shots 200 --seed 1
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ebp import EBP
from common import relay_circuit, memory_basis_rows, paired


def tesseract(dem, orders):
    from tesseract_decoder import tesseract as T_
    return T_.TesseractConfig(dem=dem, det_beam=20, beam_climbing=True, no_revisit_dets=True, merge_errors=True,
                              pqlimit=1_000_000, det_orders=orders).compile_decoder()


def det_orders(dem, n=21, seed=2_384_753):
    from tesseract_decoder import utils as U
    meth = U.DetectorOrderMethod.Index if hasattr(U, "DetectorOrderMethod") else U.DetOrder.DetIndex
    return U.build_det_orders(dem, n, method=meth, seed=seed)


def predict(dec, sP, LP):
    """Logical prediction via decode_to_errors (decode() is unreliable in some Tesseract builds)."""
    e = np.asarray(dec.decode_to_errors(np.asarray(sP, bool)), np.int64)
    return (LP[:, e].sum(1) % 2).astype(np.uint8)


def main(a):
    c = relay_circuit(a.relay_repo, "gross", a.basis, a.p)
    rowsP, _ = memory_basis_rows(c, a.basis, a.relay_repo)
    E = EBP(c.detector_error_model(decompose_errors=False), rowsP)
    orders = det_orders(E.target_dem(E.pm))
    base = tesseract(E.target_dem(E.pm), orders)
    det, obs = c.compile_detector_sampler(seed=a.seed).sample(a.shots, separate_observables=True)
    det, obs = det.astype(np.uint8), obs.astype(np.uint8)
    fb, fe = np.zeros(a.shots, bool), np.zeros(a.shots, bool); tb = tp = te = 0.0
    for i in range(a.shots):
        sP = det[i, rowsP]
        t0 = time.perf_counter(); fb[i] = (predict(base, sP, E.LP) != obs[i]).any(); tb += time.perf_counter() - t0
        t0 = time.perf_counter(); pr = E.priors(det[i], T=a.T, alpha=a.alpha)[0]; tp += time.perf_counter() - t0
        t0 = time.perf_counter()
        pr, s, o0 = E.complement(pr, sP)                      # exact treatment of negative weights
        fe[i] = ((predict(tesseract(E.target_dem(pr), orders), s, E.LP) ^ o0) != obs[i]).any()
        te += time.perf_counter() - t0
    B, X, ob, oe = paired(fb, fe)
    print(f"gross p={a.p} memory {a.basis}, {a.shots} shots: XZ Tesseract {B} logical failures, EBP XZ Tesseract {X} "
          f"(only XZ Tesseract {ob}, only EBP XZ Tesseract {oe}); ms/shot: Tesseract {1e3*tb/a.shots:.0f}, EBP {1e3*tp/a.shots:.0f} + "
          f"rebuild/decode {1e3*te/a.shots:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--relay-repo", default="~/relay"); ap.add_argument("--p", default="0.005")
    ap.add_argument("--basis", default="Z"); ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.5)
    main(ap.parse_args())
