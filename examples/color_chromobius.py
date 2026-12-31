#!/usr/bin/env python3
"""X-memory experiment with the superdense colour code (arXiv:2312.08813) under uniform circuit-level depolarising
noise, with d rounds of syndrome extraction: Chromobius and EBP-Chromobius (Fig. 5).

  chromobius : standard implementation of Chromobius, on the full DEM
  ebp        : EBP-Chromobius, i.e. Chromobius on the X component with EBP preprocessing (T = 20, alpha = 0.5)

Chromobius by default discards mechanisms it cannot decompose into its matching graphs. Removing these gives a reduced
DEM, which is taken as the source DEM. Although only the X component is decoded, the mapping Tanner graph includes the Z
detector checks (acting directly on the source mechanisms, see ebp/core.py), so the X weights incorporate information
from the Z syndrome. Negative weights are treated exactly by complementing the target mechanism.

  python color_chromobius.py --relay-repo ~/relay --d 7 --p 0.002 --shots 2000 --seed 1
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ebp import EBP, dem_mats, merged_columns
from common import relay_circuit, paired


def predict(dec, dets):
    dets = np.atleast_2d(np.asarray(dets, bool))
    bits = np.ascontiguousarray(np.packbits(dets, axis=1, bitorder="little"))
    return np.unpackbits(dec.predict_obs_flips_from_dets_bit_packed(bits), axis=1, bitorder="little")


def main(a):
    import chromobius
    from chromo_drop import dropped_errors
    c = relay_circuit(a.relay_repo, "color", a.basis, a.p, a.d)
    dem = c.detector_error_model(decompose_errors=False); coords = c.get_detector_coordinates()
    full = chromobius.compile_decoder_for_dem(dem)
    H, L, p = dem_mats(dem)
    # decoded component: the basis whose detectors see every observable flip (4th coordinate 0-2: X, 3-5: Z)
    xb = np.array([coords[k][3] < 3 for k in range(c.num_detectors)])
    Hc = H.tocsc(); obs_cols = np.flatnonzero(np.asarray(L.sum(0)).ravel() > 0)
    ok = [all(m[Hc.indices[Hc.indptr[j]:Hc.indptr[j + 1]]].any() for j in obs_cols) for m in (xb, ~xb)]
    assert ok[0] != ok[1]; rowsP = np.flatnonzero(xb if ok[0] else ~xb)
    # reduced source DEM: remove every source mechanism whose target mechanism Chromobius discards
    cols, A = merged_columns(H, L, rowsP)
    cc = {i: coords[int(k)] for i, k in enumerate(rowsP)}
    colour = {i: [1, 2, 3][int(v[3]) % 3] for i, v in cc.items()}; basis = {i: int(v[3]) // 3 for i, v in cc.items()}
    drop = dropped_errors([(list(dz), 0) for dz, _ in cols], colour, basis)
    keep = (A < 0) | ~drop[np.maximum(A, 0)]
    E = EBP(dem, rowsP, mats=(H[:, keep], L[:, keep], p[keep]))
    Pcoords = [coords[int(k)] for k in rowsP]
    det, obs = c.compile_detector_sampler(seed=a.seed).sample(a.shots, separate_observables=True)
    det, obs = det.astype(np.uint8), obs.astype(np.uint8); no = obs.shape[1]
    t0 = time.perf_counter(); ff = (predict(full, det)[:, :no] != obs).any(1); tf = time.perf_counter() - t0
    t0 = time.perf_counter(); PR = E.priors(det, T=a.T, alpha=a.alpha); tp = time.perf_counter() - t0
    fe = np.zeros(a.shots, bool); t0 = time.perf_counter()
    for i in range(a.shots):
        pr, s, o0 = E.complement(PR[i], det[i, rowsP])
        dec = chromobius.compile_decoder_for_dem(E.target_dem(pr, Pcoords))
        fe[i] = ((predict(dec, s)[0, :no] ^ o0) != obs[i]).any()
    te = time.perf_counter() - t0
    F, X, of, oe = paired(ff, fe)
    print(f"colour d={a.d} p={a.p} memory {a.basis}, {a.shots} shots ({int((~keep).sum())} of {len(keep)} mechanisms removed): "
          f"Chromobius {F} logical failures, EBP-Chromobius {X} (only Chromobius {of}, only EBP-Chromobius {oe}); ms/shot: Chromobius "
          f"{1e3*tf/a.shots:.2f}, EBP {1e3*tp/a.shots:.1f} + rebuild/decode {1e3*te/a.shots:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--relay-repo", default="~/relay"); ap.add_argument("--d", type=int, default=7)
    ap.add_argument("--p", default="0.002"); ap.add_argument("--basis", default="X")
    ap.add_argument("--shots", type=int, default=1000); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--T", type=int, default=20); ap.add_argument("--alpha", type=float, default=0.5)
    main(ap.parse_args())
