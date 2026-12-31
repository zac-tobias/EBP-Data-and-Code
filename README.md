# Extrinsic belief propagation (EBP): gross-code and colour-code examples

Code accompanying Z. Tobias and B. Placke, *Information-Optimal Correlated Decoding of Quantum LDPC Codes* (2026),
for the split-sector (X/Z) results: the gross code with Relay-BP and Tesseract (Fig. 6) and the superdense colour
code with Chromobius (Fig. 5).

## What EBP does

A CSS circuit's DEM is split into the detectors P of the memory basis (which see every error that flips the memory
observables) and the rest, Q. The target DEM is the P sector: every source mechanism is projected onto its P
detectors and observables, and mechanisms with identical projections are merged into one column. Standard XZ
decoding uses the static induced priors of these columns. EBP replaces them, shot by shot, with the message from the
map check `g_e` to the target variable `x_e` after `T` iterations of damped sum-product BP on the mapping Tanner
graph, conditioned on the full syndrome (Sec. IV of the paper). The decoder itself is unchanged; only its priors are.

In the mapping Tanner graph used here, the P detectors act on the target variables and the Q detectors act directly
on the source mechanisms, so the P weights also use the Q syndrome. This is the form used for all gross- and
colour-code results in the paper. (Equivalently, one can introduce Q-column variables with their own map checks;
the two graphs represent the same posterior and differ only in BP's loop structure.)

```python
from ebp import EBP
E = EBP(dem, rowsP)                      # dem: undecomposed stim DEM, rowsP: decoded detectors
pr = E.priors(det, T=5, alpha=0.5)       # (shots x columns) per-shot P(x_e = 1)
pr_i, sP, obs0 = E.complement(pr[i], det[i, rowsP])    # exact handling of weights > 1/2
target = E.target_dem(pr_i)              # P-sector DEM for any decoder; XOR obs0 onto its prediction
```

## Files

- `ebp/core.py`: DEM projection, mapping Tanner graph, damped sum-product BP (numba), complementing.
- `examples/gross_relay.py`: gross code, XZ Relay-BP vs EBP XZ Relay-BP (Relay-BP-5 settings of arXiv:2506.01779).
- `examples/gross_tesseract.py`: gross code, XZ Tesseract vs EBP XZ Tesseract (long-beam settings of arXiv:2503.10988).
- `examples/color_chromobius.py`: superdense colour code, Chromobius vs EBP Chromobius.
- `examples/chromo_drop.py`: Python port of Chromobius's error decomposition, used to find the mechanisms it discards
  (these are removed from the source DEM before EBP, as in the paper).
- `data/fig6a_gross_relay_bp.csv`: shots and paired failure counts behind Fig. 6(a).
- `data/fig6b_gross_tesseract.csv`: shots and paired failure counts behind Fig. 6(b).
- `data/fig5_color_chromobius.csv`: shots and paired failure counts behind Fig. 5.

A shot counts as a failure if any logical observable is predicted wrongly. All decoders in a row see the same shots,
so `only_*` columns give the paired comparison.

## Requirements

Python 3.10+, `numpy`, `scipy`, `numba`, `stim`, and for the examples `relay_bp`, `tesseract_decoder` and
`chromobius`. The circuits are those shipped in the test data of the Relay-BP repository
(https://github.com/trmue/relay, `tests/testdata`); pass its path with `--relay-repo`.

```bash
cd examples
python gross_relay.py --relay-repo ~/relay --p 0.005 --shots 200
python gross_tesseract.py --relay-repo ~/relay --p 0.005 --shots 200
python color_chromobius.py --relay-repo ~/relay --d 7 --p 0.002 --shots 2000
```

Paper settings: gross code `T = 5`, colour code `T = 20`, damping `alpha = 0.5` throughout.
