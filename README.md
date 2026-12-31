# Extrinsic belief propagation (EBP): gross code and colour code examples

Code accompanying Z. Tobias and B. Placke, *Information-Optimal Correlated Decoding of Quantum LDPC Codes*,
[arXiv:2612.29412](https://arxiv.org/abs/2612.29412) (2026), for the split X/Z decoding problems: the gross code with
Relay-BP and Tesseract (Fig. 6) and the superdense colour code with Chromobius (Fig. 5).

## Extrinsic BP reweighting

For a CSS code, the source DEM (the full DEM of the noisy circuit) can be mapped onto a simpler target DEM that
separates into disjoint X and Z components. This mapping discards correlations between error mechanisms, which
correlated decoding aims to recover through syndrome-dependent reweighting. EBP is a preprocessing scheme that
approximates the information-optimal weights of the target DEM using belief propagation (BP) on the mapping Tanner
graph (Sec. IV of the paper). Only the weights of the target DEM are modified; the target decoder is unchanged.

Here, only the component containing the detectors P of the memory basis is decoded. These detect every error mechanism
that flips a memory observable; the remaining detectors are denoted Q. Each source mechanism `h` is projected onto its P
detectors and observables, and source mechanisms with identical projections are merged into a single target mechanism
`e`. This defines the mapping `x = Az (mod 2)`. Without reweighting, target mechanism `e` has the static prior induced
by the source mechanisms mapped onto it.

The mapping Tanner graph used in this code contains

- source variable nodes `z_h`, with prior probabilities `p_h`;
- target variable nodes `x_e`, with uniform priors (`p_e = 1/2`);
- map checks `g_e`, one per target mechanism, which enforce `x = Az`;
- detector checks, with the P detectors acting on the target variables and the Q detectors acting directly on the
  source variables.

The weights of the decoded component therefore also incorporate information from the Q syndrome. (Equivalently, one can
introduce target variables for the Q component with their own map checks; the two graphs represent the same posterior
and differ only in the loop structure seen by BP.)

For each syndrome, we run `T` iterations of damped sum-product BP, with damping factor `alpha`, and set

$$
\hat\psi_e = m^{(T)}_{g_e \to x_e}, \qquad w_e = \log\frac{\hat\psi_e(0)}{\hat\psi_e(1)}.
$$

```python
from ebp import EBP
E = EBP(dem, rowsP)                      # dem: undecomposed source DEM (Stim), rowsP: detectors P
w = E.llrs(det, T=5, alpha=0.5)          # EBP weights w_e, (shots x target mechanisms)
psi = E.priors(det, T=5, alpha=0.5)      # the same weights as probabilities psi_e(1)
psi_i, sP, obs0 = E.complement(psi[i], det[i, rowsP])  # exact treatment of negative weights, psi_e(1) > 1/2
target = E.target_dem(psi_i)             # reweighted target DEM for any decoder; XOR obs0 onto its prediction
```

## Contents

- `ebp/core.py`: mapping between DEMs, mapping Tanner graph, damped sum-product BP (numba), and the treatment of
  negative weights.
- `examples/gross_relay.py`: gross code, split X/Z decoding with Relay-BP and EBP-Relay-BP (Relay-BP-5 settings of
  [arXiv:2506.01779](https://arxiv.org/abs/2506.01779)).
- `examples/gross_tesseract.py`: gross code, split X/Z decoding with Tesseract and EBP-Tesseract (long-beam settings of
  [arXiv:2503.10988](https://arxiv.org/abs/2503.10988)).
- `examples/color_chromobius.py`: superdense colour code, Chromobius and EBP-Chromobius.
- `examples/chromo_drop.py`: Python port of the error decomposition in Chromobius, used to identify the error mechanisms
  it discards. Removing these gives a reduced DEM, which is taken as the source DEM.
- `examples/common.py`: circuit loading and selection of the detectors P.
- `data/fig5_color_chromobius.csv`: data for Fig. 5.
- `data/fig6a_gross_relay_bp.csv`: data for Fig. 6(a).
- `data/fig6b_gross_tesseract.csv`: data for Fig. 6(b).

The data files contain the number of shots and logical errors. A shot counts as a logical error if any logical observable
is predicted incorrectly. All decoders in a given row are evaluated on the same shots, and the `only_*` columns count
the shots on which only one of the two decoders fails. In the column names, `xz` denotes split X/Z decoding.

## Parameters

| Code | Target decoder | BP iterations `T` | Damping factor `alpha` |
|---|---|---|---|
| Gross code | Relay-BP, Tesseract | 5 | 0.5 |
| Superdense colour code | Chromobius | 20 | 0.5 |

## Running the examples

The code requires Python 3.10+, `numpy`, `scipy`, `numba` and `stim`; the examples additionally require `relay_bp`,
`tesseract_decoder` and `chromobius`. The circuits are those provided in the test data of the
[Relay-BP repository](https://github.com/trmue/relay) (`tests/testdata`), whose path is passed with `--relay-repo`.

```bash
cd examples
python gross_relay.py --relay-repo ~/relay --p 0.005 --shots 200
python gross_tesseract.py --relay-repo ~/relay --p 0.005 --shots 200
python color_chromobius.py --relay-repo ~/relay --d 7 --p 0.002 --shots 2000
```

## Citation

```bibtex
@misc{tobias2026information,
  title         = {Information-Optimal Correlated Decoding of Quantum {LDPC} Codes},
  author        = {Tobias, Zac and Placke, Benedikt},
  year          = {2026},
  eprint        = {2612.29412},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```
