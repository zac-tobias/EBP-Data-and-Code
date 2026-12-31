# Extrinsic belief propagation (EBP) for the gross code and the colour code

Code accompanying Z. Tobias and B. Placke, *Information-Optimal Correlated Decoding of Quantum LDPC Codes*,
[arXiv:2612.29412](https://arxiv.org/abs/2612.29412) (2026), containing the numerical results
for the superdense colour code with Chromobius (Fig. 5) and the gross code with Relay-BP and Tesseract (Fig. 6).

## Extrinsic BP reweighting

A DEM map takes the source DEM $(H, p, L)$ onto a simpler target DEM $(\tilde H, \psi, \tilde L)$, such that a source error
configuration $z$ maps onto a target error configuration $x = Az$ and a source syndrome $s$ onto a target syndrome
$\tilde s = Bs$ (Sec. II of the paper). For a CSS code, splitting the decoding problem gives a target DEM with disjoint
X and Z components. This discards correlations between error mechanisms. The static weights commonly used in practice,
i.e. the marginals $\psi_e(1) = \Phi(x_e = 1)$ of the induced prior (Eq. 49), do not depend on the syndrome and cannot
capture them.

Extrinsic belief propagation (EBP) is a preprocessing scheme that instead approximates the information-optimal weights
for each syndrome, using BP on the mapping Tanner graph (Sec. IV). This graph contains the source mechanisms $z_h$, with
prior probabilities $p_h$, and the target mechanisms $x_e$, with flat priors, connected by map checks

$$
g_e:\quad x_e \oplus \bigoplus_{h:\,A_{eh}=1} z_h = 0
$$

and by the detector checks. After $T$ iterations of BP, with the check-to-variable messages damped with damping factor
$\alpha$ (Eq. 41), the weights are the messages from the map checks to the target mechanisms (Alg. 1),

$$
\hat\psi_e = m^{(T)}_{g_e \to x_e}, \qquad w_e = \log\frac{\hat\psi_e(0)}{\hat\psi_e(1)}.
$$

These carry only the extrinsic information about $x_e$, which the target decoder cannot obtain on its own. Only the
weights of the target DEM are modified, leaving the subsequent decoding algorithm unchanged.

### Implementation

Only one component of the target DEM is decoded: the X component for the colour code and the Z component for the gross
code. In the code, `P` denotes the detectors of this component and `Q` the remaining detectors. Source mechanisms with
the same image in the decoded component are merged into a single target mechanism.

The mapping Tanner graph is constructed with the target mechanisms and map checks of the decoded component only. The
detector checks in `P` act on the target mechanisms, as in Eq. 34, while those in `Q` act directly on the source
mechanisms. The resulting weights therefore incorporate information from the full syndrome. Including the target
mechanisms and map checks of the other component as well gives the full mapping Tanner graph described in Sec. VI. Both
graphs represent the same posterior over $z$ and the decoded target mechanisms, but they differ in their loop structure
and message schedule, so that the weights obtained after a fixed number of iterations differ in general.

```python
from ebp import EBP
E = EBP(dem, rowsP)                      # dem: source DEM (stim, not decomposed), rowsP: detectors P
w = E.llrs(det, T=5, alpha=0.5)          # weights w_e for each shot, (shots x target mechanisms)
psi = E.priors(det, T=5, alpha=0.5)      # the same weights as probabilities psi_e(1)
psi_i, sP, obs0 = E.complement(psi[i], det[i, rowsP])  # exact treatment of negative weights w_e < 0
target = E.target_dem(psi_i)             # reweighted target DEM for any decoder; XOR obs0 onto its prediction
```

## Contents

- `ebp/core.py`: DEM map, mapping Tanner graph, damped BP (numba) and the treatment of negative weights.
- `examples/gross_relay.py`: XZ Relay-BP and EBP XZ Relay-BP for the gross code (Relay-BP-5 settings of
  [arXiv:2506.01779](https://arxiv.org/abs/2506.01779)).
- `examples/gross_tesseract.py`: XZ Tesseract and EBP XZ Tesseract for the gross code (long-beam settings of
  [arXiv:2503.10988](https://arxiv.org/abs/2503.10988)).
- `examples/color_chromobius.py`: Chromobius and EBP-Chromobius for the superdense colour code of
  [arXiv:2312.08813](https://arxiv.org/abs/2312.08813).
- `examples/chromo_drop.py`: Python port of the error decomposition in Chromobius, used to identify the mechanisms it
  cannot decompose into its matching graphs and discards by default. Removing these gives a reduced DEM, which is taken
  as the source DEM.
- `examples/common.py`: circuit loading and selection of the detectors `P`.
- `data/`: numbers of shots and logical failures for the figures below.

## Numerical results

All results are for memory experiments under uniform circuit-level depolarising noise, with a damping factor of
$\alpha = 0.5$.

| Data | Figure | Experiment | Rounds | Decoders | $T$ |
|---|---|---|---|---|---|
| `fig5_color_chromobius.csv` | Fig. 5 | superdense colour code, X-memory | $d$ | Chromobius, EBP-Chromobius | 20 |
| `fig6a_gross_relay_bp.csv` | Fig. 6(a) | gross code, Z-memory | 12 | XZ Relay-BP, EBP XZ Relay-BP | 5 |
| `fig6b_gross_tesseract.csv` | Fig. 6(b) | gross code, Z-memory | 12 | XZ Tesseract, EBP XZ Tesseract | 5 |

A shot is counted as successful only if all logical observables are decoded correctly. The decoders in each row of a file
are compared on the same set of shots, and the `only_*` columns count the shots on which only one of the two fails. The
column `fails_chromobius_P_static` refers to Chromobius on the decoded component with static weights, which is not shown
in Fig. 5. The XYZ Relay-BP data in Fig. 6(a) are taken from the
[Relay-BP repository](https://github.com/trmue/relay) and are not included here.

## Running the examples

The code requires Python 3.10+, `numpy`, `scipy`, `numba` and `stim`; the examples additionally require `relay_bp`,
`beliefmatching`, `tesseract_decoder` and `chromobius`. The circuits are those provided in the test data of the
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
