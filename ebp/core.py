"""Extrinsic belief propagation (EBP) on the mapping Tanner graph.

Equation, algorithm and section numbers refer to arXiv:2612.29412. The source DEM is a Stim detector error model. Only
one component of the target DEM is decoded (e.g. the X or Z component of a CSS code); P denotes the detectors of this
component and Q the remaining detectors. The map x = Az sends each source mechanism h to its image in the decoded
component, and source mechanisms with the same image are merged into a single target mechanism e. The static weights are
the marginals of the induced prior (Eq. 49). EBP replaces them, for each syndrome, by

    psi_e = m_{g_e -> x_e},        w_e = log(psi_e(0) / psi_e(1)),

the message from the map check g_e to the target mechanism x_e after T iterations of damped BP on the mapping Tanner
graph (Alg. 1). The check-to-variable messages are damped as in Eq. 41, with mu the log-likelihood ratio of a message:
mu <- alpha * mu_old + (1 - alpha) * mu_new. The first iteration is not damped.

The mapping Tanner graph used here contains the target mechanisms and map checks of the decoded component only. The
detector checks in P act on the target mechanisms x, while those in Q act directly on the source mechanisms z, so the
weights incorporate information from the full syndrome. The full mapping Tanner graph of Sec. VI also includes the
target mechanisms and map checks of the other component; it represents the same posterior, but the weights after a
fixed number of iterations differ in general.

The reweighted target DEM can be passed to any decoder. Negative weights w_e < 0, i.e. psi_e(1) > 1/2, are treated
exactly by complementing the target mechanism (see `complement`).
"""
import numpy as np
import scipy.sparse as sp
import numba as nb
import stim

MAXLLR = 30.0


# ------------------------------------------------------------------------------------------- DEM tools
def dem_mats(dem: stim.DetectorErrorModel):
    """Undecomposed DEM -> H (detectors x mechanisms, csr), L (observables x mechanisms, csr), p (mechanisms)."""
    rows, cols, orows, ocols, p = [], [], [], [], []
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        j = len(p); p.append(ins.args_copy()[0]); dets, obs = set(), set()
        for t in ins.targets_copy():
            if t.is_relative_detector_id(): dets ^= {t.val}
            elif t.is_logical_observable_id(): obs ^= {t.val}
        rows += sorted(dets); cols += [j] * len(dets); orows += sorted(obs); ocols += [j] * len(obs)
    N = len(p)
    H = sp.csr_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(dem.num_detectors, N))
    L = sp.csr_matrix((np.ones(len(orows), np.uint8), (orows, ocols)), shape=(dem.num_observables, N))
    return H, L, np.array(p)


def merged_columns(H, L, rows, with_obs=True):
    """Project every source mechanism onto the detectors `rows` (re-indexed 0..len(rows)-1) and, optionally, the
    observables. Returns the target mechanisms `cols` [(dets, obs), ...], one per distinct projection, and the mapping A
    (source mechanism -> target mechanism, -1 if the projection is empty)."""
    Hc, Lc = sp.csc_matrix(H), sp.csc_matrix(L)
    pos = -np.ones(H.shape[0], np.int64); pos[rows] = np.arange(len(rows))
    key, cols, A = {}, [], -np.ones(H.shape[1], np.int64)
    for j in range(H.shape[1]):
        dz = pos[Hc.indices[Hc.indptr[j]:Hc.indptr[j + 1]]]; dz = tuple(sorted(dz[dz >= 0]))
        o = tuple(Lc.indices[Lc.indptr[j]:Lc.indptr[j + 1]]) if with_obs else ()
        if not dz and not o:
            continue
        if (dz, o) not in key:
            key[(dz, o)] = len(cols); cols.append((dz, o))
        A[j] = key[(dz, o)]
    return cols, A


# ------------------------------------------------------------------------------- sum-product BP (numba)
class _Graph:
    def __init__(self, H):
        H = sp.csr_matrix(H); H.sort_indices()
        self.chk_ptr = H.indptr.astype(np.int64); self.e_var = H.indices.astype(np.int64)
        self.e_chk = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr)).astype(np.int64)
        self.var_e = np.argsort(self.e_var, kind="stable").astype(np.int64)
        self.var_ptr = np.concatenate([[0], np.cumsum(np.bincount(self.e_var, minlength=H.shape[1]))]).astype(np.int64)


@nb.njit(cache=True)
def _sp_one(chk_ptr, e_var, var_ptr, var_e, prior, s, T, nu, mu, tv, pre, alpha):
    nC = len(chk_ptr) - 1; nV = len(var_ptr) - 1
    for k in range(len(e_var)):
        nu[k] = prior[e_var[k]]
    for t in range(T):
        for c in range(nC):                     # check -> variable (tanh rule, prefix/suffix products)
            a, b = chk_ptr[c], chk_ptr[c + 1]
            for k in range(a, b):
                x = min(max(nu[k], -MAXLLR), MAXLLR); tv[k] = np.tanh(0.5 * x)
            acc = -1.0 if s[c] else 1.0
            for k in range(a, b):
                pre[k] = acc; acc *= tv[k]
            acc = 1.0
            for k in range(b - 1, a - 1, -1):
                v = min(max(pre[k] * acc, -1 + 1e-15), 1 - 1e-15)
                new = 2.0 * np.arctanh(v)
                mu[k] = new if t == 0 else alpha * mu[k] + (1.0 - alpha) * new
                acc *= tv[k]
        for j in range(nV):                     # variable -> check
            tot = prior[j]
            for q in range(var_ptr[j], var_ptr[j + 1]):
                tot += mu[var_e[q]]
            for q in range(var_ptr[j], var_ptr[j + 1]):
                k = var_e[q]; nu[k] = tot - mu[k]


@nb.njit(parallel=True, cache=True)
def _sp_batch(chk_ptr, e_var, var_ptr, var_e, prior, SYN, T, gk, alpha):
    n = SYN.shape[0]; nE = len(e_var); EXT = np.zeros((n, len(gk)))
    for i in nb.prange(n):
        nu = np.zeros(nE); mu = np.zeros(nE); tv = np.zeros(nE); pre = np.zeros(nE)
        _sp_one(chk_ptr, e_var, var_ptr, var_e, prior, SYN[i], T, nu, mu, tv, pre, alpha)
        for m in range(len(gk)):
            EXT[i, m] = mu[gk[m]]
    return EXT


# ----------------------------------------------------------------------------------------------- EBP
class EBP:
    """EBP weights for the decoded component of the target DEM.

    Parameters
    ----------
    dem      : undecomposed source DEM (stim.DetectorErrorModel)
    rowsP    : indices of the detectors P (every observable flip must be detected in P)
    mats     : optional (H, L, p) to use as the source DEM instead of `dem` (e.g. a reduced DEM)
    cols     : optional order of the target mechanisms, a list of (P-detector tuple, observable tuple) with
               P detectors indexed within P; must contain every non-empty projection. Default: order of first
               appearance in the DEM.

    Attributes: cols (target mechanisms), pm (static weights, Eq. 49), HP (P detectors x target mechanisms, csc), LP.
    """

    def __init__(self, dem, rowsP, cols=None, mats=None):
        H, L, p = dem_mats(dem) if mats is None else mats
        self.N = N = H.shape[1]; self.nO = L.shape[0]
        self.rowsP = np.asarray(rowsP, np.int64)
        self.rowsQ = np.setdiff1d(np.arange(H.shape[0]), self.rowsP)
        nP, nQ = len(self.rowsP), len(self.rowsQ)
        c0, A0 = merged_columns(H, L, self.rowsP, with_obs=True)
        if cols is None:
            self.cols, A = c0, A0
        else:
            idx = {tuple(map(tuple, k)): m for m, k in enumerate(cols)}
            assert set(idx) >= set(c0), "the given column order misses projections of the DEM"
            self.cols = [tuple(map(tuple, k)) for k in cols]
            A = np.array([idx[c0[a]] if a >= 0 else -1 for a in A0], np.int64)
        assert all(len(dz) for dz, _ in self.cols), "an observable flip is not detected in P"
        M = self.M = len(self.cols); t = 1 - 2 * p
        prod = np.ones(M); np.multiply.at(prod, A[A >= 0], t[A >= 0]); self.pm = (1 - prod) / 2
        self.HP = sp.csc_matrix((np.ones(sum(len(dz) for dz, _ in self.cols), np.uint8),
                                 ([x for dz, _ in self.cols for x in dz], [m for m, (dz, _) in enumerate(self.cols) for _ in dz])),
                                shape=(nP, M))
        self.LP = np.zeros((self.nO, M), np.uint8)
        for m, (_, os_) in enumerate(self.cols):
            for o in os_: self.LP[o, m] = 1
        # mapping Tanner graph. rows: detector checks P (on x) | detector checks Q (on z) | map checks g_e (on z and x_e)
        HPo, HQ = self.HP.tocoo(), H[self.rowsQ].tocoo(); js = np.flatnonzero(A >= 0)
        r = np.concatenate([HPo.row, HQ.row + nP, nP + nQ + A[js], nP + nQ + np.arange(M)])
        c = np.concatenate([HPo.col + N, HQ.col, js, N + np.arange(M)])
        G = self.G = _Graph(sp.csr_matrix((np.ones(len(r), np.uint8), (r, c)), shape=(nP + nQ + M, N + M)))
        self.prior = np.concatenate([np.log((1 - p) / p), np.zeros(M)])      # target mechanisms: flat prior
        gk = np.empty(M, np.int64)                                            # BP edge (g_e, x_e)
        for m in range(M):
            v, g = N + m, nP + nQ + m; es = G.var_e[G.var_ptr[v]:G.var_ptr[v + 1]]
            gk[m] = [k for k in es if G.e_chk[k] == g][0]
        self.gk = gk

    def llrs(self, det, T=5, alpha=0.5):
        """EBP weights w_e = log(psi_e(0)/psi_e(1)) for every shot: det (shots x all detectors) -> (shots x M)."""
        det = np.atleast_2d(np.asarray(det, np.uint8))
        syn = np.concatenate([det[:, self.rowsP], det[:, self.rowsQ], np.zeros((len(det), self.M), np.uint8)], 1)
        G = self.G
        return _sp_batch(G.chk_ptr, G.e_var, G.var_ptr, G.var_e, self.prior, np.ascontiguousarray(syn), T, self.gk, alpha)

    def priors(self, det, T=5, alpha=0.5):
        """EBP weights as probabilities psi_e(1) (shots x M)."""
        return 1.0 / (1.0 + np.exp(np.clip(self.llrs(det, T, alpha), -MAXLLR, MAXLLR)))

    def target_dem(self, pr, coords=None):
        """Decoded component of the target DEM with weights pr = psi_e(1) (all < 1/2, see `complement`). coords: optional detector
        coordinates (list indexed by P position), needed e.g. by Chromobius."""
        out = stim.DetectorErrorModel()
        for m, (dz, os_) in enumerate(self.cols):
            out.append("error", float(pr[m]), [stim.target_relative_detector_id(x) for x in dz] +
                       [stim.target_logical_observable_id(o) for o in os_])
        for i in range(len(self.rowsP)):
            out.append("detector", [] if coords is None else [float(v) for v in coords[i]], [stim.target_relative_detector_id(i)])
        return out

    def complement(self, pr, sP):
        return complement(self.HP, self.LP, pr, sP)


def complement(HP, LP, pr, sP, eps=1e-12):
    """Exact treatment of negative weights w_e < 0, i.e. psi_e(1) > 1/2: replace x_e by 1 - x_e for every such target mechanism.
    Returns (probabilities all <= 1/2, shifted target syndrome on P, observable offset to XOR onto the decoder's prediction)."""
    pr = np.clip(pr, eps, 1 - eps); flip = pr > 0.5; pr = np.where(flip, 1 - pr, pr)
    s = (np.asarray(sP, np.int64) + np.asarray(HP[:, flip].sum(1)).ravel()) % 2
    obs0 = (LP[:, flip].sum(1) % 2).astype(np.uint8)
    return pr, s.astype(np.uint8), obs0
