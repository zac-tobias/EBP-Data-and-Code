"""Exact Python port of Chromobius's error decomposition (graph/collect_atomic_errors.cc,
graph/collect_composite_errors.cc) to identify the error mechanisms it discards
(drop_mobius_errors_involving_remnant_errors = true, the default).

errors: list of (sorted detector list, obs mask); colour[d] in {1,2,3} (R,G,B charge), basis[d] in {0,1}.
Returns a boolean array: True = Chromobius discards this error mechanism (or cannot decompose it).
"""
import numpy as np

BND = 1 << 30


def key(*ds):
    ds = sorted(ds); return tuple(ds + [BND] * (3 - len(ds)))


def weight(k): return sum(x != BND for x in k)


def charge(k, colour):
    c = 0
    for x in k:
        if x != BND: c ^= colour[x]
    return c


def atom_of(dets, colour, basis):
    """extract_atomic_errors_from_dem_error_instruction_dets: key if shape is atomic, else None."""
    n = len(dets)
    if n == 1: return key(dets[0])
    if n == 2: return key(*dets) if basis[dets[0]] == basis[dets[1]] else None
    if n == 3:
        if charge(key(*dets), colour) == 0 and basis[dets[0]] == basis[dets[1]] == basis[dets[2]]: return key(*dets)
    return None


def _grow(e1, e2, colour, atoms, state):
    c1, c2 = e1 in atoms, e2 in atoms
    score = c1 + 2 * c2
    if score <= state[1]: return
    if score == 1 and weight(e2) == 3 and charge(e2, colour) != 0: return
    if score == 2 and weight(e1) == 3 and charge(e1, colour) != 0: return
    state[0] = e2 if c2 else e1; state[1] = score


def _decompose(dets, colour, atoms):
    NONE = (BND, BND, BND)
    if len(dets) <= 3 and len(dets) > 0:
        solo = key(*dets)
        if solo in atoms: return solo
    n = len(dets); st = [NONE, 0]; d = dets
    if n == 2:
        a = key(d[0]); return a if a in atoms else NONE
    if n == 3:
        for k1 in range(3):
            _grow(key(d[k1]), key(d[0 + (k1 <= 0)], d[1 + (k1 <= 1)]), colour, atoms, st)
        return st[0]
    if n == 4:
        for k1 in range(4):
            if st[1] >= 2: break
            for k2 in range(k1 + 1, 4):
                _grow(key(d[k1], d[k2]), key(d[0 + (k1 <= 0) + (k2 <= 1)], d[1 + (k1 <= 1) + (k2 <= 2)]), colour, atoms, st)
        for k1 in range(4):
            _grow(key(d[k1]), key(d[0 + (k1 <= 0)], d[1 + (k1 <= 1)], d[2 + (k1 <= 2)]), colour, atoms, st)
        return st[0]
    if n == 5:
        for k1 in range(5):
            if st[1] >= 2: break
            for k2 in range(k1 + 1, 5):
                _grow(key(d[k1], d[k2]), key(d[0 + (k1 <= 0) + (k2 <= 1)], d[1 + (k1 <= 1) + (k2 <= 2)], d[2 + (k1 <= 2) + (k2 <= 3)]),
                      colour, atoms, st)
        return st[0]
    if n == 6:
        for k1 in range(6):
            if st[1] >= 2: break
            for k2 in range(k1 + 1, 6):
                for k3 in range(k2 + 1, 6):
                    _grow(key(d[k1], d[k2], d[k3]),
                          key(d[0 + (k1 <= 0) + (k2 <= 1) + (k3 <= 2)], d[1 + (k1 <= 1) + (k2 <= 2) + (k3 <= 3)],
                              d[2 + (k1 <= 2) + (k2 <= 3) + (k3 <= 4)]), colour, atoms, st)
        return st[0]
    return NONE


def dropped_errors(errors, colour, basis):
    atoms = set()
    for dets, _ in errors:
        a = atom_of(dets, colour, basis)
        if a is not None: atoms.add(a)
    out = np.zeros(len(errors), bool)
    for i, (dets, _) in enumerate(errors):
        parts = [[x for x in dets if basis[x] == b] for b in (0, 1)]
        remnant = False
        for rep in range(3):
            for part in parts:
                if rep == 2:
                    a = atom_of(sorted(part), colour, basis)   # remnant: inserted even if already known
                    if a is not None: remnant = True
                    removed = a
                else:
                    removed = _decompose(part, colour, atoms)
                    removed = None if removed == (BND, BND, BND) else removed
                if removed is not None:
                    for x in removed:
                        if x == BND: continue
                        i2 = part.index(x); part[i2] = part[-1]; part.pop()   # C++ swap-with-back removal
        if remnant or any(parts): out[i] = True      # dropped (remnant) or undecomposable
    return out
