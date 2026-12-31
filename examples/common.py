"""Helpers shared by the examples: circuits from the Relay-BP repository's test data and selection of the detectors P."""
import glob, os, sys
import numpy as np
import stim


def relay_circuit(relay_repo, family, basis, p, d=None):
    """Circuits shipped with https://github.com/trmue/relay (tests/testdata):
    family 'gross' -> bicycle_bivariate_144_12_12 (12 rounds); 'color' -> superdense colour code (d rounds)."""
    td = os.path.join(os.path.expanduser(relay_repo), "tests", "testdata")
    if family == "gross":
        pat = os.path.join(td, "bicycle_bivariate", f"*bicycle_bivariate_144_12_12_memory_{basis},*error_rate={p},*")
    else:
        pat = os.path.join(td, "color", f"circuit=superdense_color_code_memory_{basis},distance={d},rounds={d},error_rate={p},*")
    fs = glob.glob(pat)
    if len(fs) != 1:
        sys.exit(f"expected one circuit for {pat}, found {fs}")
    return stim.Circuit.from_file(fs[0])


def memory_basis_rows(circuit, basis, relay_repo):
    """Detectors of the memory basis (they detect every error that flips the memory observables), selected with
    the Relay-BP repository's own filter, as in the split X/Z decoding of the Relay-BP paper."""
    sys.path.insert(0, os.path.join(os.path.expanduser(relay_repo), "tests"))
    from testdata.utils import filter_detectors_by_basis
    fc = filter_detectors_by_basis(circuit, basis)
    full = {tuple(v): k for k, v in circuit.get_detector_coordinates().items()}
    fco = fc.get_detector_coordinates()
    return np.array(sorted(full[tuple(fco[k])] for k in range(fc.num_detectors))), fc


def paired(fa, fb):
    """Failures of a and b, shots where only a / only b fails."""
    return int(fa.sum()), int(fb.sum()), int((fa & ~fb).sum()), int((fb & ~fa).sum())
