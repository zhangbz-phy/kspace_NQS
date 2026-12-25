"""Building blocks of the archived, unnormalized momentum pairing wavefunction."""
from pathlib import Path
import numpy as np


class PairState:
    def __init__(self, filename):
        with np.load(Path(filename), allow_pickle=False) as data:
            self.table = data["table"]
            self.weights = data["chars"]
            self.filters = data["filters"]
            self.contrast = data["contrast"]
            self.coefficients = data["c"]
        self.n = self.table.shape[-1]
        self.L = int(np.sqrt(self.n))
        sites = np.arange(self.n)
        xy = np.column_stack((sites % self.L, sites // self.L))
        self.plane = np.exp(-2j * np.pi * (xy @ xy.T) / self.L) / self.L
        cos = np.cos(2 * np.pi * xy / self.L)
        self.dispersion = np.stack((-2 * cos.sum(1), -np.sqrt(8) * cos.prod(1)))

    def sites(self, indices):
        x = np.asarray(indices)
        if (x.shape != (self.n // 2,) or x.dtype.kind not in "iu"
                or np.any(x >= self.n) or np.any(x < 0) or np.any(x[1:] <= x[:-1])):
            raise ValueError("Expected sorted distinct half-filled indices for one spin.")
        return x

    def filter(self, up, down):
        occupied = np.r_[self.sites(up), self.sites(down)]
        q = (self.L // 2) * (self.L + 1)
        contrast = np.count_nonzero(occupied == 0) - np.count_nonzero(occupied == q)
        energies = self.dispersion[:, occupied].sum(1)
        return self.coefficients @ np.exp(-self.filters @ energies + self.contrast * contrast)

    def hidden_amplitude(self, up_sites):
        up = self.sites(up_sites)
        down = np.setdiff1d(np.arange(self.n), up, assume_unique=True)
        return self.weights @ np.linalg.det(self.table[:, up[:, None], down]) / len(self.weights)

    def summand(self, up_k, down_k, up_sites):
        """One term of the hidden sum, including G; summing all terms gives Psi."""
        u, d, sites = map(self.sites, (up_k, down_k, up_sites))
        other = np.setdiff1d(np.arange(self.n), sites, assume_unique=True)
        return (self.filter(u, d) * self.hidden_amplitude(sites)
                * np.linalg.det(self.plane[np.ix_(u, sites)])
                * np.linalg.det(self.plane[np.ix_(d, other)]))
