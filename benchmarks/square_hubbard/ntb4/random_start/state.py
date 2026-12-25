"""Read normalized amplitudes of the three frozen 64-determinant checkpoints."""
import json
import sys
from itertools import combinations
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


class RandomState:
    def __init__(self, step=385):
        self.projected = step == 385
        if self.projected:
            with np.load(HERE / "projected_385_A1_S0.npz", allow_pickle=False) as archive:
                self.keys = archive["keys"]
                self.values = archive["amplitudes"]
            self.rank = {row: i for i, row in enumerate(combinations(range(16), 8))}
            x, y = np.arange(16) % 4, np.arange(16) // 4
            self.maps = [(a % 4) + 4 * (b % 4) for a, b in
                         ((x,y),(-y,x),(-x,-y),(y,-x),(-x,y),(x,-y),(y,x),(-y,-x))]
        elif step in (0, 20000):
            import torch
            sys.path.insert(0, str(HERE.parent))
            from ntb import NTB
            self.model = NTB(32, 16, 64).eval()
            self.model.load_state_dict(torch.load(HERE / f"step_{step}.pt", map_location="cpu", weights_only=True))
            report = json.loads((HERE / "projected_385_audit.json").read_text())
            self.norm = report["vmc_raw_norm"][str(step)]
        else:
            raise ValueError("Choose step 0, 20000, or 385 (after projection).")

    def __call__(self, up, down):
        rows = np.asarray([up, down])
        if (rows.shape != (2, 8) or rows.dtype.kind not in "iu" or np.any(rows > 15)
                or np.any(rows < 0) or np.any(rows[:, 1:] <= rows[:, :-1])):
            raise ValueError("Expected two sorted lists of eight distinct momenta in 0..15.")
        if (rows % 4).sum() % 4 or (rows // 4).sum() % 4:
            return 0j
        if not self.projected:
            import torch
            occ = torch.tensor(np.r_[rows[0], rows[1] + 16], dtype=torch.long)
            with torch.no_grad():
                return complex(self.model(occ[None]).item()) / self.norm
        best = None
        for perm in self.maps:
            moved = perm[rows]
            u, d = np.sort(moved, axis=1)
            key = self.rank[tuple(u)] * len(self.rank) + self.rank[tuple(d)]
            if best is None or key < best:
                best = key
                inversions = sum((moved[:, i, None] > moved[:, i+1:]).sum() for i in range(7))
                sign = 1 - 2 * (int(inversions) % 2)
        i = np.searchsorted(self.keys, best)
        if self.keys[i] != best:
            raise ValueError("Missing orbit in checkpoint.")
        return sign * complex(self.values[i])
