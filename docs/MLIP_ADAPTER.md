# Pluggable Localhost MLIP HTTP/JSON Adapter

`eutactic` couples a calibrated ~300–1,500 atom active tool-tip + workpiece sub-box (with boundary harmonic springs matched to the M4 hexapod arm's `6×6` stiffness tensor) to either:

1. **Local LAMMPS `AIREBO`** (`CH.airebo`, zero GPU or Python dependency), or
2. **Any external Machine-Learned Interatomic Potential (MLIP)** — such as **MACE-OFF23 / MACE-MP-0**, **ORB-v2/v3**, **Meta UMA**, **SevenNet**, or **NequIP** — served over a minimal localhost HTTP/1.1 JSON endpoint.

By default, `MlipHttpClient` only permits loopback hosts (`127.0.0.1`, `localhost`, `::1`). To target a remote workstation GPU (e.g. a dedicated RTX 5090 box), forward the port over SSH (`ssh -L 8765:127.0.0.1:8765 <host>`) and point `eutactic` at `http://127.0.0.1:8765/evaluate`.

---

## HTTP Protocol

### `GET /health`

```json
{
  "status": "ok",
  "model_name": "mace-off23-medium"
}
```

### `POST /evaluate`

**Request (`application/json`):**

```json
{
  "elements": ["C", "C", "H"],
  "atomic_numbers": [6, 6, 1],
  "positions_angstrom": [[0.0, 0.0, 0.0], [1.54, 0.0, 0.0], [2.1, 0.9, 0.0]],
  "cell_angstrom": [[24.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 24.0]],
  "pbc": [false, false, false]
}
```

**Response (`200 OK`, `application/json`):**

```json
{
  "energy_ev": -2841.35,
  "forces_ev_per_angstrom": [[0.01, -0.02, 0.04], ...],
  "model_name": "mace-off23-medium",
  "stress_ev_per_a3": null
}
```

`forces_ev_per_angstrom` must have the exact same length and atom ordering as `positions_angstrom`, in `eV / Å` (`F = -∇E`).

---

## Built-In Apache-2.0 GPU Server (`training/serve_mlip.py`)

`eutactic` ships a ready-to-run localhost HTTP/1.1 server backed by **`orb-v3-conservative-inf-omat`** (`Apache-2.0`, OMat24 `CC-BY-4.0`) + analytical **PBE-D3(BJ)** dispersion (`AlchemiDFTD3`), including a startup warmup evaluation so Torch/Warp JIT compilation finishes before the first client request arrives:

```bash
# Start the local GPU MLIP server (binds 127.0.0.1:8765 by default)
training/.venv/bin/python training/serve_mlip.py --port 8765

# M5b: Calibrated multiscale reactive sub-box (H-abstraction or C2 deposition)
cargo run --release -p eutactic-cad --bin eutactic -- \
  reactive-subbox --scenario h-abstraction --backend mlip \
  --mlip-url http://127.0.0.1:8765/evaluate

# M10: Full 5-stroke diamond (100) dimer growth using true Germanium DCB6Ge + GeH3 tooltips
cargo run --release -p eutactic-cad --bin eutactic -- \
  mechanosynth --preset diamond-100-seed --sequence grow-dimer \
  --backend mlip --ge-tips --mlip-url http://127.0.0.1:8765/evaluate

# M12: Additive Nanofactory live motif verification with real Germanium tooltips
cargo run --release -p eutactic-cad --bin eutactic -- \
  factory --target stepped-anvil --backend mlip --ge-tips \
  --mlip-url http://127.0.0.1:8765/evaluate --cache-out ./motif_cache_orb3.json
```

`run_mlip_reactive_subbox` integrates the coupled reactive sub-box with a Stage 0 overdamped pre-quench followed by deterministic BAOAB Langevin MD under calibrated anisotropic per-atom Stewart-Platform harmonic boundary springs—matching `run_lammps_reactive_subbox`'s coupled Hamiltonian while unlocking heteroatomic Germanium (`DCB6Ge` / `GeH₃`) tooltip chemistry that `CH.airebo` cannot simulate.

---

## Custom Python Server Template (Any ASE Calculator)

Any ASE-compatible calculator (ORB, MACE, UMA, SevenNet) can be exposed to `eutactic` in ~35 lines of standard-library Python:

```python
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
from ase import Atoms
from mace.calculators import mace_off  # or ORBCalculator / FAIRChemCalculator

MODEL_NAME = "mace-off23-medium"
CALC = mace_off(model="medium", device="cuda")

class MlipHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "model_name": MODEL_NAME})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length))
        atoms = Atoms(
            symbols=req["elements"],
            positions=np.asarray(req["positions_angstrom"], dtype=np.float64),
            cell=np.asarray(req["cell_angstrom"], dtype=np.float64),
            pbc=req["pbc"],
        )
        atoms.calc = CALC
        self._send(200, {
            "energy_ev": float(atoms.get_potential_energy()),
            "forces_ev_per_angstrom": atoms.get_forces().tolist(),
            "model_name": MODEL_NAME,
            "stress_ev_per_a3": None,
        })

if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8765), MlipHandler).serve_forever()
```
