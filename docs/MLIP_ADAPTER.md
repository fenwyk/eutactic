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

## Reference Python Server (ASE + MACE-OFF23)

Any ASE-compatible calculator (MACE, ORB, UMA, SevenNet) can be exposed to `eutactic` in ~35 lines of standard-library Python:

```python
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
from ase import Atoms
from mace.calculators import mace_off  # or ORBCalculator / FAIRChemCalculator

MODEL_NAME = "mace-off23-medium"
CALC = mace_off(model="medium", device="cuda")

class MlipHandler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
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

Then run `eutactic` headlessly or from the **Reactive Sub-Box** drawer tab:

```bash
cargo run --release -p eutactic-cad --bin eutactic -- \
  reactive-subbox --scenario c2-deposition --backend mlip \
  --mlip-url http://127.0.0.1:8765/evaluate
```
