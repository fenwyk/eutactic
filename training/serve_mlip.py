#!/usr/bin/env python3
"""
Localhost HTTP/1.1 JSON MLIP server for `eutactic` backed by `orb-v3-conservative-inf-omat`
(Apache-2.0, trained on CC-BY-4.0 OMat24) + analytical PBE-D3(BJ) dispersion (`AlchemiDFTD3`).

Protocol (`docs/MLIP_ADAPTER.md` / `eutactic-phys::mlip_client`):
  - `GET  /health`   -> `{"status": "ok", "model_name": "...", "device": "...", "evals": N}`
  - `POST /evaluate` -> `MlipEvaluateRequest` JSON -> `MlipEvaluateResponse` JSON

Example:
  training/.venv/bin/python training/serve_mlip.py --port 8765

License: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms

# Allow importing `label_orb3_d3` whether invoked from repo root or `training/`.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from label_orb3_d3 import TEACHER_LABEL, build_teacher_calculator, find_cached_orb_weights


class HybridDeltaWrapper:
    """Adds a trained Δ-hybrid-DFT correction (e.g. UKS wB97M-D3(BJ) - ORB-v3) to ORB-v3."""

    def __init__(self, ereact_path: Path, device: str) -> None:
        import torch
        from train_reactive_mechanosynth_cuda import (
            D_ENV,
            R_CUT_ENV,
            R_CUT_S2,
            SPECIES_MAP,
            ReactiveAceTorch,
            S,
            build_directed_edges_np,
            eval_pair_np,
            load_ereact_into_model,
        )

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.species_map = SPECIES_MAP
        self.r_cut_env = R_CUT_ENV
        self.r_cut_s2 = R_CUT_S2
        self.build_edges = build_directed_edges_np
        self.eval_pair = eval_pair_np
        self.model = ReactiveAceTorch(np.zeros((S, D_ENV)), np.ones((S, D_ENV))).to(self.device)
        self.e0, self.pw = load_ereact_into_model(ereact_path, self.model, self.device)
        self.model.eval()
        self.path = ereact_path

    def evaluate(self, elements: list[str], positions: np.ndarray) -> tuple[float, np.ndarray]:
        if not all(el in self.species_map for el in elements):
            return 0.0, np.zeros_like(positions)
        sp = np.array([self.species_map[s] for s in elements], dtype=np.int64)
        ep, fp = self.eval_pair(positions, sp, self.e0, self.pw)
        esrc, edst, _ = self.build_edges(positions, self.r_cut_env)
        ssrc, sdst, _ = self.build_edges(positions, self.r_cut_s2)
        pt = self.torch.tensor(positions, dtype=self.torch.float32, device=self.device, requires_grad=True)
        spt = self.torch.tensor(sp, dtype=self.torch.long, device=self.device)
        ea = self.model.forward_per_atom_energy(
            pt,
            spt,
            self.torch.tensor(esrc, dtype=self.torch.long, device=self.device),
            self.torch.tensor(edst, dtype=self.torch.long, device=self.device),
            self.torch.tensor(ssrc, dtype=self.torch.long, device=self.device),
            self.torch.tensor(sdst, dtype=self.torch.long, device=self.device),
            qat=False,
        )
        esum = ea.sum()
        fa = -self.torch.autograd.grad(esum, pt)[0].detach().cpu().numpy()
        return float(ep + esum.item()), fp + fa


def build_calculator(device: str, precision: str, use_d3: bool) -> tuple[Any, str]:
    """Construct an ASE calculator for ORB-v3 conservative (+ optional PBE-D3(BJ))."""
    if use_d3:
        calc = build_teacher_calculator(device=device, precision=precision)
        return calc, TEACHER_LABEL

    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator

    cached = find_cached_orb_weights()
    if cached is not None:
        print(f"Using cached ORB-v3 checkpoint: {cached}", flush=True)
        orbff, adapter = pretrained.orb_v3_conservative_inf_omat(
            weights_path=cached, device=device, precision=precision
        )
    else:
        orbff, adapter = pretrained.orb_v3_conservative_inf_omat(
            device=device, precision=precision
        )
    return ORBCalculator(orbff, atoms_adapter=adapter, device=device), "orb-v3-conservative-inf-omat"


def warmup_calculator(calc: Any) -> float:
    """Run a small C/H/Ge cluster eval to trigger Torch/Warp JIT before serving HTTP traffic."""
    t0 = time.perf_counter()
    atoms = Atoms(
        symbols=["C", "C", "Ge", "H", "H", "H", "H", "H"],
        positions=np.array(
            [
                [0.00, 0.00, 0.00],
                [1.54, 0.00, 0.00],
                [0.77, 1.80, 0.00],
                [-0.63, -0.63, 0.63],
                [-0.63, -0.63, -0.63],
                [2.17, -0.63, 0.63],
                [2.17, -0.63, -0.63],
                [0.77, 3.33, 0.00],
            ],
            dtype=np.float64,
        ),
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=[False, False, False],
    )
    atoms.calc = calc
    e = float(atoms.get_potential_energy())
    f = np.asarray(atoms.get_forces(), dtype=np.float64)
    if not math.isfinite(e) or not np.all(np.isfinite(f)):
        raise RuntimeError("Warmup evaluation returned non-finite energy or forces")
    return (time.perf_counter() - t0) * 1000.0


class MlipServerState:
    def __init__(
        self,
        calc: Any,
        model_name: str,
        device: str,
        quiet: bool,
        hybrid_delta: HybridDeltaWrapper | None = None,
    ) -> None:
        self.calc = calc
        self.model_name = model_name
        self.device = device
        self.quiet = quiet
        self.hybrid_delta = hybrid_delta
        self.eval_count = 0
        self.total_eval_ms = 0.0

    def evaluate(self, req: dict[str, Any]) -> dict[str, Any]:
        elements = req["elements"]
        positions = np.asarray(req["positions_angstrom"], dtype=np.float64)
        cell = np.asarray(req["cell_angstrom"], dtype=np.float64)
        pbc = [bool(x) for x in req.get("pbc", [False, False, False])]

        if positions.ndim != 2 or positions.shape[1] != 3 or len(elements) != positions.shape[0]:
            raise ValueError(
                f"Shape mismatch: {len(elements)} elements vs positions shape {positions.shape}"
            )
        if not np.all(np.isfinite(positions)):
            raise ValueError("Non-finite atomic positions in request")

        t0 = time.perf_counter()
        atoms = Atoms(symbols=elements, positions=positions, cell=cell, pbc=pbc)
        atoms.calc = self.calc
        energy_ev = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), dtype=np.float64)
        if self.hybrid_delta is not None:
            de_ev, df_ev_a = self.hybrid_delta.evaluate(elements, positions)
            energy_ev += de_ev
            forces = forces + df_ev_a
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not math.isfinite(energy_ev) or not np.all(np.isfinite(forces)):
            raise RuntimeError("MLIP backend produced non-finite energy or forces")

        self.eval_count += 1
        self.total_eval_ms += elapsed_ms
        if not self.quiet and (self.eval_count <= 5 or self.eval_count % 25 == 0):
            avg_ms = self.total_eval_ms / self.eval_count
            print(
                f"[eval #{self.eval_count}] {len(elements)} atoms | E={energy_ev:.4f} eV | "
                f"{elapsed_ms:.1f} ms (avg {avg_ms:.1f} ms)",
                flush=True,
            )

        return {
            "energy_ev": energy_ev,
            "forces_ev_per_angstrom": forces.tolist(),
            "model_name": self.model_name,
            "stress_ev_per_a3": None,
        }


def make_handler(state: MlipServerState) -> type[BaseHTTPRequestHandler]:
    class MlipHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy per-request stderr access logs; timing is logged by MlipServerState.
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/health"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_name": state.model_name,
                        "device": state.device,
                        "evals": state.eval_count,
                    },
                )
            else:
                self._send_json(404, {"error": f"unknown route '{self.path}'"})

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/evaluate"):
                self._send_json(404, {"error": f"unknown route '{self.path}'"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"malformed request JSON: {exc}"})
                return

            try:
                resp = state.evaluate(req)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"error": f"evaluation failed: {exc}"})
                return

            self._send_json(200, resp)

    return MlipHandler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve ORB-v3 conservative + PBE-D3(BJ) over localhost HTTP/1.1 JSON for eutactic."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--device", default="cuda", help="Torch device: cuda or cpu (default: cuda)")
    parser.add_argument(
        "--precision",
        default="float32-high",
        choices=["float32-high", "float32-highest", "float64"],
        help="ORB-v3 floating-point precision (default: float32-high)",
    )
    parser.add_argument(
        "--no-d3",
        action="store_true",
        help="Disable analytical PBE-D3(BJ) dispersion correction",
    )
    parser.add_argument(
        "--hybrid-delta",
        default=None,
        help="Optional .ereact Δ-hybrid-DFT correction pack (adds ΔE, ΔF on {C,H,Ge})",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress periodic eval timing logs")
    args = parser.parse_args()

    print(
        f"Loading {TEACHER_LABEL if not args.no_d3 else 'orb-v3-conservative-inf-omat'} "
        f"on {args.device} ({args.precision})...",
        flush=True,
    )
    calc, model_name = build_calculator(args.device, args.precision, use_d3=not args.no_d3)
    hybrid_delta: HybridDeltaWrapper | None = None
    if args.hybrid_delta:
        hybrid_delta = HybridDeltaWrapper(Path(args.hybrid_delta), args.device)
        model_name = f"{model_name} + delta(UKS wB97M-D3(BJ)/def2-SVP)"
        print(f"Loaded hybrid-DFT Δ-correction: {args.hybrid_delta}", flush=True)
    warmup_ms = warmup_calculator(calc)
    print(f"Warmup eval complete in {warmup_ms:.1f} ms.", flush=True)

    state = MlipServerState(
        calc=calc,
        model_name=model_name,
        device=args.device,
        quiet=args.quiet,
        hybrid_delta=hybrid_delta,
    )
    server = HTTPServer((args.host, args.port), make_handler(state))

    def _handle_sig(_signum: int, _frame: Any) -> None:
        print(
            f"\nShutting down after {state.eval_count} evaluations "
            f"(avg {state.total_eval_ms / max(state.eval_count, 1):.1f} ms).",
            flush=True,
        )
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print(f"Serving {model_name} at http://{args.host}:{args.port}/evaluate", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
