//! COOP/COEP-free dedicated module Web Worker transport bridge for `eutactic-app`.
//!
//! Serializes the unified `WorkerJob` / `WorkerPayload` protocol from `crate::worker` across
//! `postMessage` so CPU-intensive crystal builds, passivation, Atomic DRC/DFM, PMF sweeps, `6×6`
//! stiffness probes, modal extraction, offline neural mechanosynthesis, Factory verification, and
//! `Design Sweep` all run off the browser UI thread on static hosts (such as GitHub Pages) without
//! requiring `SharedArrayBuffer` or custom HTTP headers.

#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;

#[cfg(any(target_arch = "wasm32", test))]
use eutactic_core::MaterializeError;
#[cfg(any(target_arch = "wasm32", test))]
use serde::{Deserialize, Serialize};
#[cfg(any(target_arch = "wasm32", test))]
use web_time::Instant;

#[cfg(any(target_arch = "wasm32", test))]
use crate::worker::{WorkerJob, WorkerJobResult, WorkerPayload, execute_worker_job};

/// Request envelope transmitted to the Web Worker.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WasmWorkerRequest {
    /// Monotonic job ID used to discard stale completions.
    pub(crate) job_id: u64,
    /// Concrete job payload.
    pub(crate) job: WorkerJob,
}

/// Response envelope returned from the Web Worker back to the main browser thread.
#[cfg(any(target_arch = "wasm32", test))]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WasmWorkerResponse {
    /// Matching request job ID.
    pub(crate) job_id: u64,
    /// Worker-side execution time in milliseconds.
    pub(crate) elapsed_ms: f64,
    /// Completed payload or plain-language error string.
    pub(crate) outcome: Result<WorkerPayload, String>,
}

#[cfg(any(target_arch = "wasm32", test))]
impl WasmWorkerResponse {
    /// Converts a deserialized worker response into the standard `WorkerJobResult`.
    #[must_use]
    pub(crate) fn into_job_result(self) -> WorkerJobResult {
        WorkerJobResult {
            job_id: self.job_id,
            elapsed_ms: self.elapsed_ms,
            outcome: self.outcome.map_err(MaterializeError::InvalidParameters),
        }
    }
}

/// Executes one `WasmWorkerRequest` deterministically via the shared `execute_worker_job`
/// pipeline inside the Web Worker (or native unit tests).
#[cfg(any(target_arch = "wasm32", test))]
#[must_use]
pub(crate) fn execute_wasm_worker_request(req: WasmWorkerRequest) -> WasmWorkerResponse {
    let start = Instant::now();
    let job_id = req.job_id;
    let outcome = execute_worker_job(job_id, req.job, None, None).map_err(|e| e.to_string());
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    WasmWorkerResponse {
        job_id,
        elapsed_ms,
        outcome,
    }
}

/// Returns `true` when executing inside a browser `DedicatedWorkerGlobalScope` rather than a tab.
#[cfg(target_arch = "wasm32")]
#[must_use]
pub fn is_dedicated_worker() -> bool {
    use wasm_bindgen::JsCast;
    js_sys::global()
        .dyn_into::<web_sys::DedicatedWorkerGlobalScope>()
        .is_ok()
}

/// Installs the Web Worker message loop inside `DedicatedWorkerGlobalScope`.
#[cfg(target_arch = "wasm32")]
pub fn run_wasm_worker_entry() {
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Ok(scope) = js_sys::global().dyn_into::<web_sys::DedicatedWorkerGlobalScope>() else {
        return;
    };
    let scope_for_cb = scope.clone();
    let on_message =
        Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |ev: web_sys::MessageEvent| {
            let data = ev.data();
            let bytes = if let Ok(arr) = data.clone().dyn_into::<js_sys::Uint8Array>() {
                arr.to_vec()
            } else if let Ok(buf) = data.dyn_into::<js_sys::ArrayBuffer>() {
                js_sys::Uint8Array::new(&buf).to_vec()
            } else {
                return;
            };
            let req: WasmWorkerRequest = match serde_json::from_slice(&bytes) {
                Ok(r) => r,
                Err(_) => return,
            };
            let resp = execute_wasm_worker_request(req);
            if let Ok(encoded) = serde_json::to_vec(&resp) {
                let out_arr = js_sys::Uint8Array::from(encoded.as_slice());
                let transfer = js_sys::Array::of1(&out_arr.buffer());
                let _ = scope_for_cb.post_message_with_transfer(&out_arr, &transfer);
            }
        });
    scope.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
    on_message.forget();
}

/// Main-thread handle to the dedicated module Web Worker on `wasm32` with graceful sync fallback.
#[cfg(target_arch = "wasm32")]
pub(crate) struct WasmWorkerClient {
    worker: Option<web_sys::Worker>,
    ready: std::rc::Rc<std::cell::Cell<bool>>,
    failed: std::rc::Rc<std::cell::Cell<bool>>,
    pending_send: std::rc::Rc<RefCell<Option<WasmWorkerRequest>>>,
    completed: std::rc::Rc<RefCell<std::collections::VecDeque<WorkerJobResult>>>,
}

#[cfg(target_arch = "wasm32")]
impl WasmWorkerClient {
    /// Spawns the dedicated `./worker.js` module Web Worker and attaches response handlers.
    #[must_use]
    pub(crate) fn new(
        completed: std::rc::Rc<RefCell<std::collections::VecDeque<WorkerJobResult>>>,
    ) -> Self {
        use std::cell::Cell;
        use std::rc::Rc;
        use wasm_bindgen::JsCast;
        use wasm_bindgen::closure::Closure;

        let ready = Rc::new(Cell::new(false));
        let failed = Rc::new(Cell::new(false));
        let pending_send: Rc<RefCell<Option<WasmWorkerRequest>>> = Rc::new(RefCell::new(None));

        let Some((module_url, wasm_url)) = discover_wasm_asset_urls() else {
            failed.set(true);
            return Self {
                worker: None,
                ready,
                failed,
                pending_send,
                completed,
            };
        };

        let Some(worker_url) = resolve_relative_url("./worker.js") else {
            failed.set(true);
            return Self {
                worker: None,
                ready,
                failed,
                pending_send,
                completed,
            };
        };

        let opts = web_sys::WorkerOptions::new();
        opts.set_type(web_sys::WorkerType::Module);
        let Ok(worker) = web_sys::Worker::new_with_options(&worker_url, &opts) else {
            failed.set(true);
            return Self {
                worker: None,
                ready,
                failed,
                pending_send,
                completed,
            };
        };

        let ready_cb = Rc::clone(&ready);
        let failed_cb = Rc::clone(&failed);
        let pending_cb = Rc::clone(&pending_send);
        let completed_cb = Rc::clone(&completed);
        let worker_cb = worker.clone();
        let on_message =
            Closure::<dyn FnMut(web_sys::MessageEvent)>::new(move |ev: web_sys::MessageEvent| {
                let data = ev.data();
                if let Ok(arr) = data.clone().dyn_into::<js_sys::Uint8Array>() {
                    let bytes = arr.to_vec();
                    if let Ok(resp) = serde_json::from_slice::<WasmWorkerResponse>(&bytes) {
                        completed_cb.borrow_mut().push_back(resp.into_job_result());
                    }
                    return;
                }
                if js_sys::Reflect::get(
                    &data,
                    &wasm_bindgen::JsValue::from_str("__eutactic_worker_ready"),
                )
                .ok()
                .and_then(|v| v.as_bool())
                    == Some(true)
                {
                    ready_cb.set(true);
                    if let Some(win) = web_sys::window() {
                        let _ = js_sys::Reflect::set(
                            &win,
                            &wasm_bindgen::JsValue::from_str("__eutactic_worker_ready"),
                            &wasm_bindgen::JsValue::TRUE,
                        );
                    }
                    if let Some(req) = pending_cb.borrow_mut().take()
                        && !post_request(&worker_cb, &req)
                    {
                        failed_cb.set(true);
                        let resp = execute_wasm_worker_request(req);
                        completed_cb.borrow_mut().push_back(resp.into_job_result());
                    }
                    return;
                }
                if js_sys::Reflect::get(
                    &data,
                    &wasm_bindgen::JsValue::from_str("__eutactic_worker_error"),
                )
                .ok()
                .and_then(|v| v.as_string())
                .is_some()
                {
                    failed_cb.set(true);
                    if let Some(req) = pending_cb.borrow_mut().take() {
                        let resp = execute_wasm_worker_request(req);
                        completed_cb.borrow_mut().push_back(resp.into_job_result());
                    }
                }
            });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        on_message.forget();

        let failed_err = Rc::clone(&failed);
        let pending_err = Rc::clone(&pending_send);
        let completed_err = Rc::clone(&completed);
        let on_error = Closure::<dyn FnMut(web_sys::Event)>::new(move |_ev: web_sys::Event| {
            failed_err.set(true);
            if let Some(req) = pending_err.borrow_mut().take() {
                let resp = execute_wasm_worker_request(req);
                completed_err.borrow_mut().push_back(resp.into_job_result());
            }
        });
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        on_error.forget();

        let init_obj = js_sys::Object::new();
        let _ = js_sys::Reflect::set(
            &init_obj,
            &wasm_bindgen::JsValue::from_str("__eutactic_init_url"),
            &wasm_bindgen::JsValue::from_str(&module_url),
        );
        let _ = js_sys::Reflect::set(
            &init_obj,
            &wasm_bindgen::JsValue::from_str("__eutactic_wasm_url"),
            &wasm_bindgen::JsValue::from_str(&wasm_url),
        );
        if worker.post_message(&init_obj).is_err() {
            failed.set(true);
        }

        Self {
            worker: Some(worker),
            ready,
            failed,
            pending_send,
            completed,
        }
    }

    /// Sends `req` to the Web Worker (queuing during handshake, or falling back synchronously on failure).
    pub(crate) fn submit(&self, req: WasmWorkerRequest) {
        if self.failed.get() {
            let resp = execute_wasm_worker_request(req);
            self.completed
                .borrow_mut()
                .push_back(resp.into_job_result());
            return;
        }
        if !self.ready.get() {
            *self.pending_send.borrow_mut() = Some(req);
            return;
        }
        if let Some(ref worker) = self.worker {
            if !post_request(worker, &req) {
                self.failed.set(true);
                let resp = execute_wasm_worker_request(req);
                self.completed
                    .borrow_mut()
                    .push_back(resp.into_job_result());
            }
        } else {
            let resp = execute_wasm_worker_request(req);
            self.completed
                .borrow_mut()
                .push_back(resp.into_job_result());
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn post_request(worker: &web_sys::Worker, req: &WasmWorkerRequest) -> bool {
    let Ok(encoded) = serde_json::to_vec(req) else {
        return false;
    };
    let arr = js_sys::Uint8Array::from(encoded.as_slice());
    let transfer = js_sys::Array::of1(&arr.buffer());
    worker.post_message_with_transfer(&arr, &transfer).is_ok()
}

#[cfg(target_arch = "wasm32")]
fn resolve_relative_url(rel: &str) -> Option<String> {
    let base = web_sys::window()?.location().href().ok()?;
    let url = web_sys::Url::new_with_base(rel, &base).ok()?;
    Some(url.href())
}

#[cfg(target_arch = "wasm32")]
fn discover_wasm_asset_urls() -> Option<(String, String)> {
    use wasm_bindgen::JsCast;

    let doc = web_sys::window()?.document()?;
    let js_url = doc
        .query_selector(r#"link[rel="modulepreload"][href$=".js"]"#)
        .ok()
        .flatten()
        .and_then(|el| el.dyn_into::<web_sys::HtmlLinkElement>().ok())
        .map(|link| link.href())
        .filter(|h| !h.is_empty())?;
    let wasm_url = doc
        .query_selector(r#"link[rel="preload"][href$=".wasm"]"#)
        .ok()
        .flatten()
        .and_then(|el| el.dyn_into::<web_sys::HtmlLinkElement>().ok())
        .map(|link| link.href())
        .filter(|h| !h.is_empty())?;
    Some((js_url, wasm_url))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::worker::DeltaJobSpec;
    use eutactic_cad::{
        AssemblyRecipe, PresetParams, RecipeTemplate, SleeveBearingParams,
        default_machine_spec_for_preset,
    };

    #[test]
    fn wasm_worker_protocol_roundtrips_build_sweep_and_machine_envelope() {
        let req = WasmWorkerRequest {
            job_id: 7,
            job: WorkerJob::Build {
                params: PresetParams::SleeveBearing(SleeveBearingParams::default()),
                max_atoms: 200_000,
                delta: DeltaJobSpec::BundledAirebo,
            },
        };
        let encoded = serde_json::to_vec(&req).expect("serialize request");
        let decoded: WasmWorkerRequest = serde_json::from_slice(&encoded).expect("deserialize");
        let resp = execute_wasm_worker_request(decoded);
        assert_eq!(resp.job_id, 7);
        let resp_bytes = serde_json::to_vec(&resp).expect("serialize response");
        let resp_decoded: WasmWorkerResponse =
            serde_json::from_slice(&resp_bytes).expect("deserialize response");
        let job_res = resp_decoded.into_job_result();
        let built_assembly = match job_res.outcome {
            Ok(WorkerPayload::Built { output, .. }) => {
                assert!(output.assembly.atoms.len() > 1_000);
                assert_eq!(output.drc.error_count, 0);
                output.assembly
            }
            other => panic!("unexpected outcome: {other:?}"),
        };

        // Verify newly offloaded SweptDrcMachine job round-trips through the Web Worker protocol.
        let spec = default_machine_spec_for_preset(
            &PresetParams::SleeveBearing(SleeveBearingParams::default()),
            &built_assembly,
        );
        let swept_req = WasmWorkerRequest {
            job_id: 9,
            job: WorkerJob::SweptDrcMachine {
                assembly: built_assembly,
                spec,
                drive_scale: 1.0,
                total_steps: 20,
                samples: 3,
            },
        };
        let swept_encoded = serde_json::to_vec(&swept_req).expect("serialize swept request");
        let swept_decoded: WasmWorkerRequest =
            serde_json::from_slice(&swept_encoded).expect("deserialize swept request");
        let swept_resp = execute_wasm_worker_request(swept_decoded);
        assert_eq!(swept_resp.job_id, 9);
        match swept_resp.into_job_result().outcome {
            Ok(WorkerPayload::SweptDrc(rep)) => {
                assert_eq!(rep.sample_count, 3);
            }
            other => panic!("unexpected swept outcome: {other:?}"),
        }

        let recipe = AssemblyRecipe::parse_str(
            RecipeTemplate::SleeveBearing.toml_source(),
            Some(eutactic_cad::RecipeFormat::Toml),
        )
        .expect("parse starter recipe");
        let axis = eutactic_cad::DesignAxis::from_recipe(&recipe, "outer_radius", 18.0, 22.0)
            .expect("outer_radius axis");
        let sweep_req = WasmWorkerRequest {
            job_id: 8,
            job: WorkerJob::DesignSweep {
                recipe: recipe.clone(),
                axes: vec![axis],
                config: eutactic_cad::DesignSweepConfig {
                    init_samples: 3,
                    bo_steps: 1,
                    ..eutactic_cad::DesignSweepConfig::default()
                },
                delta: crate::worker::DeltaJobSpec::None,
            },
        };
        let sweep_resp = execute_wasm_worker_request(sweep_req);
        assert_eq!(sweep_resp.job_id, 8);
        match sweep_resp.into_job_result().outcome {
            Ok(WorkerPayload::DesignSweepCompleted(rep)) => {
                assert_eq!(rep.points.len(), 4);
                assert!(rep.best_idx.is_some());
                assert!(rep.surrogate.is_some());
                assert!(!rep.suggestions.is_empty());
            }
            other => panic!("unexpected sweep outcome: {other:?}"),
        }
    }

    #[test]
    fn dropped_file_router_handles_structures_recipes_and_projects() {
        use crate::preferences::UserPreferences;
        use crate::state::{WorkbenchState, WorkbenchUi};
        use std::rc::Rc;

        let prefs = UserPreferences::default();
        let state = Rc::new(RefCell::new(WorkbenchState::new_with_preferences(
            prefs.clone(),
            false,
        )));
        let ui = WorkbenchUi::new_with_preferences(prefs);

        // 1. Dropped .mmp structure
        let mmp = "\
mmpformat 050920 required; 051103 preferred
mol (Adamantane) def
atom 1 (6) (892, 892, 892) def
atom 2 (6) (-892, -892, 892) def
atom 3 (6) (-892, 892, -892) def
atom 4 (6) (892, -892, -892) def
bond1 1 2
bond1 1 3
bond1 1 4
end
";
        ui.handle_dropped_file("adamantane.mmp", mmp.as_bytes(), &state);
        assert_eq!(state.borrow().assembly.atoms.len(), 4);
        assert!(state.borrow().last_import_summary.is_some());

        // 2. Dropped .eutactic.toml recipe
        let toml = RecipeTemplate::SleeveBearing.toml_source();
        ui.handle_dropped_file("bearing.eutactic.toml", toml.as_bytes(), &state);
        assert!(state.borrow().active_recipe.is_some());

        // 3. Dropped .eutactic project bundle
        let bundle = state
            .borrow()
            .export_project_bundle(crate::state::WorkbenchMode::Design);
        let bundle_json = bundle.to_json_string().expect("serialize bundle");
        ui.handle_dropped_file("saved.eutactic", bundle_json.as_bytes(), &state);
        assert!(state.borrow().active_recipe.is_some());

        // 4. Dropped PDB with spaces in filename, BOM, and Latin-1 REMARK byte while in Factory mode
        ui.set_workbench_mode(crate::state::WorkbenchMode::Factory, &state);
        let mut pdb_bytes = Vec::new();
        pdb_bytes.extend_from_slice("\u{feff}REMARK bearing clearance 3.4 ".as_bytes());
        pdb_bytes.push(0xC5); // Latin-1 'Å'
        pdb_bytes.extend_from_slice(
            b"\n\
ATOM      1  C1  BRG A   1       0.000   0.000   0.000  1.00  0.00           C\n\
ATOM      2  C2  BRG A   1       1.540   0.000   0.000  1.00  0.00           C\n\
CONECT    1    2\n\
END\n",
        );
        ui.handle_dropped_file("large bearing.pdb", &pdb_bytes, &state);
        assert_eq!(state.borrow().assembly.atoms.len(), 2);
        assert_eq!(
            state.borrow().last_import_filename.as_deref(),
            Some("large bearing.pdb")
        );
        assert_eq!(
            ui.workbench_mode.get_untracked(),
            crate::state::WorkbenchMode::Design
        );

        #[cfg(not(target_arch = "wasm32"))]
        {
            let tmp_dir =
                std::env::temp_dir().join(format!("eutactic_drop_test_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp_dir);
            std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

            // Native dropped .pdb with space in filename
            let pdb_path = tmp_dir.join("large bearing.pdb");
            std::fs::write(&pdb_path, &pdb_bytes).expect("write temp pdb");
            ui.handle_dropped_path(&pdb_path, &state);
            assert_eq!(state.borrow().assembly.atoms.len(), 2);
            assert_eq!(
                state.borrow().last_import_filename.as_deref(),
                Some("large bearing.pdb")
            );

            // Native dropped .eutactic.toml preserves active_recipe_path for live reload
            let recipe_path = tmp_dir.join("bearing.eutactic.toml");
            std::fs::write(&recipe_path, toml).expect("write temp recipe");
            ui.handle_dropped_path(&recipe_path, &state);
            assert_eq!(
                state.borrow().active_recipe_path.as_deref(),
                Some(recipe_path.as_path())
            );

            // Native dropped .eutactic preserves active_project_path for Cmd+S save
            let proj_path = tmp_dir.join("bearing.eutactic");
            std::fs::write(&proj_path, &bundle_json).expect("write temp project");
            ui.handle_dropped_path(&proj_path, &state);
            assert_eq!(
                state.borrow().active_project_path.as_deref(),
                Some(proj_path.as_path())
            );

            // Dropping a plain directory leaves the loaded assembly intact
            let atoms_before = state.borrow().assembly.atoms.len();
            ui.handle_dropped_path(&tmp_dir, &state);
            assert_eq!(state.borrow().assembly.atoms.len(), atoms_before);

            let _ = std::fs::remove_dir_all(&tmp_dir);
        }
    }
}
