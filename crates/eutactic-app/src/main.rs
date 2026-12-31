//! Binary entry point for `eutactic-app`.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    #[cfg(target_arch = "wasm32")]
    if eutactic_app::wasm_worker::is_dedicated_worker() {
        eutactic_app::wasm_worker::run_wasm_worker_entry();
        return;
    }
    eutactic_app::run();
}
