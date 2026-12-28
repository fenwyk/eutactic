// COOP/COEP-free dedicated module Web Worker bootstrap for eutactic.
// Loads the same Trunk-compiled wasm-bindgen ES module (reusing the browser's
// HTTP-cached .wasm binary) so CPU-intensive crystal builds, FIRE/MD, PMF,
// DFM, and Design Sweeps run off the UI thread even on static GitHub Pages.

self.onmessage = async (ev) => {
  const data = ev && ev.data;
  if (!data || typeof data.__eutactic_init_url !== 'string') {
    return;
  }
  try {
    const mod = await import(data.__eutactic_init_url);
    if (typeof data.__eutactic_wasm_url === 'string' && data.__eutactic_wasm_url.length > 0) {
      await mod.default({ module_or_path: data.__eutactic_wasm_url });
    } else {
      await mod.default();
    }
    self.postMessage({ __eutactic_worker_ready: true });
  } catch (err) {
    self.postMessage({
      __eutactic_worker_error: String(err && err.message ? err.message : err),
    });
  }
};
