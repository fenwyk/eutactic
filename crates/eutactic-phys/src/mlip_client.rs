//! Pluggable localhost HTTP/JSON adapter for external Machine-Learned Interatomic Potentials
//! (MACE, ORB, Meta UMA, SevenNet, NequIP) with zero external HTTP crate dependencies.
//!
//! Protocol:
//! - `GET  /health`   -> `{"status": "ok", "model_name": "mace-off23-medium", ...}`
//! - `POST /evaluate` -> [`MlipEvaluateRequest`] JSON -> [`MlipEvaluateResponse`] JSON

use eutactic_core::{Element, OOD_TRUST_WARNING_TEXT, OodStatus};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// JSON request payload sent to a pluggable localhost MLIP HTTP server (`POST /evaluate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlipEvaluateRequest {
    /// IUPAC element symbols aligned with `positions_angstrom` (e.g. `["C", "H", ...]`).
    pub elements: Vec<String>,
    /// Atomic numbers (`Z`) aligned with `positions_angstrom`.
    pub atomic_numbers: Vec<u8>,
    /// Atomic Cartesian coordinates in Ångströms (`Å`).
    pub positions_angstrom: Vec<[f64; 3]>,
    /// Orthorhombic or triclinic cell vectors in Ångströms (`Å`).
    pub cell_angstrom: [[f64; 3]; 3],
    /// Periodic boundary condition flags `[px, py, pz]`.
    pub pbc: [bool; 3],
}

impl MlipEvaluateRequest {
    /// Builds an evaluation request for an open (non-periodic) reactive sub-box with vacuum padding.
    #[must_use]
    pub fn from_subbox(elements: &[Element], positions: &[DVec3], pad_angstrom: f64) -> Self {
        let mut min_p = DVec3::splat(f64::INFINITY);
        let mut max_p = DVec3::splat(f64::NEG_INFINITY);
        for &p in positions {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
        let span = if positions.is_empty() {
            DVec3::splat(20.0)
        } else {
            (max_p - min_p) + DVec3::splat(2.0 * pad_angstrom.max(6.0))
        };
        Self {
            elements: elements.iter().map(|e| e.symbol().to_string()).collect(),
            atomic_numbers: elements.iter().map(|e| e.atomic_number()).collect(),
            positions_angstrom: positions.iter().map(|p| [p.x, p.y, p.z]).collect(),
            cell_angstrom: [[span.x, 0.0, 0.0], [0.0, span.y, 0.0], [0.0, 0.0, span.z]],
            pbc: [false, false, false],
        }
    }
}

/// Aggregated epistemic domain-of-applicability summary for a reactive neural evaluation or run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactiveOodSummary {
    /// Worst domain-of-applicability tier observed across evaluated frames.
    pub status: OodStatus,
    /// Peak normalized OOD ratio (`>= 1.0` indicates [`OodStatus::OutOfDomain`]).
    pub max_ood_score: f64,
    /// Number of evaluated frames classified as [`OodStatus::OutOfDomain`].
    pub ood_frame_count: usize,
    /// Maximum number of individual atoms exceeding the single-atom OOD threshold in one frame.
    pub peak_ood_atom_count: usize,
    /// Atom index associated with `max_ood_score`, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_ood_atom: Option<usize>,
    /// Plain-language Trust Contract warning emitted when `status == OodStatus::OutOfDomain`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

impl ReactiveOodSummary {
    /// Constructs a single-frame [`ReactiveOodSummary`] from a specialist evaluation.
    #[must_use]
    pub fn from_single_eval(
        status: OodStatus,
        ood_score: f64,
        ood_atom_count: usize,
        worst_ood_atom: Option<usize>,
    ) -> Self {
        Self {
            status,
            max_ood_score: ood_score,
            ood_frame_count: usize::from(status.is_out_of_domain()),
            peak_ood_atom_count: ood_atom_count,
            worst_ood_atom,
            warning: status
                .is_out_of_domain()
                .then(|| OOD_TRUST_WARNING_TEXT.to_owned()),
        }
    }

    /// Merges another frame or stroke summary into `self`, preserving the worst status and peak score.
    pub fn merge(&mut self, other: &Self) {
        self.status = self.status.worst(other.status);
        if other.max_ood_score > self.max_ood_score {
            self.max_ood_score = other.max_ood_score;
            self.worst_ood_atom = other.worst_ood_atom;
        }
        self.ood_frame_count += other.ood_frame_count;
        self.peak_ood_atom_count = self.peak_ood_atom_count.max(other.peak_ood_atom_count);
        if self.status.is_out_of_domain() && self.warning.is_none() {
            self.warning = other
                .warning
                .clone()
                .or_else(|| Some(OOD_TRUST_WARNING_TEXT.to_owned()));
        }
    }
}

/// JSON response payload returned by a localhost MLIP HTTP server (`POST /evaluate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlipEvaluateResponse {
    /// Total potential energy in electron-volts (`eV`).
    pub energy_ev: f64,
    /// Per-atom Cartesian forces `F = -∇E` in `eV / Å`.
    pub forces_ev_per_angstrom: Vec<[f64; 3]>,
    /// Optional model identifier reported by the MLIP backend (e.g. `"mace-off23-medium"`).
    #[serde(default)]
    pub model_name: Option<String>,
    /// Optional Voigt stress tensor in `eV / Å³`.
    #[serde(default)]
    pub stress_ev_per_a3: Option<[f64; 6]>,
    /// Optional epistemic OOD domain-of-applicability summary reported by a compact specialist.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_summary: Option<ReactiveOodSummary>,
}

/// JSON response payload returned by `GET /health` on a localhost MLIP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlipHealthResponse {
    /// Service status string (typically `"ok"`).
    pub status: String,
    /// Optional loaded model name.
    #[serde(default)]
    pub model_name: Option<String>,
}

/// Configuration for connecting to a pluggable localhost MLIP HTTP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlipClientConfig {
    /// Evaluation endpoint URL (default `http://127.0.0.1:8765/evaluate`).
    pub endpoint_url: String,
    /// Socket read/write timeout in milliseconds (default `15_000` ms).
    pub timeout_ms: u64,
    /// Whether non-loopback hosts are permitted (default `false` — localhost-only by default).
    pub allow_remote: bool,
    /// Maximum automatic retry attempts on transient transport or HTTP `429`/`502`/`503`/`504` errors (default `2`).
    #[serde(default = "default_mlip_max_retries")]
    pub max_retries: u32,
    /// Base exponential backoff delay between retries in milliseconds (default `250` ms).
    #[serde(default = "default_mlip_retry_backoff_ms")]
    pub retry_backoff_ms: u64,
}

const fn default_mlip_max_retries() -> u32 {
    2
}

const fn default_mlip_retry_backoff_ms() -> u64 {
    250
}

impl Default for MlipClientConfig {
    fn default() -> Self {
        Self {
            endpoint_url: "http://127.0.0.1:8765/evaluate".to_string(),
            timeout_ms: 15_000,
            allow_remote: false,
            max_retries: default_mlip_max_retries(),
            retry_backoff_ms: default_mlip_retry_backoff_ms(),
        }
    }
}

/// Plain-language errors returned by the pluggable MLIP HTTP adapter.
#[derive(Debug, Error)]
pub enum MlipError {
    /// Endpoint URL could not be parsed as an `http://host:port/path` address.
    #[error("Invalid MLIP server URL '{0}'. Expected http://127.0.0.1:<port>/evaluate.")]
    InvalidUrl(String),
    /// Non-localhost URL rejected while `allow_remote` is false.
    #[error(
        "Refusing to contact non-localhost MLIP host '{0}'. Use 127.0.0.1 or localhost (or an SSH tunnel)."
    )]
    RemoteHostBlocked(String),
    /// TCP connection or socket I/O failed (e.g. MLIP server not running).
    #[error("Could not reach MLIP server at {endpoint}: {reason}")]
    Transport {
        /// Target endpoint URL.
        endpoint: String,
        /// Underlying socket error text.
        reason: String,
    },
    /// Server returned a non-2xx HTTP status code.
    #[error("MLIP server returned HTTP {status}: {body}")]
    HttpStatus {
        /// HTTP status code.
        status: u16,
        /// Response body snippet.
        body: String,
    },
    /// Response JSON did not match the expected schema.
    #[error("MLIP server returned malformed JSON: {0}")]
    InvalidJson(String),
    /// Returned force count did not match input atom count.
    #[error("MLIP server returned {got} forces for {expected} atoms.")]
    ForceCountMismatch {
        /// Atom count in request.
        expected: usize,
        /// Force vector count in response.
        got: usize,
    },
    /// Server returned `NaN` or infinite energy/force values.
    #[error("MLIP server returned non-finite energy or force values: {0}")]
    NonFiniteOutput(String),
    /// Attempted to invoke native TCP MLIP transport in a WebAssembly build.
    #[error("Direct localhost MLIP sockets are only available in the native desktop app and CLI.")]
    UnsupportedOnWasm,
    /// In-process reactive evaluator returned an error (e.g. unsupported element).
    #[error("{0}")]
    Evaluator(String),
}

/// Trait abstracting an interatomic potential evaluator (live HTTP MLIP server or in-process oracle).
pub trait MlipEvaluator {
    /// Human-readable backend/model label.
    fn model_label(&self) -> String;
    /// Evaluates energy (`eV`) and Cartesian forces (`eV / Å`) for `request`.
    fn evaluate(&self, request: &MlipEvaluateRequest) -> Result<MlipEvaluateResponse, MlipError>;
}

/// Parsed HTTP endpoint components (`host`, `port`, `path`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpUrl {
    host: String,
    port: u16,
    path: String,
}

fn parse_http_url(url: &str) -> Result<ParsedHttpUrl, MlipError> {
    let trimmed = url.trim();
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return Err(MlipError::InvalidUrl(trimmed.to_string()));
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/evaluate"),
    };
    if authority.is_empty() {
        return Err(MlipError::InvalidUrl(trimmed.to_string()));
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let Some(end_bracket) = stripped.find(']') else {
            return Err(MlipError::InvalidUrl(trimmed.to_string()));
        };
        let host = &stripped[..end_bracket];
        let after = &stripped[end_bracket + 1..];
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str
                .parse::<u16>()
                .map_err(|_| MlipError::InvalidUrl(trimmed.to_string()))?
        } else {
            80
        };
        (host.to_string(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = p_str
            .parse::<u16>()
            .map_err(|_| MlipError::InvalidUrl(trimmed.to_string()))?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        return Err(MlipError::InvalidUrl(trimmed.to_string()));
    }
    Ok(ParsedHttpUrl {
        host,
        port,
        path: path.to_string(),
    })
}

fn is_localhost(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Minimal zero-dependency HTTP/1.1 client talking to a localhost MLIP JSON server.
#[derive(Debug, Clone)]
pub struct MlipHttpClient {
    config: MlipClientConfig,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    parsed: ParsedHttpUrl,
}

impl MlipHttpClient {
    /// Validates `config` and constructs a ready [`MlipHttpClient`].
    pub fn new(config: MlipClientConfig) -> Result<Self, MlipError> {
        let parsed = parse_http_url(&config.endpoint_url)?;
        if !config.allow_remote && !is_localhost(&parsed.host) {
            return Err(MlipError::RemoteHostBlocked(parsed.host));
        }
        Ok(Self { config, parsed })
    }

    /// Endpoint URL string.
    #[must_use]
    pub fn endpoint_url(&self) -> &str {
        &self.config.endpoint_url
    }

    /// Probes `GET /health` (preserving any base path prefix on `endpoint_url`) on the configured MLIP server.
    pub fn health_check(&self) -> Result<MlipHealthResponse, MlipError> {
        #[cfg(target_arch = "wasm32")]
        {
            Err(MlipError::UnsupportedOnWasm)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let health_path = derive_health_path(&self.parsed.path);
            let body = self.send_http("GET", &health_path, None)?;
            serde_json::from_str::<MlipHealthResponse>(&body)
                .map_err(|e| MlipError::InvalidJson(e.to_string()))
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn send_http(
        &self,
        method: &str,
        path: &str,
        json_body: Option<&str>,
    ) -> Result<String, MlipError> {
        let max_attempts = self.config.max_retries.saturating_add(1).min(6);
        let base_backoff_ms = self.config.retry_backoff_ms.min(5_000);
        let mut last_err = None;
        for attempt in 0..max_attempts {
            match self.send_http_once(method, path, json_body) {
                Ok(body) => return Ok(body),
                Err(err) => {
                    let retryable = match &err {
                        MlipError::Transport { .. } => true,
                        MlipError::HttpStatus { status, .. } => {
                            matches!(*status, 429 | 502 | 503 | 504)
                        }
                        _ => false,
                    };
                    if !retryable || attempt + 1 >= max_attempts {
                        return Err(err);
                    }
                    last_err = Some(err);
                    if base_backoff_ms > 0 {
                        let delay_ms = base_backoff_ms.saturating_mul(1u64 << attempt.min(4));
                        std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| MlipError::Transport {
            endpoint: self.config.endpoint_url.clone(),
            reason: "exhausted MLIP retry budget".to_string(),
        }))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn send_http_once(
        &self,
        method: &str,
        path: &str,
        json_body: Option<&str>,
    ) -> Result<String, MlipError> {
        use std::io::Write;
        use std::net::{TcpStream, ToSocketAddrs};
        use std::time::Duration;

        let addr_str = if self.parsed.host.contains(':') {
            format!("[{}]:{}", self.parsed.host, self.parsed.port)
        } else {
            format!("{}:{}", self.parsed.host, self.parsed.port)
        };
        let timeout = Duration::from_millis(self.config.timeout_ms.max(500));

        let mut addrs = addr_str
            .to_socket_addrs()
            .map_err(|e| MlipError::Transport {
                endpoint: self.config.endpoint_url.clone(),
                reason: e.to_string(),
            })?;
        let sock_addr = addrs.next().ok_or_else(|| MlipError::Transport {
            endpoint: self.config.endpoint_url.clone(),
            reason: "no resolved socket address".to_string(),
        })?;

        let mut stream =
            TcpStream::connect_timeout(&sock_addr, timeout).map_err(|e| MlipError::Transport {
                endpoint: self.config.endpoint_url.clone(),
                reason: e.to_string(),
            })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let payload = json_body.unwrap_or("");
        let request = if json_body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr_str}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: {addr_str}\r\nConnection: close\r\n\r\n")
        };

        stream
            .write_all(request.as_bytes())
            .map_err(|e| MlipError::Transport {
                endpoint: self.config.endpoint_url.clone(),
                reason: e.to_string(),
            })?;
        let _ = stream.flush();

        let (status, body) = read_http_response(&mut stream, &self.config.endpoint_url)?;
        if !(200..300).contains(&status) {
            let snippet: String = body.chars().take(240).collect();
            return Err(MlipError::HttpStatus {
                status,
                body: snippet,
            });
        }
        Ok(body)
    }
}

impl MlipEvaluator for MlipHttpClient {
    fn model_label(&self) -> String {
        format!("MLIP HTTP ({})", self.config.endpoint_url)
    }

    fn evaluate(&self, request: &MlipEvaluateRequest) -> Result<MlipEvaluateResponse, MlipError> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = request;
            Err(MlipError::UnsupportedOnWasm)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let body_json = serde_json::to_string(request)
                .map_err(|e| MlipError::InvalidJson(e.to_string()))?;
            let resp_text = self.send_http("POST", &self.parsed.path, Some(&body_json))?;
            let parsed: MlipEvaluateResponse = serde_json::from_str(&resp_text)
                .map_err(|e| MlipError::InvalidJson(e.to_string()))?;
            if parsed.forces_ev_per_angstrom.len() != request.positions_angstrom.len() {
                return Err(MlipError::ForceCountMismatch {
                    expected: request.positions_angstrom.len(),
                    got: parsed.forces_ev_per_angstrom.len(),
                });
            }
            if !parsed.energy_ev.is_finite() {
                return Err(MlipError::NonFiniteOutput(format!(
                    "energy_ev = {}",
                    parsed.energy_ev
                )));
            }
            for (idx, f) in parsed.forces_ev_per_angstrom.iter().enumerate() {
                if !f[0].is_finite() || !f[1].is_finite() || !f[2].is_finite() {
                    return Err(MlipError::NonFiniteOutput(format!(
                        "atom {idx} force = [{}, {}, {}]",
                        f[0], f[1], f[2]
                    )));
                }
            }
            Ok(parsed)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn derive_health_path(evaluate_path: &str) -> String {
    let trimmed = evaluate_path.trim_end_matches('/');
    if let Some(prefix) = trimmed.strip_suffix("/evaluate") {
        if prefix.is_empty() {
            "/health".to_string()
        } else {
            format!("{prefix}/health")
        }
    } else if trimmed.is_empty() {
        "/health".to_string()
    } else if let Some(idx) = trimmed.rfind('/') {
        let prefix = &trimmed[..idx];
        if prefix.is_empty() {
            "/health".to_string()
        } else {
            format!("{prefix}/health")
        }
    } else {
        "/health".to_string()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_http_response(
    stream: &mut impl std::io::Read,
    endpoint: &str,
) -> Result<(u16, String), MlipError> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;

    loop {
        let n = stream.read(&mut buf).map_err(|e| MlipError::Transport {
            endpoint: endpoint.to_string(),
            reason: e.to_string(),
        })?;
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&buf[..n]);

        // Advance past any interim `100 Continue` responses before framing the real headers.
        while let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            let header_str = std::str::from_utf8(&raw[..sep])
                .map_err(|e| MlipError::InvalidJson(format!("non-UTF8 HTTP header: {e}")))?;
            let status_code = header_str
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|s| s.parse::<u16>().ok());
            if status_code == Some(100) {
                raw.drain(..sep + 4);
                continue;
            }
            if header_end.is_none() {
                header_end = Some(sep);
                for line in header_str.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse::<usize>().ok();
                        } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                            && v.to_ascii_lowercase().contains("chunked")
                        {
                            is_chunked = true;
                        }
                    }
                }
            }
            break;
        }

        if let Some(sep) = header_end {
            let body_len = raw.len().saturating_sub(sep + 4);
            if let Some(expected) = content_length {
                if body_len >= expected {
                    raw.truncate(sep + 4 + expected);
                    break;
                }
            } else if is_chunked && chunked_body_is_complete(&raw[sep + 4..]) {
                break;
            }
        }
    }

    parse_http_response(&raw)
}

#[cfg(not(target_arch = "wasm32"))]
fn chunked_body_is_complete(mut bytes: &[u8]) -> bool {
    while let Some(crlf) = bytes.windows(2).position(|w| w == b"\r\n") {
        let Ok(header) = std::str::from_utf8(&bytes[..crlf]) else {
            return false;
        };
        let len_str = header.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(len_str, 16) else {
            return false;
        };
        bytes = &bytes[crlf + 2..];
        if chunk_len == 0 {
            return bytes.starts_with(b"\r\n") || bytes.windows(4).any(|w| w == b"\r\n\r\n");
        }
        if bytes.len() < chunk_len + 2 {
            return false;
        }
        bytes = &bytes[chunk_len + 2..];
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_response(raw: &[u8]) -> Result<(u16, String), MlipError> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| MlipError::InvalidJson("missing HTTP header terminator".to_string()))?;
    let header_str = std::str::from_utf8(&raw[..sep])
        .map_err(|e| MlipError::InvalidJson(format!("non-UTF8 HTTP header: {e}")))?;
    let body_bytes = &raw[sep + 4..];

    let mut lines = header_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            MlipError::InvalidJson(format!("invalid HTTP status line: {status_line}"))
        })?;

    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("transfer-encoding")
            && v.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
    }

    let decoded = if is_chunked {
        decode_chunked_body(body_bytes)?
    } else {
        body_bytes.to_vec()
    };
    let body = String::from_utf8(decoded)
        .map_err(|e| MlipError::InvalidJson(format!("non-UTF8 HTTP body: {e}")))?;
    Ok((status, body))
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_chunked_body(mut bytes: &[u8]) -> Result<Vec<u8>, MlipError> {
    let mut out = Vec::new();
    let mut saw_terminator = false;
    while let Some(crlf) = bytes.windows(2).position(|w| w == b"\r\n") {
        let len_str = std::str::from_utf8(&bytes[..crlf])
            .map_err(|e| MlipError::InvalidJson(e.to_string()))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(len_str, 16)
            .map_err(|e| MlipError::InvalidJson(format!("invalid chunk size '{len_str}': {e}")))?;
        bytes = &bytes[crlf + 2..];
        if chunk_len == 0 {
            saw_terminator = true;
            break;
        }
        if bytes.len() < chunk_len {
            return Err(MlipError::InvalidJson("truncated chunked body".to_string()));
        }
        out.extend_from_slice(&bytes[..chunk_len]);
        bytes = &bytes[chunk_len..];
        if bytes.starts_with(b"\r\n") {
            bytes = &bytes[2..];
        }
    }
    if !saw_terminator {
        return Err(MlipError::InvalidJson(
            "chunked body missing terminating 0 chunk".to_string(),
        ));
    }
    Ok(out)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn mlip_http_client_round_trips_health_and_evaluate_over_localhost() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
        let port = listener.local_addr().expect("addr").port();

        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut buf = vec![0u8; 16384];
                let n = stream.read(&mut buf).expect("read");
                let req = String::from_utf8_lossy(&buf[..n]);
                let resp_json = if req.starts_with("GET /health") {
                    r#"{"status":"ok","model_name":"mock-mace-off23"}"#.to_string()
                } else {
                    let body = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let parsed: MlipEvaluateRequest =
                        serde_json::from_str(body).expect("valid req json");
                    let forces: Vec<[f64; 3]> = parsed
                        .positions_angstrom
                        .iter()
                        .map(|p| [-0.1 * p[0], -0.1 * p[1], -0.1 * p[2]])
                        .collect();
                    serde_json::to_string(&MlipEvaluateResponse {
                        energy_ev: -42.5,
                        forces_ev_per_angstrom: forces,
                        model_name: Some("mock-mace-off23".to_string()),
                        stress_ev_per_a3: None,
                        ood_summary: None,
                    })
                    .expect("resp json")
                };
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_json.len(),
                    resp_json
                );
                stream.write_all(http.as_bytes()).expect("write");
            }
        });

        let client = MlipHttpClient::new(MlipClientConfig {
            endpoint_url: format!("http://127.0.0.1:{port}/evaluate"),
            timeout_ms: 5_000,
            allow_remote: false,
            ..MlipClientConfig::default()
        })
        .expect("client");

        let health = client.health_check().expect("health");
        assert_eq!(health.status, "ok");
        assert_eq!(health.model_name.as_deref(), Some("mock-mace-off23"));

        let req = MlipEvaluateRequest::from_subbox(
            &[Element::C, Element::H],
            &[DVec3::new(0.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0)],
            8.0,
        );
        let res = client.evaluate(&req).expect("evaluate");
        assert!((res.energy_ev - (-42.5)).abs() < 1e-12);
        assert_eq!(res.forces_ev_per_angstrom.len(), 2);
        assert!((res.forces_ev_per_angstrom[1][0] - (-0.1)).abs() < 1e-12);
        server.join().expect("server thread");
    }

    #[test]
    fn remote_host_is_blocked_by_default() {
        let err = MlipHttpClient::new(MlipClientConfig {
            endpoint_url: "http://192.168.1.50:8765/evaluate".to_string(),
            timeout_ms: 2_000,
            allow_remote: false,
            ..MlipClientConfig::default()
        })
        .expect_err("must block remote host");
        assert!(matches!(err, MlipError::RemoteHostBlocked(_)));
    }

    #[test]
    fn handles_keep_alive_content_length_prefixed_health_and_chunked_responses() {
        assert_eq!(derive_health_path("/evaluate"), "/health");
        assert_eq!(derive_health_path("/v1/evaluate"), "/v1/health");
        assert_eq!(
            decode_chunked_body(b"4\r\n{\"a\"\r\n4\r\n: 1}\r\n0\r\n\r\n").expect("chunked"),
            b"{\"a\": 1}"
        );
        assert!(decode_chunked_body(b"4\r\n{\"a\"\r\n").is_err());

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind keepalive mock");
        let port = listener.local_addr().expect("addr").port();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut req_buf = [0u8; 2048];
            let n = stream.read(&mut req_buf).expect("read");
            let req = String::from_utf8_lossy(&req_buf[..n]);
            assert!(req.starts_with("GET /api/v1/health HTTP/1.1"));
            let body = r#"{"status":"ok","model_name":"keepalive-mock"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).expect("write");
            stream.flush().expect("flush");
            // Deliberately hold socket open until client returns (proves Content-Length framing doesn't block).
            let _ = done_rx.recv();
        });

        let client = MlipHttpClient::new(MlipClientConfig {
            endpoint_url: format!("http://127.0.0.1:{port}/api/v1/evaluate"),
            timeout_ms: 2_000,
            allow_remote: false,
            ..MlipClientConfig::default()
        })
        .expect("client");
        let health = client.health_check().expect("keepalive health check");
        assert_eq!(health.model_name.as_deref(), Some("keepalive-mock"));
        let _ = done_tx.send(());
        server.join().expect("server thread");
    }

    #[test]
    fn retries_transient_503_and_does_not_retry_400() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind retry mock");
        let port = listener.local_addr().expect("addr").port();

        let server = std::thread::spawn(move || {
            // 1st attempt: transient 503 Service Unavailable
            let (mut s1, _) = listener.accept().expect("accept 1");
            let mut buf = [0u8; 2048];
            let _ = s1.read(&mut buf);
            let _ = s1.write_all(
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
            );
            // 2nd attempt: 200 OK
            let (mut s2, _) = listener.accept().expect("accept 2");
            let _ = s2.read(&mut buf);
            let ok_body = r#"{"status":"ok","model_name":"retry-recovered"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                ok_body.len(),
                ok_body
            );
            let _ = s2.write_all(resp.as_bytes());
            // 3rd request: 400 Bad Request (must fail immediately without retrying)
            let (mut s3, _) = listener.accept().expect("accept 3");
            let _ = s3.read(&mut buf);
            let _ = s3.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 9\r\nConnection: close\r\n\r\nbad input",
            );
        });

        let client = MlipHttpClient::new(MlipClientConfig {
            endpoint_url: format!("http://127.0.0.1:{port}/evaluate"),
            timeout_ms: 2_000,
            allow_remote: false,
            max_retries: 2,
            retry_backoff_ms: 10,
        })
        .expect("client");

        let health = client.health_check().expect("should recover after 503");
        assert_eq!(health.model_name.as_deref(), Some("retry-recovered"));

        let err = client
            .health_check()
            .expect_err("400 must fail immediately");
        assert!(matches!(err, MlipError::HttpStatus { status: 400, .. }));
        server.join().expect("server thread");
    }
}
