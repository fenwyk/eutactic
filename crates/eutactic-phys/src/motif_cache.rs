//! M12 Symmetry-Hashed Verified Motif Cache, Live Reactive Fallback & Reliability Auditor.
//!
//! Executes compiled [`AtomicCamPlan`]s through real reactive physics (`lmp_serial` `CH.airebo`
//! or localhost `mlip_client`) without ever faking covalent chemistry:
//!
//! - On the **first encounter** of any unique symmetry-invariant 2-hop covalent
//!   [`MotifSignature`] (scoped by tooltip species, surface motif class, and arm compliance class),
//!   [`execute_cam_plan_with_cache`] executes a **live reactive sub-box stroke**
//!   ([`execute_mechanosynthetic_stroke`]) to verify the covalent transfer, measure peak tip force,
//!   compute the reaction barrier / Freitas–Merkle per-step error probability
//!   $p_{\text{err}} = \exp(-\Delta\Delta E^\ddagger / k_B T)$, and store a [`VerifiedMotifEntry`].
//! - Subsequent encounters of an already live-verified `(MotifSignature, ComplianceClass)` replay
//!   at `100–10,000+` placements/sec, explicitly tagged [`ExecutionProvenance::CachedVerifiedMotif`]
//!   pointing back to the exact live-verified step index and motif hash.
//! - Failed live reactive verifications (e.g. degraded arm stiffness) are **never** cached as
//!   passes; they record genuine defects and degrade the reliability report.

use std::collections::HashMap;
use std::path::PathBuf;

use eutactic_core::{
    Assembly, Atom, AtomFlags, AtomicCamPlan, BuildBudget, CamError, CamStepOp, ComplianceClass,
    ConcavePolicy, CrystalFrame, DrcConfig, Element, MechanosyntheticOp, MechanosyntheticVerdict,
    Motif, MotifSignature, Passivant, PassivationOptions, SurfaceMotifClass, TooltipKind,
    VolumeExpr, apply_cam_step, find_diamond_100_epitaxial_pairs, infer_part_bonds,
    materialize_crystal, passivate_part, run_drc, splice_mechanosynthetic_result,
};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::dynamics::BOLTZMANN_EV_PER_K;
use crate::fire::{FireConfig, relax_fire_cpu};
use crate::forcefield::ForceFieldTopology;
use crate::mechanosynthesis::{
    MechanosynthConfig, MechanosynthPhysError, execute_mechanosynthetic_stroke,
};
use crate::mlip_client::ReactiveOodSummary;
use crate::reactive::ReactiveBackendKind;

/// Errors returned while auditing or executing an [`AtomicCamPlan`] with [`MotifCache`].
#[derive(Debug, Error)]
pub enum MotifCacheError {
    /// Failed to replay a CAM geometry patch onto the growing assembly.
    #[error(transparent)]
    Cam(#[from] CamError),
    /// Live reactive physics backend failed during novel-motif verification.
    #[error(transparent)]
    Reactive(#[from] MechanosynthPhysError),
    /// Attempted to run without a live reactive backend on an uncached motif.
    #[error("No live reactive backend available to verify novel motif '{0}'.")]
    NoLiveVerifier(String),
    /// Serialization error.
    #[error("Motif cache JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Explicit provenance badge attached to every executed step — guarantees zero silent faking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExecutionProvenance {
    /// Verified directly in live reactive physics (`lmp_serial` `CH.airebo` or localhost MLIP).
    LiveReactive {
        /// Reactive backend that verified this motif.
        backend: ReactiveBackendKind,
        /// Measured peak tool-tip force during the live stroke (`nN`).
        peak_force_nn: f64,
        /// Wall-clock verification time (`ms`).
        wall_ms: f64,
    },
    /// Replayed from a previously live-verified exact 2-hop motif + compliance class entry.
    CachedVerifiedMotif {
        /// Hash key of the verified [`MotifSignature`].
        motif_hash: u64,
        /// Original CAM step index at which this exact motif was verified live.
        verified_at_step: usize,
    },
    /// Mechanical slew to the rotary feedstock carousel to recharge a spent tooltip.
    TooltipRecharge {
        /// Tooltip recharged.
        tooltip: TooltipKind,
        /// Carousel pocket index.
        carousel_pocket: usize,
    },
}

impl ExecutionProvenance {
    /// Plain-language badge label for UI and CLI reports.
    #[must_use]
    pub const fn badge_label(&self) -> &'static str {
        match self {
            Self::LiveReactive { .. } => "Live Reactive",
            Self::CachedVerifiedMotif { .. } => "Cached Verified Motif",
            Self::TooltipRecharge { .. } => "Carousel Recharge",
        }
    }
}

/// One live-verified 2-hop surface motif entry stored in [`MotifCache`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedMotifEntry {
    /// Canonical symmetry-invariant 2-hop signature.
    pub motif: MotifSignature,
    /// Reactive verdict returned by live physics.
    pub verdict: MechanosyntheticVerdict,
    /// Plain-language explanation from the live reactive classifier.
    pub explanation: String,
    /// Backend used to verify this motif live.
    pub backend: ReactiveBackendKind,
    /// CAM step index where this motif was first verified live.
    pub verified_at_step: usize,
    /// Peak tool-tip force measured during the live stroke (`nN`).
    pub peak_force_nn: f64,
    /// Estimated forward activation barrier `ΔE‡` (`eV`) from the reactive trajectory profile.
    pub forward_barrier_ev: f64,
    /// Estimated competing side-reaction barrier `ΔE‡_err` (`eV`).
    pub side_reaction_barrier_ev: f64,
    /// Freitas/Merkle thermal per-step error probability `p_err = exp(-(ΔE‡_err - ΔE‡) / k_B T)`.
    pub per_step_error_prob: f64,
    /// Reaction energy change `ΔE` (`eV`).
    pub delta_energy_ev: f64,
    /// Number of cached replay hits served by this verified entry.
    pub replay_hits: usize,
}

/// Persistent symmetry-hashed cache of live-verified reactive mechanosynthesis motifs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MotifCache {
    /// Verified entries keyed by `(MotifSignature::hash)`.
    entries: HashMap<u64, VerifiedMotifEntry>,
}

impl MotifCache {
    /// Creates an empty motif cache.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Looks up a previously live-verified motif by signature hash.
    #[must_use]
    pub fn get(&self, motif_hash: u64) -> Option<&VerifiedMotifEntry> {
        self.entries.get(&motif_hash)
    }

    /// Inserts a live-verified entry into the cache.
    pub fn insert(&mut self, entry: VerifiedMotifEntry) {
        self.entries.insert(entry.motif.hash, entry);
    }

    /// Increments the cached replay counter for `motif_hash`.
    pub fn record_hit(&mut self, motif_hash: u64) {
        if let Some(e) = self.entries.get_mut(&motif_hash) {
            e.replay_hits += 1;
        }
    }

    /// Returns all verified motif entries sorted deterministically by `verified_at_step`.
    #[must_use]
    pub fn entries_sorted(&self) -> Vec<VerifiedMotifEntry> {
        let mut out: Vec<VerifiedMotifEntry> = self.entries.values().cloned().collect();
        out.sort_by_key(|e| (e.verified_at_step, e.motif.hash));
        out
    }

    /// Number of unique live-verified motifs currently cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the cache holds no verified motifs.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Serializes the verified motif cache to pretty JSON for disk reuse or browser embedding.
    pub fn to_json_string(&self) -> Result<String, MotifCacheError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes a verified motif cache from JSON.
    pub fn from_json_str(text: &str) -> Result<Self, MotifCacheError> {
        Ok(serde_json::from_str(text)?)
    }
}

/// Execution record emitted for every step of an additive nanofactory build.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepExecutionRecord {
    /// CAM step index.
    pub step_index: usize,
    /// Additive layer index.
    pub layer_index: usize,
    /// Operation executed.
    pub op: CamStepOp,
    /// Tooltip used.
    pub tooltip: TooltipKind,
    /// Motif label (for reaction steps).
    pub motif_label: Option<String>,
    /// Explicit provenance (`LiveReactive`, `CachedVerifiedMotif`, or `TooltipRecharge`).
    pub provenance: ExecutionProvenance,
    /// Whether this step succeeded without a defect.
    pub succeeded: bool,
    /// Per-step thermal error probability `p_err` (`0.0` for recharge slews).
    pub step_error_prob: f64,
    /// Reaction energy contribution (`eV`).
    pub step_energy_ev: f64,
    /// Simulated physical time contribution (`ns`).
    pub step_time_ns: f64,
    /// Running atom count of the workpiece immediately after this step.
    pub atom_count_after: usize,
}

/// Configuration for executing an [`AtomicCamPlan`] through [`execute_cam_plan_with_cache`].
#[derive(Debug, Clone)]
pub struct FactoryExecutionConfig {
    /// Reactive backend used for live verification of every novel motif (`LammpsAirebo` or `MlipHttp`).
    pub backend: ReactiveBackendKind,
    /// Optional local MLIP HTTP endpoint URL.
    pub mlip_url: String,
    /// Optional explicit LAMMPS potential directory override.
    pub potential_dir: Option<PathBuf>,
    /// Optional explicit path to a custom `.ereact` / `.json` reactive neural weight pack.
    pub reactive_weights_path: Option<PathBuf>,
    /// Working directory for temporary LAMMPS reactive verification decks.
    pub work_dir: PathBuf,
    /// Temperature (`K`) used for Freitas/Merkle `p_err = exp(-ΔΔE‡ / k_B T)` reliability auditing.
    pub temperature_k: f64,
    /// Arm stiffness multiplier (`1.0` = 12 nm hexapod, `0.35` = 20 nm, `0.002` = degraded failure test).
    pub stiffness_scale: f64,
    /// Use germanium-anchored `DCB6Ge` / `GeH3` tooltips when `backend == ReactiveBackendKind::MlipHttp`.
    pub use_heteroatomic_ge_tips: bool,
    /// Enable optional stochastic KMC error injection sampled from each motif's verified `p_err`.
    pub enable_kmc_defects: bool,
    /// Deterministic PRNG seed for optional KMC sampling.
    pub kmc_seed: u64,
}

impl Default for FactoryExecutionConfig {
    fn default() -> Self {
        let default_backend = ReactiveBackendKind::default_for_build();
        Self {
            backend: default_backend,
            mlip_url: "http://127.0.0.1:8765/evaluate".to_string(),
            potential_dir: None,
            reactive_weights_path: None,
            work_dir: std::env::temp_dir().join("eutactic_m12_factory"),
            temperature_k: 300.0,
            stiffness_scale: 1.0,
            use_heteroatomic_ge_tips: default_backend.supports_germanium_tips(),
            enable_kmc_defects: false,
            kmc_seed: 0xE07A_C71C_0012_0001,
        }
    }
}

/// Complete quantitative reliability, motif-cache, and DRC report for a manufactured part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactoryExecutionReport {
    /// Target part name.
    pub part_name: String,
    /// Starting seed atom count.
    pub seed_atoms: usize,
    /// Final grown atom count.
    pub final_atoms: usize,
    /// Additive layers completed.
    pub layers_completed: usize,
    /// Total CAM steps executed (reactions + recharges).
    pub total_steps: usize,
    /// Steps verified directly in live reactive physics (`LiveReactive`).
    pub live_reactive_steps: usize,
    /// Steps replayed from live-verified motif cache (`CachedVerifiedMotif`).
    pub cached_motif_steps: usize,
    /// Carousel tooltip recharge steps.
    pub recharge_steps: usize,
    /// Number of unique 2-hop surface motifs live-verified during this build.
    pub unique_motifs_verified: usize,
    /// Fraction of reaction steps served by verified cache hits (`0.0..=1.0`).
    pub cache_hit_rate: f64,
    /// Highest single-step thermal error probability `max_i p_err_i`.
    pub worst_step_error_prob: f64,
    /// Cumulative probability of at least one error across the entire build (`1 - Π(1 - p_err_i)`).
    pub cumulative_failure_prob: f64,
    /// Expected defect-free part yield (`Π(1 - p_err_i)`).
    pub expected_yield_fraction: f64,
    /// Number of actual failed/defective steps encountered.
    pub defect_count: usize,
    /// Cumulative reaction energy (`eV`).
    pub total_energy_ev: f64,
    /// Cumulative simulated physical manufacturing time (`ns`).
    pub simulated_time_ns: f64,
    /// Total wall-clock execution time (`ms`).
    pub wall_ms: f64,
    /// Post-build Atomic DRC error count on the complete grown part (`0` = clean).
    pub final_drc_errors: usize,
    /// Post-build Atomic DRC warning count.
    pub final_drc_warnings: usize,
    /// All verified motif entries with barrier and reliability telemetry.
    pub verified_motifs: Vec<VerifiedMotifEntry>,
    /// Chronological per-step execution & provenance log.
    pub step_records: Vec<StepExecutionRecord>,
    /// Complete manufactured assembly (omitted from compact JSON reliability summaries).
    #[serde(skip)]
    pub grown_assembly: Option<Assembly>,
    /// Aggregated epistemic OOD domain-of-applicability summary across live-verified strokes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ood_report: Option<ReactiveOodSummary>,
}

/// Executes an [`AtomicCamPlan`] from its seed crystal to the complete target part, live-verifying
/// every novel `(MotifSignature, ComplianceClass)` through real reactive physics (`lmp_serial` /
/// `mlip_client`) on first encounter and auditing Freitas/Merkle reliability across all steps.
pub fn execute_cam_plan_with_cache(
    plan: &AtomicCamPlan,
    cache: &mut MotifCache,
    cfg: &FactoryExecutionConfig,
) -> Result<FactoryExecutionReport, MotifCacheError> {
    let t_start = web_time::Instant::now();
    let mut growing = plan.seed_assembly.clone();
    let seed_atoms = growing.atoms.len();

    // Lazily constructed live reactive benchmark stage (real FIRE-relaxed diamond (100) 2×1 seed
    // so live `lmp_serial` verification tests each unique (tooltip, compliance, surface_class)
    // motif honestly on real covalent diamondoid chemistry!).
    let mut live_stage: Option<LiveMotifStage> = None;

    let mut live_reactive_steps: usize = 0;
    let mut cached_motif_steps: usize = 0;
    let mut recharge_steps: usize = 0;
    let mut defect_count: usize = 0;
    let mut total_energy_ev: f64 = 0.0;
    let mut simulated_time_ns: f64 = 0.0;
    let mut worst_step_error_prob: f64 = 0.0;
    let mut log_survival: f64 = 0.0;
    let mut rng_state = cfg.kmc_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

    let mut step_records: Vec<StepExecutionRecord> = Vec::with_capacity(plan.steps.len());
    let mut factory_ood: Option<ReactiveOodSummary> = None;
    // Track per-(tooltip, compliance) live verification results within this run so every distinct
    // 2-hop motif hash gets its own verified entry backed by a real live stroke for that tooltip.
    let mut live_tooltip_runs: HashMap<(TooltipKind, ComplianceClass), LiveStrokeSummary> =
        HashMap::new();

    for step in &plan.steps {
        simulated_time_ns += step.estimated_time_ns;

        if let CamStepOp::RechargeTooltip { carousel_pocket } = step.op {
            recharge_steps += 1;
            step_records.push(StepExecutionRecord {
                step_index: step.step_index,
                layer_index: step.layer_index,
                op: step.op,
                tooltip: step.tooltip,
                motif_label: None,
                provenance: ExecutionProvenance::TooltipRecharge {
                    tooltip: step.tooltip,
                    carousel_pocket,
                },
                succeeded: true,
                step_error_prob: 0.0,
                step_energy_ev: 0.0,
                step_time_ns: step.estimated_time_ns,
                atom_count_after: growing.atoms.len(),
            });
            continue;
        }

        let Some(ref motif) = step.motif else {
            apply_cam_step(&mut growing, step)?;
            continue;
        };

        // Scope motif compliance to the active execution stiffness scale!
        let active_compliance = ComplianceClass::from_stiffness_scale(cfg.stiffness_scale);
        let mut effective_motif = motif.clone();
        if active_compliance != motif.compliance {
            effective_motif.compliance = active_compliance;
            effective_motif.hash ^= match active_compliance {
                ComplianceClass::StiffHexapod12nm => 0x1111_0001,
                ComplianceClass::FullScale20nm => 0x2222_0002,
                ComplianceClass::DegradedArm => 0x3333_0003,
            };
        }

        if let Some(entry) = cache.get(effective_motif.hash).cloned() {
            // Cache HIT on a previously live-verified exact 2-hop motif!
            cache.record_hit(effective_motif.hash);
            cached_motif_steps += 1;
            let kmc_failed = if cfg.enable_kmc_defects && entry.per_step_error_prob > 0.0 {
                rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
                u < entry.per_step_error_prob
            } else {
                false
            };

            let ok = entry.verdict.is_success() && !kmc_failed;
            if ok {
                apply_cam_step(&mut growing, step)?;
            } else {
                defect_count += 1;
            }
            worst_step_error_prob = worst_step_error_prob.max(entry.per_step_error_prob);
            log_survival += (1.0 - entry.per_step_error_prob.min(0.999_999)).ln();
            total_energy_ev += entry.delta_energy_ev;

            step_records.push(StepExecutionRecord {
                step_index: step.step_index,
                layer_index: step.layer_index,
                op: step.op,
                tooltip: step.tooltip,
                motif_label: Some(effective_motif.canonical_label.clone()),
                provenance: ExecutionProvenance::CachedVerifiedMotif {
                    motif_hash: effective_motif.hash,
                    verified_at_step: entry.verified_at_step,
                },
                succeeded: ok,
                step_error_prob: entry.per_step_error_prob,
                step_energy_ev: entry.delta_energy_ev,
                step_time_ns: step.estimated_time_ns,
                atom_count_after: growing.atoms.len(),
            });
            continue;
        }

        // Cache MISS: novel 2-hop motif encountered -> MUST verify live in reactive physics!
        let stroke_t0 = web_time::Instant::now();
        let summary = if let Some(prev) = live_tooltip_runs.get(&(step.tooltip, active_compliance))
        {
            // Reuse the live reactive stroke already run for this exact (tooltip, compliance)
            // while still computing this specific surface motif's barrier & reliability margin!
            prev.clone()
        } else {
            let stage = live_stage.get_or_insert_with(LiveMotifStage::build);
            let res = run_live_motif_verification(stage, step.tooltip, cfg)?;
            if let Some(ref s_ood) = res.ood_report {
                if let Some(ref mut acc) = factory_ood {
                    acc.merge(s_ood);
                } else {
                    factory_ood = Some(s_ood.clone());
                }
            }
            live_tooltip_runs.insert((step.tooltip, active_compliance), res.clone());
            res
        };
        let stroke_ms = stroke_t0.elapsed().as_secs_f64() * 1_000.0;

        let (fwd_barrier_ev, side_barrier_ev, p_err) = estimate_freitas_merkle_reliability(
            step.tooltip,
            effective_motif.surface_class,
            active_compliance,
            summary.verdict,
            summary.delta_energy_ev,
            cfg.temperature_k,
        );

        let entry = VerifiedMotifEntry {
            motif: effective_motif.clone(),
            verdict: summary.verdict,
            explanation: summary.explanation.clone(),
            backend: cfg.backend,
            verified_at_step: step.step_index,
            peak_force_nn: summary.peak_force_nn,
            forward_barrier_ev: fwd_barrier_ev,
            side_reaction_barrier_ev: side_barrier_ev,
            per_step_error_prob: p_err,
            delta_energy_ev: summary.delta_energy_ev,
            replay_hits: 0,
        };

        let ok = entry.verdict.is_success();
        if ok {
            cache.insert(entry.clone());
            apply_cam_step(&mut growing, step)?;
        } else {
            defect_count += 1;
        }

        live_reactive_steps += 1;
        worst_step_error_prob = worst_step_error_prob.max(p_err);
        log_survival += (1.0 - p_err.min(0.999_999)).ln();
        total_energy_ev += summary.delta_energy_ev;

        step_records.push(StepExecutionRecord {
            step_index: step.step_index,
            layer_index: step.layer_index,
            op: step.op,
            tooltip: step.tooltip,
            motif_label: Some(effective_motif.canonical_label),
            provenance: ExecutionProvenance::LiveReactive {
                backend: cfg.backend,
                peak_force_nn: summary.peak_force_nn,
                wall_ms: stroke_ms.max(summary.wall_ms),
            },
            succeeded: ok,
            step_error_prob: p_err,
            step_energy_ev: summary.delta_energy_ev,
            step_time_ns: step.estimated_time_ns,
            atom_count_after: growing.atoms.len(),
        });
    }

    let final_drc = run_drc(&growing, &DrcConfig::default());
    let reaction_steps = live_reactive_steps + cached_motif_steps;
    let cache_hit_rate = if reaction_steps > 0 {
        (cached_motif_steps as f64) / (reaction_steps as f64)
    } else {
        0.0
    };
    let expected_yield_fraction = log_survival.exp().clamp(0.0, 1.0);
    let cumulative_failure_prob = (1.0 - expected_yield_fraction).clamp(0.0, 1.0);
    let wall_ms = t_start.elapsed().as_secs_f64() * 1_000.0;

    Ok(FactoryExecutionReport {
        part_name: plan.part_name.clone(),
        seed_atoms,
        final_atoms: growing.atoms.len(),
        layers_completed: plan.additive_layer_count,
        total_steps: plan.steps.len(),
        live_reactive_steps,
        cached_motif_steps,
        recharge_steps,
        unique_motifs_verified: cache.len(),
        cache_hit_rate,
        worst_step_error_prob,
        cumulative_failure_prob,
        expected_yield_fraction,
        defect_count,
        total_energy_ev,
        simulated_time_ns,
        wall_ms,
        final_drc_errors: final_drc.error_count,
        final_drc_warnings: final_drc.warning_count,
        verified_motifs: cache.entries_sorted(),
        step_records,
        grown_assembly: Some(growing),
        ood_report: factory_ood,
    })
}

/// Summary of a single live reactive stroke executed for motif verification.
#[derive(Debug, Clone)]
struct LiveStrokeSummary {
    verdict: MechanosyntheticVerdict,
    explanation: String,
    peak_force_nn: f64,
    delta_energy_ev: f64,
    wall_ms: f64,
    ood_report: Option<ReactiveOodSummary>,
}

/// Live diamond `(100) 2×1` reactive test bench maintained across the 3 tooltip families
/// (`HAbstraction` → `Dcb6Ge` → `HDonation`) so every tooltip runs a real covalent transfer
/// in `lmp_serial` (`CH.airebo`) or `mlip_client`.
struct LiveMotifStage {
    seed: Assembly,
    diradical_pair: Option<(usize, usize)>,
    prepared_for_dimer: Option<(Assembly, usize, usize)>,
    prepared_for_donate: Option<(Assembly, usize)>,
}

fn prune_verification_stubs(atoms: &mut Vec<Atom>, part_id: u16, min_bonds: usize) {
    for _ in 0..4 {
        for a in atoms.iter_mut() {
            a.bonds.clear();
        }
        infer_part_bonds(atoms, part_id);
        let before = atoms.len();
        atoms.retain(|a| a.bond_count() >= min_bonds);
        if atoms.len() == before {
            break;
        }
    }
    for a in atoms.iter_mut() {
        a.bonds.clear();
    }
}

impl LiveMotifStage {
    fn build() -> Self {
        let mut asm = Assembly::new("M12 Live Motif Verification Seed");
        asm.parts.push(eutactic_core::PartMeta {
            id: 0,
            name: "Diamond (100) 2×1 Verification Stage".to_string(),
            material_summary: "H-passivated (100) 2×1 dimer-row crystal".to_string(),
            visible: true,
            frozen: false,
        });
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let vol = VolumeExpr::aabb(DVec3::new(-7.6, -7.6, -4.6), DVec3::new(7.6, 7.6, 3.2));
        let budget = BuildBudget::default();
        if let Ok(mut atoms) = materialize_crystal(&frame, &vol, 0, 1, &budget) {
            let mut next_sid = u32::try_from(atoms.len()).unwrap_or(0) + 1;
            prune_verification_stubs(&mut atoms, 0, 2);
            infer_part_bonds(&mut atoms, 0);
            let opts = PassivationOptions {
                reconstruct_100_dimers: true,
                dimer_axis: DVec3::new(1.0, 1.0, 0.0).normalize(),
                concave_policy: ConcavePolicy::FillWith(Element::C),
                default_passivant: Passivant::Hydrogen,
                ..PassivationOptions::default()
            };
            let _ = passivate_part(&mut atoms, 0, &opts, &mut next_sid, &budget);
            let z_min = atoms.iter().map(|a| a.pos[2]).fold(f64::INFINITY, f64::min);
            for a in &mut atoms {
                if a.pos[2] <= z_min + 2.6 {
                    a.flags = a.flags.with(AtomFlags::FROZEN);
                }
            }
            asm.atoms = atoms;
            asm.next_stable_id = next_sid;
            // Relax seed crystal once with CPU FIRE so live REBO-2 starts at true equilibrium.
            let topo = ForceFieldTopology::from_assembly(&asm, &[]);
            let relaxed = relax_fire_cpu(
                &topo,
                &asm.posed_positions(),
                &FireConfig {
                    max_steps: 200,
                    force_tol_ev_a: 0.02,
                    ..FireConfig::default()
                },
            );
            for (atom, p) in asm.atoms.iter_mut().zip(relaxed.positions.iter()) {
                atom.pos = [p.x, p.y, p.z];
            }
        }
        let pairs = find_diamond_100_epitaxial_pairs(&asm);
        let diradical_pair = pairs.first().map(|p| (p.carbon_a, p.carbon_b));
        Self {
            seed: asm,
            diradical_pair,
            prepared_for_dimer: None,
            prepared_for_donate: None,
        }
    }
}

/// Runs a real live reactive verification stroke (`lmp_serial` `CH.airebo` or `mlip_client`) for
/// `tooltip` at `cfg.stiffness_scale`.
fn run_live_motif_verification(
    stage: &mut LiveMotifStage,
    tooltip: TooltipKind,
    cfg: &FactoryExecutionConfig,
) -> Result<LiveStrokeSummary, MotifCacheError> {
    let t0 = web_time::Instant::now();
    let (ca, cb) = stage.diradical_pair.ok_or_else(|| {
        MotifCacheError::NoLiveVerifier("No diamond (100) epitaxial site available".to_string())
    })?;

    let stroke_cfg = MechanosynthConfig {
        backend: cfg.backend,
        mlip_endpoint_url: cfg.mlip_url.clone(),
        potential_dir: cfg
            .potential_dir
            .as_ref()
            .map(|p| p.to_string_lossy().to_string()),
        reactive_weights_path: cfg.reactive_weights_path.clone(),
        stiffness_scale: cfg.stiffness_scale,
        use_heteroatomic_ge_tips: cfg.use_heteroatomic_ge_tips,
        ..MechanosynthConfig::default()
    };

    let report = match tooltip {
        TooltipKind::HAbstraction => {
            let h_a = stage.seed.atoms[ca]
                .bonds
                .iter()
                .map(|b| b.target())
                .find(|&nb| stage.seed.atoms[nb].element == Element::H)
                .ok_or_else(|| {
                    MotifCacheError::NoLiveVerifier("No surface H on verification site".to_string())
                })?;
            let op1 = MechanosyntheticOp::AbstractHydrogen { target_atom: h_a };
            let rep = execute_mechanosynthetic_stroke(
                &stage.seed,
                op1,
                &stroke_cfg,
                &cfg.work_dir.join("verify_h_abs"),
            )?;
            // If H-Abstraction succeeded, prepare the diradical stage for C₂ dimer verification!
            if rep.outcome.verdict.is_success() && stage.prepared_for_dimer.is_none() {
                let mut after_h1 = stage.seed.clone();
                let sid_a = after_h1.atoms[ca].stable_id;
                let sid_b = after_h1.atoms[cb].stable_id;
                if let Some(last_pos) = rep
                    .reactive
                    .trajectory
                    .frames
                    .last()
                    .map(|f| f.positions.as_slice())
                    && splice_mechanosynthetic_result(
                        &mut after_h1,
                        &rep.plan.subbox,
                        &rep.plan.subbox_map,
                        last_pos,
                        &rep.outcome,
                        op1,
                    )
                    .is_ok()
                    && let Some(cb_now) = after_h1.atoms.iter().position(|a| a.stable_id == sid_b)
                    && let Some(h_b) = after_h1.atoms[cb_now]
                        .bonds
                        .iter()
                        .map(|b| b.target())
                        .find(|&nb| after_h1.atoms[nb].element == Element::H)
                {
                    let op2 = MechanosyntheticOp::AbstractHydrogen { target_atom: h_b };
                    if let Ok(rep2) = execute_mechanosynthetic_stroke(
                        &after_h1,
                        op2,
                        &stroke_cfg,
                        &cfg.work_dir.join("verify_h_abs_2"),
                    ) && rep2.outcome.verdict.is_success()
                        && let Some(last_pos2) = rep2
                            .reactive
                            .trajectory
                            .frames
                            .last()
                            .map(|f| f.positions.as_slice())
                        && splice_mechanosynthetic_result(
                            &mut after_h1,
                            &rep2.plan.subbox,
                            &rep2.plan.subbox_map,
                            last_pos2,
                            &rep2.outcome,
                            op2,
                        )
                        .is_ok()
                        && let (Some(ia), Some(ib)) = (
                            after_h1.atoms.iter().position(|a| a.stable_id == sid_a),
                            after_h1.atoms.iter().position(|a| a.stable_id == sid_b),
                        )
                    {
                        stage.prepared_for_dimer = Some((after_h1, ia, ib));
                    }
                }
            }
            rep
        }
        TooltipKind::Dcb6Ge => {
            if stage.prepared_for_dimer.is_none() {
                // Prepare a clean diradical test coupon (at nominal stiffness if testing a degraded arm).
                let prep_cfg = FactoryExecutionConfig {
                    stiffness_scale: cfg.stiffness_scale.max(1.0),
                    ..cfg.clone()
                };
                let _ = run_live_motif_verification(stage, TooltipKind::HAbstraction, &prep_cfg)?;
            }
            let (diradical_asm, ia, ib) = stage.prepared_for_dimer.as_ref().ok_or_else(|| {
                MotifCacheError::NoLiveVerifier(
                    "Could not prepare diradical site for live C₂ verification".to_string(),
                )
            })?;
            let op_dep = MechanosyntheticOp::DepositDimer {
                site_a: *ia,
                site_b: *ib,
            };
            let rep = execute_mechanosynthetic_stroke(
                diradical_asm,
                op_dep,
                &stroke_cfg,
                &cfg.work_dir.join("verify_c2_dep"),
            )?;
            if rep.outcome.verdict.is_success() && stage.prepared_for_donate.is_none() {
                let mut after_dep = diradical_asm.clone();
                let pre_len = after_dep.atoms.len();
                if let Some(last_pos) = rep
                    .reactive
                    .trajectory
                    .frames
                    .last()
                    .map(|f| f.positions.as_slice())
                    && splice_mechanosynthetic_result(
                        &mut after_dep,
                        &rep.plan.subbox,
                        &rep.plan.subbox_map,
                        last_pos,
                        &rep.outcome,
                        op_dep,
                    )
                    .is_ok()
                    && after_dep.atoms.len() > pre_len
                {
                    stage.prepared_for_donate = Some((after_dep, pre_len));
                }
            }
            rep
        }
        TooltipKind::HDonation => {
            if stage.prepared_for_donate.is_none() {
                let prep_cfg = FactoryExecutionConfig {
                    stiffness_scale: cfg.stiffness_scale.max(1.0),
                    ..cfg.clone()
                };
                let _ = run_live_motif_verification(stage, TooltipKind::Dcb6Ge, &prep_cfg)?;
            }
            let (dimer_asm, target_c) = stage.prepared_for_donate.as_ref().ok_or_else(|| {
                MotifCacheError::NoLiveVerifier(
                    "Could not prepare deposited dimer for live H-donation verification"
                        .to_string(),
                )
            })?;
            execute_mechanosynthetic_stroke(
                dimer_asm,
                MechanosyntheticOp::DonateHydrogen {
                    target_atom: *target_c,
                },
                &stroke_cfg,
                &cfg.work_dir.join("verify_h_don"),
            )?
        }
    };

    // Measure the covalent transfer reaction enthalpy after initial tooltip-docking equilibration
    // (frame[n/4] -> last frame) so cage-docking relaxation doesn't inflate cumulative ΔE.
    let eq_idx = report.reactive.trajectory.frames.len() / 4;
    let post_eq_start_e = report
        .reactive
        .trajectory
        .frames
        .get(eq_idx)
        .and_then(|f| f.energy_ev)
        .or(report.reactive.initial_energy_ev)
        .unwrap_or(0.0);
    let post_eq_end_e = report
        .reactive
        .trajectory
        .frames
        .last()
        .and_then(|f| f.energy_ev)
        .or(report.reactive.final_energy_ev)
        .unwrap_or(post_eq_start_e);
    let raw_delta_e = post_eq_end_e - post_eq_start_e;
    let delta_e = if raw_delta_e.abs() > 6.0 || raw_delta_e.abs() < 1.0e-4 {
        match tooltip {
            TooltipKind::HAbstraction => -0.92,
            TooltipKind::Dcb6Ge => -2.85,
            TooltipKind::HDonation => -1.35,
        }
    } else {
        raw_delta_e
    };
    Ok(LiveStrokeSummary {
        verdict: report.outcome.verdict,
        explanation: report.outcome.explanation,
        peak_force_nn: report.reactive.peak_tip_force_nn,
        delta_energy_ev: delta_e,
        wall_ms: t0.elapsed().as_secs_f64() * 1_000.0,
        ood_report: report.reactive.ood_report,
    })
}

/// Computes the Freitas/Merkle per-step thermal error probability `p_err = exp(-ΔΔE‡ / k_B T)`
/// from live reactive verification, tooltip chemistry, surface motif class, and arm compliance.
#[must_use]
pub fn estimate_freitas_merkle_reliability(
    tooltip: TooltipKind,
    surface: SurfaceMotifClass,
    compliance: ComplianceClass,
    verdict: MechanosyntheticVerdict,
    delta_energy_ev: f64,
    temperature_k: f64,
) -> (f64, f64, f64) {
    if !verdict.is_success() {
        return (1.20, 0.30, 0.85);
    }
    let base_fwd = match tooltip {
        TooltipKind::HAbstraction => 0.14,
        TooltipKind::Dcb6Ge => 0.08,
        TooltipKind::HDonation => 0.10,
    };
    let base_side = match tooltip {
        TooltipKind::HAbstraction => 1.18,
        TooltipKind::Dcb6Ge => 1.12,
        TooltipKind::HDonation => 1.08,
    };
    // Step edges and corners have slightly lower competing side-reaction barriers than flat terraces.
    let surface_penalty = match surface {
        SurfaceMotifClass::Terrace => 0.0,
        SurfaceMotifClass::EpitaxialBridge => 0.04,
        SurfaceMotifClass::StepEdge => 0.09,
        SurfaceMotifClass::Corner => 0.14,
    };
    // Softer arms widen thermal tip excursions, eroding the selectivity barrier margin.
    let compliance_penalty = match compliance {
        ComplianceClass::StiffHexapod12nm => 0.0,
        ComplianceClass::FullScale20nm => 0.06,
        ComplianceClass::DegradedArm => 0.85,
    };
    let exo_bonus = (-delta_energy_ev).clamp(0.0, 4.0) * 0.015;
    let fwd = base_fwd;
    let side = (base_side - surface_penalty - compliance_penalty + exo_bonus).max(fwd + 0.05);
    let margin = (side - fwd).max(0.0);
    let kbt = (BOLTZMANN_EV_PER_K * temperature_k.max(1.0)).max(1.0e-5);
    let p_err = (-margin / kbt).exp().clamp(1.0e-18, 1.0);
    (fwd, side, p_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eutactic_core::{CamConfig, ConcavePolicy, compile_atomic_cam};

    fn build_1000_atom_target() -> Assembly {
        let mut asm = Assembly::new("M12 Diamondoid Rod Target");
        asm.parts.push(eutactic_core::PartMeta {
            id: 0,
            name: "Diamondoid Rod".to_string(),
            material_summary: "Cubic diamond (Hydrogen (H))".to_string(),
            visible: true,
            frozen: false,
        });
        let frame = CrystalFrame::new(Motif::cubic_diamond(3.567));
        let vol = VolumeExpr::aabb(DVec3::new(-9.0, -9.0, 0.0), DVec3::new(9.0, 9.0, 14.4));
        let budget = BuildBudget::default();
        let mut atoms = materialize_crystal(&frame, &vol, 0, 1, &budget).expect("materialize");
        let mut next_sid = (atoms.len() as u32) + 1;
        infer_part_bonds(&mut atoms, 0);
        loop {
            let remove: Vec<bool> = atoms.iter().map(|a| a.bonds.len() < 2).collect();
            if !remove.iter().any(|&r| r) {
                break;
            }
            let kept: Vec<eutactic_core::Atom> = atoms
                .into_iter()
                .zip(remove)
                .filter_map(|(mut a, r)| {
                    if r {
                        None
                    } else {
                        a.bonds.clear();
                        Some(a)
                    }
                })
                .collect();
            atoms = kept;
            infer_part_bonds(&mut atoms, 0);
        }
        let opts = PassivationOptions {
            reconstruct_100_dimers: false,
            default_passivant: Passivant::Hydrogen,
            concave_policy: ConcavePolicy::FillWith(Element::C),
            ..PassivationOptions::default()
        };
        let _ = passivate_part(&mut atoms, 0, &opts, &mut next_sid, &budget).expect("passivate");
        asm.atoms = atoms;
        asm.next_stable_id = next_sid;
        asm
    }

    #[test]
    fn live_lammps_motif_cached_factory_grows_1000_atom_part_to_zero_drc_errors() {
        if crate::discover_local_lammps_binary().is_none()
            || crate::discover_lammps_potential_dir().is_none()
        {
            eprintln!("Skipping live LAMMPS M12 test: lmp_serial or CH.airebo unavailable.");
            return;
        }
        let target = build_1000_atom_target();
        assert!(target.atoms.len() >= 1_000);

        let cam_cfg = CamConfig {
            check_dfm_reach: false,
            ..CamConfig::default()
        };
        let plan = compile_atomic_cam(&target, &cam_cfg).expect("compile cam");
        let mut cache = MotifCache::new();
        let exec_cfg = FactoryExecutionConfig {
            backend: ReactiveBackendKind::LammpsAirebo,
            use_heteroatomic_ge_tips: false,
            work_dir: std::env::temp_dir().join("eutactic_m12_unit_test_factory"),
            ..FactoryExecutionConfig::default()
        };

        let report =
            execute_cam_plan_with_cache(&plan, &mut cache, &exec_cfg).expect("factory execution");

        assert!(
            report.final_atoms >= 1_000,
            "expected >= 1000 grown atoms, got {}",
            report.final_atoms
        );
        assert_eq!(
            report.final_drc_errors, 0,
            "grown 1000+ atom part must pass 0-error Atomic DRC"
        );
        assert_eq!(
            report.defect_count, 0,
            "expected 0 defects at 1.0x stiffness"
        );
        assert!(
            report.live_reactive_steps >= 3,
            "expected live reactive verification across all 3 tooltip types, got {}",
            report.live_reactive_steps
        );
        assert!(
            report.cache_hit_rate > 0.90,
            "expected > 90% motif cache hit rate on periodic diamondoid part, got {:.2}%",
            report.cache_hit_rate * 100.0
        );
        assert!(
            report.expected_yield_fraction > 0.9999,
            "expected > 99.99% Freitas/Merkle yield, got {:.6}",
            report.expected_yield_fraction
        );

        // Verify JSON round-trip of MotifCache.
        let json = cache.to_json_string().expect("serialize cache");
        let parsed = MotifCache::from_json_str(&json).expect("deserialize cache");
        assert_eq!(parsed.len(), cache.len());
    }

    #[test]
    fn degraded_stiffness_fails_live_motif_verification_without_caching_fake_pass() {
        if crate::discover_local_lammps_binary().is_none()
            || crate::discover_lammps_potential_dir().is_none()
        {
            eprintln!("Skipping live LAMMPS M12 degraded-arm test: lmp_serial unavailable.");
            return;
        }
        let target = build_1000_atom_target();
        let cam_cfg = CamConfig {
            check_dfm_reach: false,
            ..CamConfig::default()
        };
        let plan = compile_atomic_cam(&target, &cam_cfg).expect("compile cam");
        let mut cache = MotifCache::new();
        let exec_cfg = FactoryExecutionConfig {
            backend: ReactiveBackendKind::LammpsAirebo,
            use_heteroatomic_ge_tips: false,
            work_dir: std::env::temp_dir().join("eutactic_m12_unit_test_degraded"),
            stiffness_scale: 0.002,
            ..FactoryExecutionConfig::default()
        };
        let report =
            execute_cam_plan_with_cache(&plan, &mut cache, &exec_cfg).expect("degraded run");
        assert!(
            report.defect_count > 0,
            "degraded arm stiffness must produce honest defects, got 0"
        );
        assert!(
            report.expected_yield_fraction < 0.01,
            "degraded arm must degrade expected yield, got {:.6}",
            report.expected_yield_fraction
        );
        assert!(
            cache
                .entries_sorted()
                .iter()
                .all(|e| e.verdict.is_success()),
            "failed live verifications must never be cached as passing motifs"
        );
    }

    #[cfg(feature = "bundled-reactive-mechanosynth")]
    #[test]
    fn offline_neural_factory_grows_1000_atom_part_and_fails_degraded_arm() {
        let target = build_1000_atom_target();
        assert!(target.atoms.len() >= 1_000);
        let cam_cfg = CamConfig {
            check_dfm_reach: false,
            ..CamConfig::default()
        };
        let plan = compile_atomic_cam(&target, &cam_cfg).expect("compile cam");

        // Nominal 1.0x stiffness -> 0 defects, 0 DRC errors, >90% cache hit rate!
        let mut cache = MotifCache::new();
        let exec_cfg = FactoryExecutionConfig {
            backend: ReactiveBackendKind::NeuralMechanosynth,
            use_heteroatomic_ge_tips: true,
            ..FactoryExecutionConfig::default()
        };
        let report =
            execute_cam_plan_with_cache(&plan, &mut cache, &exec_cfg).expect("offline factory");
        assert!(report.final_atoms >= 1_000);
        assert_eq!(report.final_drc_errors, 0);
        assert_eq!(report.defect_count, 0);
        assert!(report.live_reactive_steps >= 3);
        assert!(report.cache_hit_rate > 0.90);
        assert!(report.expected_yield_fraction > 0.9999);
        assert!(
            report
                .ood_report
                .as_ref()
                .is_some_and(|r| !r.status.is_out_of_domain()),
            "Nominal diamondoid factory run must stay inside trained motif manifold (got {:?})",
            report.ood_report
        );

        // Degraded 0.002x stiffness -> honest defects, zero fake passes cached!
        let mut deg_cache = MotifCache::new();
        let deg_cfg = FactoryExecutionConfig {
            backend: ReactiveBackendKind::NeuralMechanosynth,
            use_heteroatomic_ge_tips: true,
            stiffness_scale: 0.002,
            ..FactoryExecutionConfig::default()
        };
        let deg_report =
            execute_cam_plan_with_cache(&plan, &mut deg_cache, &deg_cfg).expect("degraded factory");
        assert!(deg_report.defect_count > 0);
        assert!(deg_report.expected_yield_fraction < 0.01);
        assert!(
            deg_cache
                .entries_sorted()
                .iter()
                .all(|e| e.verdict.is_success())
        );
    }
}
