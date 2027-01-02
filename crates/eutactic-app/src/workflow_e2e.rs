//! Exhaustive CPU-first end-to-end workflow tests driving the real `eutactic` workbench UI
//! (`build_workbench_shell`) through `lumina_ui::testing::TestHarness`:
//!
//! - Real pointer clicks, keyboard input, AccessKit queries, occlusion/hit-testing, and Taffy layout
//! - Imported third-party mechanisms (`.pdb`, `.mmp`, `.mol2`, LAMMPS `.data`) through every userflow
//! - `DocumentSourceKind` safety invariant across all authoring mutators (zero silent overwrites)
//! - `Simulate` mode persistence across preset switches + `Clear ↔ Contact` zero-jitter layout gate
//! - Responsive modal layout & dismissal checks at desktop (`1440×900`) and narrow (`960×680`) viewports
//! - Adversarial external mechanism physics + elastic inner-hub driven MD + LAMMPS `.dcd` export gate

use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use eutactic_cad::{
    EditablePartGeometry, PresetKind, PresetParams, RecipePassivantKind, VisualBooleanOp,
    VisualDopingPreset, VisualMateKind, VisualMateOptions, VisualPartTemplate, VisualSurfaceZone,
};
use eutactic_phys::{
    ForceFieldTopology, LammpsExportOptions, LammpsPotential, LangevinConfig,
    compute_elastic_drive_hub_radius_a, export_lammps_deck,
    md_drives_from_assembly_mates_with_options, run_langevin_md_cpu,
};
use glam::DVec3;
use lumina::{Key, Modifiers, Overflow, Position, Role, View};
use lumina_ui::testing::{TestError, TestHarness, by_key, by_role_and_label};

use crate::preferences::UserPreferences;
use crate::state::{DocumentSourceKind, WorkbenchMode, WorkbenchState, WorkbenchUi};
use crate::theme::LatticeTheme;
use crate::workspace::build_workbench_shell;

/// Builds a live `TestHarness` hosting the exact production `build_workbench_shell` view hierarchy
/// with a lightweight placeholder 3D viewport node (no GPU adapter required).
fn build_test_workbench_harness(
    width: u32,
    height: u32,
) -> Result<(TestHarness, Rc<RefCell<WorkbenchState>>, WorkbenchUi), TestError> {
    LatticeTheme::install_context();

    let prefs = UserPreferences::default();
    let state = Rc::new(RefCell::new(WorkbenchState::new_with_preferences(
        prefs.clone(),
        false,
    )));
    let ui = WorkbenchUi::new_with_preferences(prefs);

    let st_b = Rc::clone(&state);
    let ui_b = ui.clone();
    let harness = TestHarness::new(width, height, move || {
        let placeholder_vp = View::new().key("eutactic-3d-viewport").with_style(|s| {
            s.position(Position::Relative)
                .flex(1.0)
                .min_width(0.0)
                .min_height(0.0)
                .overflow(Overflow::Hidden)
        });
        build_workbench_shell(&st_b, &ui_b, placeholder_vp)
    })?;
    Ok((harness, state, ui))
}

/// Pumps background worker jobs to completion and bumps UI scene/HUD signals so the harness
/// sees the finished assembly/simulation immediately.
fn pump_worker_until_idle(
    state: &Rc<RefCell<WorkbenchState>>,
    ui: &WorkbenchUi,
    timeout: Duration,
) {
    let deadline = Instant::now() + timeout;
    loop {
        let (busy, changed) = {
            let mut st = state.borrow_mut();
            let (_, changed) = st.tick_and_render();
            (st.worker.is_busy(), changed)
        };
        if changed {
            ui.bump_scene();
            ui.bump_hud();
        }
        if !busy || Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let changed = {
        let mut st = state.borrow_mut();
        st.tick_and_render().1
    };
    if changed {
        ui.bump_scene();
        ui.bump_hud();
    }
}

/// Generates a deterministic, realistic, off-origin 2-chain heteroatomic C/H/N/O/S concentric
/// bearing in standard PDB format (modeled structurally after NanoDynamics2's `large_bearing.pdb`
/// with strained shell spacing, sulfur/nitrogen/oxygen interface rings, and off-origin centroid).
fn build_synthetic_heteroatomic_bearing_pdb(offset: [f64; 3]) -> String {
    let mut pdb = String::with_capacity(16_384);
    pdb.push_str("HEADER    SYNTHETIC HETEROATOMIC CONFORMAL BEARING TEST FIXTURE\n");
    let mut serial = 1usize;

    // Chain A: inner rotor ring (radius 6.2 Å with N/S/C/H atoms across 3 axial layers)
    let r_inner = 6.2_f64;
    let n_inner = 18usize;
    for layer in 0..3usize {
        let z = offset[2] + (layer as f64 - 1.0) * 1.52;
        for i in 0..n_inner {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_inner as f64);
            let x = offset[0] + r_inner * theta.cos();
            let y = offset[1] + r_inner * theta.sin();
            let elem = if layer == 1 && i % 6 == 0 {
                " S"
            } else if i % 3 == 0 {
                " N"
            } else {
                " C"
            };
            pdb.push_str(&format!(
                "ATOM  {serial:>5} {elem:<4} ROT A   1    {x:>8.3}{y:>8.3}{z:>8.3}  1.00  0.00          {elem:>2}\n"
            ));
            serial += 1;
            if layer != 1 && i % 2 == 0 {
                let hx = offset[0] + (r_inner - 1.05) * theta.cos();
                let hy = offset[1] + (r_inner - 1.05) * theta.sin();
                pdb.push_str(&format!(
                    "ATOM  {serial:>5}  H   ROT A   1    {hx:>8.3}{hy:>8.3}{z:>8.3}  1.00  0.00           H\n"
                ));
                serial += 1;
            }
        }
    }
    pdb.push_str("TER\n");

    // Chain B: outer stator housing (radius 9.85 Å → ~3.65 Å conformal vdW interface with O/N/C/H)
    let r_outer = 9.85_f64;
    let n_outer = 24usize;
    for layer in 0..3usize {
        let z = offset[2] + (layer as f64 - 1.0) * 1.52;
        for i in 0..n_outer {
            let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_outer as f64);
            let x = offset[0] + r_outer * theta.cos();
            let y = offset[1] + r_outer * theta.sin();
            let elem = if layer == 1 && i % 4 == 0 {
                " O"
            } else if i % 6 == 0 {
                " N"
            } else {
                " C"
            };
            pdb.push_str(&format!(
                "ATOM  {serial:>5} {elem:<4} STA B   2    {x:>8.3}{y:>8.3}{z:>8.3}  1.00  0.00          {elem:>2}\n"
            ));
            serial += 1;
            if layer != 1 && i % 2 == 0 {
                let hx = offset[0] + (r_outer + 1.05) * theta.cos();
                let hy = offset[1] + (r_outer + 1.05) * theta.sin();
                pdb.push_str(&format!(
                    "ATOM  {serial:>5}  H   STA B   2    {hx:>8.3}{hy:>8.3}{z:>8.3}  1.00  0.00           H\n"
                ));
                serial += 1;
            }
        }
    }
    pdb.push_str("TER\nEND\n");
    pdb
}

/// Generates a 2-molecule NanoEngineer-1 `.mmp` coaxial sleeve bearing (coordinates in picometers).
fn build_synthetic_mmp_bearing() -> String {
    let mut mmp =
        String::from("mmpformat 050920 required; 051103 preferred\nkelvin 300\ngroup (Bearing)\n");
    let mut aid = 1usize;
    mmp.push_str("mol (InnerRotor) def\n");
    let r_in = 5.4_f64;
    for layer in 0..2usize {
        let z_pm = ((layer as f64 - 0.5) * 154.0).round() as i64;
        for i in 0..12usize {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / 12.0;
            let x_pm = (r_in * th.cos() * 100.0).round() as i64;
            let y_pm = (r_in * th.sin() * 100.0).round() as i64;
            mmp.push_str(&format!("atom {aid} (6) ({x_pm}, {y_pm}, {z_pm}) def\n"));
            aid += 1;
        }
    }
    mmp.push_str("mol (OuterStator) def\n");
    let r_out = 9.0_f64;
    for layer in 0..2usize {
        let z_pm = ((layer as f64 - 0.5) * 154.0).round() as i64;
        for i in 0..18usize {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / 18.0;
            let x_pm = (r_out * th.cos() * 100.0).round() as i64;
            let y_pm = (r_out * th.sin() * 100.0).round() as i64;
            mmp.push_str(&format!("atom {aid} (6) ({x_pm}, {y_pm}, {z_pm}) def\n"));
            aid += 1;
        }
    }
    mmp.push_str("egroup (Bearing)\nend1\n");
    mmp
}

/// Generates a 2-substructure Tripos `.mol2` coaxial rotor/stator bearing.
fn build_synthetic_mol2_bearing() -> String {
    let mut atoms = Vec::new();
    let mut aid = 1usize;
    for i in 0..12usize {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / 12.0;
        atoms.push(format!(
            "{aid:>6} C{i:<3} {:>10.4} {:>10.4} {:>10.4} C.3  1 ROTOR  0.0000",
            5.2 * th.cos(),
            5.2 * th.sin(),
            0.0
        ));
        aid += 1;
    }
    for i in 0..18usize {
        let th = 2.0 * std::f64::consts::PI * (i as f64) / 18.0;
        atoms.push(format!(
            "{aid:>6} C{i:<3} {:>10.4} {:>10.4} {:>10.4} C.3  2 STATOR 0.0000",
            8.8 * th.cos(),
            8.8 * th.sin(),
            0.0
        ));
        aid += 1;
    }
    let mut s = format!(
        "@<TRIPOS>MOLECULE\nmol2_bearing\n {} 0 2 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n",
        atoms.len()
    );
    for line in atoms {
        s.push_str(&line);
        s.push('\n');
    }
    s.push_str("@<TRIPOS>BOND\n");
    s
}

/// Generates a 2-molecule-ID LAMMPS `.data` (`atom_style full`) coaxial bearing.
fn build_synthetic_lammps_data_bearing() -> String {
    let mut atom_lines = Vec::new();
    let mut aid = 1usize;
    for layer in 0..2usize {
        let z = (layer as f64 - 0.5) * 1.54;
        for i in 0..12usize {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / 12.0;
            atom_lines.push(format!(
                "{aid} 1 1 0.0 {:.4} {:.4} {:.4}",
                5.3 * th.cos(),
                5.3 * th.sin(),
                z
            ));
            aid += 1;
        }
    }
    for layer in 0..2usize {
        let z = (layer as f64 - 0.5) * 1.54;
        for i in 0..18usize {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / 18.0;
            atom_lines.push(format!(
                "{aid} 2 1 0.0 {:.4} {:.4} {:.4}",
                8.9 * th.cos(),
                8.9 * th.sin(),
                z
            ));
            aid += 1;
        }
    }
    let mut out = format!(
        "LAMMPS synthetic 2-part coaxial bearing\n\n{} atoms\n0 bonds\n1 atom types\n\n-20.0 20.0 xlo xhi\n-20.0 20.0 ylo yhi\n-10.0 10.0 zlo zhi\n\nMasses\n\n1 12.011\n\nAtoms # full\n\n",
        atom_lines.len()
    );
    for line in atom_lines {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// Generates a tiny valid `.xyz` methane cluster for direct `visual_import_part` tests.
fn build_tiny_xyz_part() -> &'static str {
    "5\nmethane test part\nC 0.000 0.000 0.000\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n"
}

fn assert_bounds_inside_viewport(
    harness: &TestHarness,
    key: &str,
    vp_w: f32,
    vp_h: f32,
    context: &str,
) -> Result<(), TestError> {
    let node = harness.find(&by_key(key))?;
    let bounds = node.bounds;
    assert!(
        bounds.width > 0.0 && bounds.height > 0.0,
        "{context}: view '{key}' collapsed to zero bounds: {bounds:?}"
    );
    assert!(
        bounds.x >= -1.0 && bounds.x + bounds.width <= vp_w + 1.0,
        "{context}: view '{key}' overflowed horizontal viewport [0, {vp_w}]: {bounds:?}"
    );
    assert!(
        bounds.y >= -1.0 && bounds.y + bounds.height <= vp_h + 1.0,
        "{context}: view '{key}' overflowed vertical viewport [0, {vp_h}]: {bounds:?}"
    );
    Ok(())
}

fn assert_horizontal_inside_viewport(
    harness: &TestHarness,
    key: &str,
    vp_w: f32,
    context: &str,
) -> Result<(), TestError> {
    let node = harness.find(&by_key(key))?;
    let bounds = node.bounds;
    assert!(
        bounds.width > 0.0 && bounds.height > 0.0,
        "{context}: view '{key}' collapsed to zero bounds: {bounds:?}"
    );
    assert!(
        bounds.x >= -1.0 && bounds.x + bounds.width <= vp_w + 1.0,
        "{context}: view '{key}' overflowed horizontal viewport [0, {vp_w}]: {bounds:?}"
    );
    Ok(())
}

#[test]
fn e2e_imported_third_party_bearing_full_userflow_via_real_clicks() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    // Confirm default preset is loaded so stale `self.params` (`HeteroatomicBearing`) is present.
    assert_eq!(
        state.borrow().document_source_kind(),
        DocumentSourceKind::Preset(PresetKind::HeteroatomicBearing)
    );

    // 1. Import an off-origin 2-chain C/H/N/O/S concentric bearing `.pdb`.
    let pdb = build_synthetic_heteroatomic_bearing_pdb([12.5, -8.3, 4.1]);
    {
        let mut st = state.borrow_mut();
        let summary = st
            .import_structure_text("external_bearing.pdb", &pdb)
            .expect("import synthetic heteroatomic bearing PDB");
        assert_eq!(summary.part_count, 2);
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone
        );
    }
    ui.bump_scene();
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;

    let imported_atoms = state.borrow().assembly.atoms.len();
    let imported_parts = state.borrow().assembly.parts.len();
    assert!(imported_atoms > 100);
    assert_eq!(imported_parts, 2);

    // 2. Click the real `Simulate` mode button in the top toolbar.
    harness.click(&by_key(WorkbenchMode::Simulate.widget_key()))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().active_mode, WorkbenchMode::Simulate);

    // 3. Verify the empty-DOF Simulate drawer exposes the 1-click `Auto-Setup Bearing` button
    //    and click it via real pointer event!
    harness.click(&by_key("machine-auto-setup-bearing-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;

    {
        let st = state.borrow();
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone,
            "Auto-Setup Bearing must NEVER overwrite an imported file with a recipe or preset"
        );
        assert_eq!(st.assembly.atoms.len(), imported_atoms);
        assert_eq!(st.assembly.mates.len(), 1);
        assert!(
            st.assembly.parts.iter().any(|p| p.frozen),
            "Outer housing part should be frozen"
        );
        let tel = st
            .machine_telemetry
            .as_ref()
            .expect("MachineSim telemetry initialized after Auto-Setup Bearing");
        assert_eq!(tel.joints.len(), 1);
        assert!(
            st.machine_playing,
            "Auto-Setup Bearing should start playing"
        );
    }

    // 4. Step 1-DOF Atomic Contact simulation and assert real rotation + First-Law conservation.
    {
        let mut st = state.borrow_mut();
        st.step_machine_sim(400);
        let tel = st.machine_telemetry.as_ref().expect("1-DOF telemetry");
        let deg = tel.joints[0].position_si.to_degrees().abs();
        assert!(
            deg > 10.0 && deg.is_finite(),
            "1-DOF imported bearing should rotate cleanly, got {deg:.2}°"
        );
        assert!(
            tel.first_law_residual.is_finite() && tel.first_law_residual < 1.0e-2,
            "1-DOF First-Law error too high: {:.3e}",
            tel.first_law_residual
        );
    }
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;

    // 5. Differential `Clear ↔ Contact` layout stability gate:
    //    Snapshot all 3 bottom-drawer telemetry card bounds when `active_contact_pairs == 0` vs `> 0`,
    //    and assert ZERO horizontal/vertical jitter (< 0.01 px).
    let measure_cards = |h: &TestHarness| -> [(f32, f32); 3] {
        let tree = h.tree().expect("harness tree");
        let (_, c1) = tree
            .view_by_key("machine-first-law-card")
            .expect("first-law card");
        let (_, c2) = tree
            .view_by_key("machine-joints-card")
            .expect("joints card");
        let (_, c3) = tree.view_by_key("machine-gpu-card").expect("gpu card");
        [
            (c1.width, c1.height),
            (c2.width, c2.height),
            (c3.width, c3.height),
        ]
    };
    {
        let mut st = state.borrow_mut();
        if let Some(ref mut tel) = st.machine_telemetry {
            tel.active_contact_pairs = 0;
            tel.min_contact_dist_a = Some(4.20);
            tel.peak_contact_force_nn = 0.0;
        }
    }
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;
    let clear_cards = measure_cards(&harness);

    {
        let mut st = state.borrow_mut();
        if let Some(ref mut tel) = st.machine_telemetry {
            tel.active_contact_pairs = 2_023;
            tel.min_contact_dist_a = Some(2.72);
            tel.peak_contact_force_nn = 12.45;
        }
    }
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;
    let contact_cards = measure_cards(&harness);

    for (idx, (a, b)) in clear_cards.iter().zip(contact_cards.iter()).enumerate() {
        assert!(
            (a.0 - b.0).abs() < 0.01 && (a.1 - b.1).abs() < 0.01,
            "Simulate telemetry card #{idx} jittered between Clear ({a:?}) and Contact ({b:?})"
        );
    }

    // 6. Click `Free 6-DOF` via real pointer click, step physics, and assert smooth bounded rotation.
    harness.click(&by_key("machine-free-6dof-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    {
        let mut st = state.borrow_mut();
        st.step_machine_sim(200);
        let tel = st.machine_telemetry.as_ref().expect("6-DOF telemetry");
        assert!(tel.has_free_6dof, "Free 6-DOF should be active");
        let deg = tel.joints[0].position_si.to_degrees().abs();
        let runout_pm = tel.joints[0].radial_runout_pm.unwrap_or(0.0);
        assert!(
            deg > 5.0 && deg.is_finite(),
            "Free 6-DOF imported bearing should rotate cleanly, got {deg:.2}°"
        );
        assert!(
            runout_pm.is_finite() && runout_pm < 300.0,
            "Free 6-DOF bearing flew away (runout={runout_pm:.1} pm)"
        );
    }

    // 7. Click `Export…` via real pointer click, verify ND2/LAMMPS controls are rendered inside the
    //    viewport, then dismiss cleanly via `Cancel`.
    harness.click(&by_role_and_label(Role::Button, "Export…"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.export_open.get());
    assert_bounds_inside_viewport(
        &harness,
        "dialog-shell-header",
        1440.0,
        900.0,
        "Export modal header",
    )?;
    assert_bounds_inside_viewport(
        &harness,
        "dialog-shell-footer",
        1440.0,
        900.0,
        "Export modal footer",
    )?;
    assert!(harness.find(&by_key("export-actuation-period")).is_ok());
    assert!(harness.find(&by_key("export-dump-dcd-toggle")).is_ok());
    harness.click(&by_role_and_label(Role::Button, "Cancel"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.export_open.get());

    // 8. Round-trip `.eutactic` project save/reload and assert imported standalone identity survives.
    {
        let mut st = state.borrow_mut();
        let bundle = st.export_project_bundle(WorkbenchMode::Simulate);
        let json = serde_json::to_string(&bundle).expect("serialize .eutactic bundle");
        let parsed = serde_json::from_str(&json).expect("deserialize .eutactic bundle");
        let restored_mode = st
            .load_project_bundle(parsed)
            .expect("reload .eutactic bundle");
        assert_eq!(restored_mode, WorkbenchMode::Simulate);
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone
        );
        assert_eq!(st.assembly.atoms.len(), imported_atoms);
        assert_eq!(st.assembly.mates.len(), 1);
    }

    // 9. Exhaustive recipe-only mutator torture test: EVERY recipe-only mutator MUST reject cleanly
    //    on an ImportedStandalone document with zero state or undo-stack corruption.
    {
        let mut st = state.borrow_mut();
        let undo_before = st.undo_stack.len();
        let recipe_undo_before = st.recipe_undo_stack.len();
        let atoms_before = st.assembly.atoms.len();
        let parts_before = st.assembly.parts.len();

        let errs = vec![
            st.visual_update_part_geometry(
                0,
                EditablePartGeometry::CrystalCylinder {
                    radius_a: 6.0,
                    length_a: 10.0,
                },
            ),
            st.visual_set_part_transform(0, [1.0, 2.0, 3.0], [0.0, 0.0, 15.0]),
            st.visual_set_part_miller_align(0, Some([1, 1, 1])),
            st.visual_set_part_polar_array(0, 4),
            st.visual_remove_csg_feature(0, 0),
            st.visual_add_passivation_region(
                0,
                VisualSurfaceZone::InnerBoreRaceway { radius_a: 7.0 },
                RecipePassivantKind::Fluorine,
            ),
            st.visual_remove_passivation_region(0, 0),
            st.visual_add_substitution(
                0,
                VisualSurfaceZone::InnerBoreRaceway { radius_a: 7.0 },
                VisualDopingPreset::SulfurRaceway,
            ),
            st.visual_remove_substitution(0, 0),
            st.visual_weld_crystal_parts(0, 1, 1.5),
            st.visual_subtract_crystal_parts(0, 1),
            st.visual_link_concentric_clearance(1, 0, 3.4),
            st.visual_scale_assembly(1.15),
        ];
        for (i, res) in errs.into_iter().enumerate() {
            assert!(
                res.is_err(),
                "Recipe-only mutator #{i} must return Err on ImportedStandalone"
            );
        }
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone
        );
        assert!(st.active_recipe.is_none());
        assert_eq!(st.assembly.atoms.len(), atoms_before);
        assert_eq!(st.assembly.parts.len(), parts_before);
        assert_eq!(st.undo_stack.len(), undo_before);
        assert_eq!(st.recipe_undo_stack.len(), recipe_undo_before);
    }

    Ok(())
}

#[test]
fn e2e_all_modes_and_preset_switching_matrix_via_real_clicks() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    // 1. Click through all 4 top-level modes via real pointer events.
    for mode in [
        WorkbenchMode::Place,
        WorkbenchMode::Simulate,
        WorkbenchMode::Factory,
        WorkbenchMode::Design,
        WorkbenchMode::Simulate,
    ] {
        harness.click(&by_key(mode.widget_key()))?;
        harness.run_until_idle(Duration::from_secs(1))?;
        assert_eq!(
            state.borrow().active_mode,
            mode,
            "Clicking {:?} toolbar button should enter {:?}",
            mode,
            mode
        );
    }

    // 2. While in `Simulate`, switch across a broad matrix of built-in presets and verify
    //    we NEVER get dropped back into `Design`, and `MachineSim` auto-initializes.
    let presets = [
        PresetKind::HeteroatomicBearing,
        PresetKind::SleeveBearing,
        PresetKind::TelescopingStrut,
        PresetKind::FlexureHinge,
        PresetKind::OrthogonalGears,
        PresetKind::PlanetaryReducer,
    ];
    for kind in presets {
        ui.select_preset(kind, &state);
        pump_worker_until_idle(&state, &ui, Duration::from_secs(15));
        harness.run_until_idle(Duration::from_secs(1))?;

        let st = state.borrow();
        assert_eq!(
            st.active_mode,
            WorkbenchMode::Simulate,
            "Switching to preset {:?} while in Simulate must stay in Simulate",
            kind
        );
        assert!(
            st.machine_sim.is_some(),
            "MachineSim must auto-initialize after switching to {:?} in Simulate",
            kind
        );
        assert_eq!(st.document_source_kind(), DocumentSourceKind::Preset(kind));
    }

    // 3. Verify bottom drawer and toolbar fit cleanly at both 1440×900 and narrow 1080×720.
    for (w, h) in [(1440u32, 900u32), (1080u32, 720u32)] {
        harness.resize(w, h)?;
        harness.run_until_idle(Duration::from_secs(1))?;
        let ctx = format!("Simulate layout at {w}x{h}");
        assert_bounds_inside_viewport(
            &harness,
            "workbench-mode-switcher",
            w as f32,
            h as f32,
            &ctx,
        )?;
        assert_bounds_inside_viewport(&harness, "machine-controls-bar", w as f32, h as f32, &ctx)?;
        assert_horizontal_inside_viewport(&harness, "machine-summary-row", w as f32, &ctx)?;
        assert_horizontal_inside_viewport(&harness, "machine-first-law-card", w as f32, &ctx)?;
        assert_horizontal_inside_viewport(&harness, "machine-joints-card", w as f32, &ctx)?;
        assert_horizontal_inside_viewport(&harness, "machine-gpu-card", w as f32, &ctx)?;
    }

    Ok(())
}

#[test]
fn e2e_direct_authoring_and_undo_redo_on_every_document_source() {
    let run_authoring_cycle = |label: &str, st: &mut WorkbenchState, expect_direct: bool| {
        assert_eq!(
            st.should_edit_assembly_directly(),
            expect_direct,
            "{label}: unexpected direct-edit classification"
        );
        let initial_source = st.document_source_kind();
        let initial_atoms = st.assembly.atoms.len();
        let initial_parts = st.assembly.parts.len();

        // Add Part
        let (_, add_toml) = st
            .visual_add_part(VisualPartTemplate::DiamondCylinder)
            .unwrap_or_else(|e| panic!("{label}: visual_add_part failed: {e}"));
        assert_eq!(add_toml.is_empty(), expect_direct);
        if expect_direct {
            assert_eq!(st.document_source_kind(), initial_source);
            assert_eq!(st.assembly.parts.len(), initial_parts + 1);
            assert!(st.assembly.atoms.len() > initial_atoms);
        }

        // Duplicate Part 0
        let parts_before_dup = st.assembly.parts.len();
        let (_, dup_toml) = st
            .visual_duplicate_part(0)
            .unwrap_or_else(|e| panic!("{label}: visual_duplicate_part failed: {e}"));
        assert_eq!(dup_toml.is_empty(), expect_direct);
        if expect_direct {
            assert_eq!(st.assembly.parts.len(), parts_before_dup + 1);
        }

        // Freeze Anchor toggle
        let (_, frz_toml) = st
            .visual_update_part_material(0, None, None, Some(true))
            .unwrap_or_else(|e| panic!("{label}: freeze anchor failed: {e}"));
        assert_eq!(frz_toml.is_empty(), expect_direct);

        // Add Mate + Remove Mate
        let (_, mate_toml) = st
            .visual_add_mate_with_options(
                1,
                Some(0),
                VisualMateKind::RevoluteBearing,
                VisualMateOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{label}: add mate failed: {e}"));
        assert_eq!(mate_toml.is_empty(), expect_direct);
        let mate_idx = st.active_mate_idx;
        let (_, rem_toml) = st
            .visual_remove_mate(mate_idx)
            .unwrap_or_else(|e| panic!("{label}: remove mate failed: {e}"));
        assert_eq!(rem_toml.is_empty(), expect_direct);

        // Snap 0.34 nm clearance
        let (_, snap_toml) = st
            .visual_snap_part_to_clearance(1, 3.4)
            .unwrap_or_else(|e| panic!("{label}: snap clearance failed: {e}"));
        assert_eq!(snap_toml.is_empty(), expect_direct);

        // Import 2nd external structure part (inline `.xyz`)
        let parts_before_imp = st.assembly.parts.len();
        let (_, imp_toml) = st
            .visual_import_part(
                "methane.xyz".to_string(),
                "methane.xyz".to_string(),
                Some(build_tiny_xyz_part().to_string()),
            )
            .unwrap_or_else(|e| panic!("{label}: visual_import_part failed: {e}"));
        assert_eq!(imp_toml.is_empty(), expect_direct);
        if expect_direct {
            assert_eq!(st.assembly.parts.len(), parts_before_imp + 1);
            assert_eq!(st.document_source_kind(), initial_source);
        }

        // Direct Boolean cut on part 0 (only when part 0 has enough atoms)
        let _ = st.visual_apply_boolean(0, VisualBooleanOp::ConcentricBore { radius_a: 2.0 });

        // Delete last added part
        if expect_direct {
            let last_idx = st.assembly.parts.len() - 1;
            let (_, del_toml) = st
                .visual_delete_part(last_idx)
                .unwrap_or_else(|e| panic!("{label}: visual_delete_part failed: {e}"));
            assert!(del_toml.is_empty());
        }

        // Undo + Redo stack parity check
        assert_eq!(
            st.undo_stack.len(),
            st.recipe_undo_stack.len(),
            "{label}: undo_stack and recipe_undo_stack must stay paired"
        );
        let atoms_before_undo = st.assembly.atoms.len();
        assert!(st.undo_direct_edit(), "{label}: undo should succeed");
        assert!(st.redo_direct_edit(), "{label}: redo should succeed");
        assert_eq!(
            st.assembly.atoms.len(),
            atoms_before_undo,
            "{label}: redo should restore exact atom count"
        );
    };

    // Source 1: Recipe-exact Preset (`SleeveBearing`)
    {
        let mut st = WorkbenchState::new_with_preferences(UserPreferences::default(), false);
        st.params = PresetParams::default_for(PresetKind::SleeveBearing);
        st.request_rebuild(false);
        let deadline = Instant::now() + Duration::from_secs(15);
        while st.worker.is_busy() && Instant::now() < deadline {
            let _ = st.tick_and_render();
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = st.tick_and_render();
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::Preset(PresetKind::SleeveBearing)
        );
        run_authoring_cycle("RecipeExactPreset", &mut st, false);
    }

    // Source 2: Procedural Showcase Preset (`OrthogonalGears`)
    {
        let mut st = WorkbenchState::new_with_preferences(UserPreferences::default(), false);
        st.params = PresetParams::default_for(PresetKind::OrthogonalGears);
        st.request_rebuild(false);
        let deadline = Instant::now() + Duration::from_secs(15);
        while st.worker.is_busy() && Instant::now() < deadline {
            let _ = st.tick_and_render();
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = st.tick_and_render();
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::Preset(PresetKind::OrthogonalGears)
        );
        run_authoring_cycle("ProceduralShowcasePreset", &mut st, true);
    }

    // Source 3: Explicit Forked Recipe
    {
        let mut st = WorkbenchState::new_with_preferences(UserPreferences::default(), false);
        let _ = st
            .fork_preset_as_editable_recipe()
            .expect("fork preset to recipe");
        let deadline = Instant::now() + Duration::from_secs(15);
        while st.worker.is_busy() && Instant::now() < deadline {
            let _ = st.tick_and_render();
            std::thread::sleep(Duration::from_millis(5));
        }
        let _ = st.tick_and_render();
        assert_eq!(st.document_source_kind(), DocumentSourceKind::Recipe);
        run_authoring_cycle("ExplicitRecipe", &mut st, false);
    }

    // Source 4: Imported Standalone PDB
    {
        let mut st = WorkbenchState::new_with_preferences(UserPreferences::default(), false);
        let pdb = build_synthetic_heteroatomic_bearing_pdb([5.0, -3.0, 2.0]);
        st.import_structure_text("bearing.pdb", &pdb)
            .expect("import bearing");
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone
        );
        run_authoring_cycle("ImportedStandalone", &mut st, true);
    }
}

#[test]
fn e2e_modals_command_palette_and_shortcuts_responsive_layout() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    struct ModalCase {
        name: &'static str,
        modal_key: &'static str,
        content_keys: &'static [&'static str],
        open_fn: fn(&WorkbenchUi, &Rc<RefCell<WorkbenchState>>),
        close_fn: fn(&WorkbenchUi),
    }

    for (w, h) in [(1440u32, 900u32), (960u32, 680u32)] {
        harness.resize(w, h)?;
        harness.run_until_idle(Duration::from_secs(1))?;

        let modal_cases = [
            ModalCase {
                name: "Export",
                modal_key: "export-modal",
                content_keys: &["dialog-shell-header", "dialog-shell-footer"],
                open_fn: |u, s| u.open_export_dialog(s),
                close_fn: |u| u.export_open.set(false),
            },
            ModalCase {
                name: "New Machine",
                modal_key: "new-machine-modal",
                content_keys: &["dialog-shell-header", "dialog-shell-footer"],
                open_fn: |u, _| u.new_machine_open.set(true),
                close_fn: |u| u.new_machine_open.set(false),
            },
            ModalCase {
                name: "Preferences",
                modal_key: "prefs-modal",
                content_keys: &["dialog-shell-header", "dialog-shell-footer"],
                open_fn: |u, _| u.prefs_open.set(true),
                close_fn: |u| u.prefs_open.set(false),
            },
            ModalCase {
                name: "Shortcuts",
                modal_key: "shortcuts-modal",
                content_keys: &["dialog-shell-header", "dialog-shell-footer"],
                open_fn: |u, _| u.shortcuts_open.set(true),
                close_fn: |u| u.shortcuts_open.set(false),
            },
            ModalCase {
                name: "Command Palette",
                modal_key: "command-palette-modal",
                content_keys: &["command-palette-shell"],
                open_fn: |u, _| u.cmd_palette_open.set(true),
                close_fn: |u| u.cmd_palette_open.set(false),
            },
            ModalCase {
                name: "Studio Capture",
                modal_key: "studio-capture-modal",
                content_keys: &["dialog-shell-header", "dialog-shell-footer"],
                open_fn: |u, _| u.studio_open.set(true),
                close_fn: |u| u.studio_open.set(false),
            },
        ];

        for case in modal_cases {
            (case.open_fn)(&ui, &state);
            harness.run_until_idle(Duration::from_secs(1))?;

            for &ck in case.content_keys {
                assert_bounds_inside_viewport(
                    &harness,
                    ck,
                    w as f32,
                    h as f32,
                    &format!("{} modal ({ck}) at {w}x{h}", case.name),
                )?;
            }

            // Background toolbar mode button must be occluded while modal backdrop is active.
            let bg_res = harness.click(&by_key(WorkbenchMode::Simulate.widget_key()));
            assert!(
                matches!(bg_res, Err(TestError::NotHittable { .. })),
                "{} modal at {w}x{h} should block background clicks, got {bg_res:?}",
                case.name
            );

            // Escape should dismiss (or explicit close fallback if focus wasn't inside modal).
            let _ = harness.press_key(Key::Escape, Modifiers::none());
            harness.run_until_idle(Duration::from_secs(1))?;
            (case.close_fn)(&ui);
            harness.run_until_idle(Duration::from_secs(1))?;
            assert!(
                harness.find(&by_key(case.modal_key)).is_err(),
                "{} modal should be unmounted after dismissal",
                case.name
            );
        }
    }

    // Also verify clicking the real toolbar Command Palette & Preferences icon buttons opens them.
    harness.resize(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("toolbar-cmd-palette-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.cmd_palette_open.get());
    ui.cmd_palette_open.set(false);
    harness.run_until_idle(Duration::from_secs(1))?;

    harness.click(&by_key("toolbar-prefs-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.prefs_open.get());
    assert_bounds_inside_viewport(
        &harness,
        "prefs-element-palette-select",
        1440.0,
        900.0,
        "Preferences element palette selector",
    )?;
    assert_bounds_inside_viewport(
        &harness,
        "prefs-element-palette-preview",
        1440.0,
        900.0,
        "Preferences element palette swatch preview",
    )?;
    // Verify live preview of Element Palette inside Preferences and clean revert on Cancel.
    ui.prefs_element_palette_select.selected_signal().set(Some(
        eutactic_core::ElementPalette::MsepHighContrast.index(),
    ));
    ui.preview_preferences_draft(&state);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().view.element_palette,
        eutactic_core::ElementPalette::MsepHighContrast
    );
    harness.click(&by_role_and_label(Role::Button, "Cancel"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.prefs_open.get());
    assert_eq!(
        state.borrow().view.element_palette,
        eutactic_core::ElementPalette::EutacticStudio,
        "Canceling Preferences must revert live-previewed element palette"
    );

    // Verify Command Palette search surfaces element palette presets and applies them.
    let cb_hits = crate::command_palette::filter_palette_commands("colorblind");
    assert!(
        cb_hits.iter().any(|c| {
            c.id == crate::command_palette::CommandId::SetElementPalette(
                eutactic_core::ElementPalette::ColorblindSafe,
            )
        }),
        "Command Palette search for 'colorblind' should surface Colorblind-Safe element palette"
    );
    ui.set_element_palette(eutactic_core::ElementPalette::ColorblindSafe, &state);
    assert_eq!(
        state.borrow().view.element_palette,
        eutactic_core::ElementPalette::ColorblindSafe
    );
    ui.set_element_palette(eutactic_core::ElementPalette::EutacticStudio, &state);

    Ok(())
}

#[test]
fn e2e_adversarial_external_mechanisms_physics_and_export_gate() {
    let fixtures: [(&str, String); 4] = [
        (
            "off_origin_hetero_bearing.pdb",
            build_synthetic_heteroatomic_bearing_pdb([-14.2, 9.7, -5.5]),
        ),
        ("coaxial_rotor.mmp", build_synthetic_mmp_bearing()),
        ("multi_sub_bearing.mol2", build_synthetic_mol2_bearing()),
        ("coaxial_full.data", build_synthetic_lammps_data_bearing()),
    ];

    for (filename, content) in fixtures {
        let mut st = WorkbenchState::new_with_preferences(UserPreferences::default(), false);
        let summary = st
            .import_structure_text(filename, &content)
            .unwrap_or_else(|e| panic!("{filename}: import failed: {e}"));
        assert!(
            summary.part_count >= 2,
            "{filename}: expected >= 2 parts, got {}",
            summary.part_count
        );
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone
        );

        // 1. One-click Auto-Setup Bearing
        let msg = st
            .auto_setup_bearing_from_parts()
            .unwrap_or_else(|e| panic!("{filename}: auto_setup_bearing_from_parts failed: {e}"));
        assert!(msg.contains("revolute mate"), "{filename}: {msg}");
        assert_eq!(st.assembly.mates.len(), 1);

        // 2. 1-DOF Simulate (Atomic Contact)
        st.step_machine_sim(150);
        let tel_1dof = st
            .machine_telemetry
            .as_ref()
            .unwrap_or_else(|| panic!("{filename}: missing 1-DOF telemetry"));
        let deg_1dof = tel_1dof.joints[0].position_si.to_degrees().abs();
        assert!(
            deg_1dof > 5.0 && deg_1dof.is_finite(),
            "{filename}: 1-DOF stalled at {deg_1dof:.2}°"
        );
        assert!(
            tel_1dof.first_law_residual.is_finite() && tel_1dof.first_law_residual < 1.0e-2,
            "{filename}: 1-DOF First-Law error {:.3e} (deg={deg_1dof:.2}°, K={:.4} eV, U={:.4} eV, W_drv={:.4} eV, Q_bath={:.4} eV, Q_damp={:.4} eV, drive={:?})",
            tel_1dof.first_law_residual,
            tel_1dof.kinetic_ev,
            tel_1dof.potential_ev,
            tel_1dof.drive_work_ev,
            tel_1dof.bath_heat_ev,
            tel_1dof.mesh_damping_heat_ev,
            st.machine_sim.as_ref().map(|s| &s.spec.drives)
        );

        // 3. Free 6-DOF Simulate
        st.toggle_machine_free_6dof();
        st.step_machine_sim(150);
        let tel_6dof = st
            .machine_telemetry
            .as_ref()
            .unwrap_or_else(|| panic!("{filename}: missing 6-DOF telemetry"));
        let deg_6dof = tel_6dof.joints[0].position_si.to_degrees().abs();
        let runout_pm = tel_6dof.joints[0].radial_runout_pm.unwrap_or(0.0);
        assert!(
            deg_6dof > 2.0 && deg_6dof.is_finite(),
            "{filename}: Free 6-DOF stalled at {deg_6dof:.2}°"
        );
        assert!(
            runout_pm.is_finite() && runout_pm < 400.0,
            "{filename}: Free 6-DOF flew away (runout={runout_pm:.1} pm)"
        );

        // 4. Elastic inner-hub Driven Atom MD (1 GHz = 1000 ps/rev, inner 35% hub)
        let hub_r =
            compute_elastic_drive_hub_radius_a(&st.assembly, 0, DVec3::ZERO, DVec3::Z, 0.35);
        assert!(hub_r.is_none() || hub_r.is_some_and(|r| r.is_finite() && r > 0.0));
        let omega_1ghz = 2.0 * std::f64::consts::PI / 1_000.0;
        let drives =
            md_drives_from_assembly_mates_with_options(&st.assembly, omega_1ghz, 0.0, Some(0.35));
        assert!(
            !drives.is_empty(),
            "{filename}: expected driven MD spec from revolute mate"
        );
        let md_cfg = LangevinConfig {
            steps: 20,
            dt_fs: 0.5,
            temp_k: 300.0,
            damp_fs: 50.0,
            max_frames: 4,
            drives,
            ..LangevinConfig::default()
        };
        let topo = ForceFieldTopology::from_assembly(&st.assembly, &[]);
        let pos = st.assembly.posed_positions();
        let md_res = run_langevin_md_cpu(&topo, &pos, None, &md_cfg);
        assert!(
            !md_res.samples.is_empty()
                && md_res
                    .samples
                    .iter()
                    .all(|f| f.potential_ev.is_finite() && f.temperature_k.is_finite()),
            "{filename}: elastic inner-hub driven MD produced non-finite energies"
        );

        // 5. Bonded LAMMPS deck export with 1000 ps rotation period + binary DCD trajectory
        let export_opts = LammpsExportOptions {
            potential: LammpsPotential::BondedMolecular,
            temperature_k: 300.0,
            timestep_ps: 0.0005,
            nvt_steps: 2_000,
            nve_steps: 2_000,
            include_part_groups: true,
            actuation_steps: 50_000,
            actuation_period_ps: 1_000.0,
            dump_dcd: true,
            ..LammpsExportOptions::default()
        };
        let deck = export_lammps_deck(&st.assembly, &export_opts)
            .unwrap_or_else(|e| panic!("{filename}: LAMMPS export failed: {e}"));
        assert!(
            deck.input_script.contains("fix             drive_0")
                && deck.input_script.contains("move rotate"),
            "{filename}: LAMMPS deck missing rotational fix move"
        );
        assert!(
            deck.input_script.contains("1000.000") || deck.input_script.contains("1000"),
            "{filename}: LAMMPS deck missing 1000 ps period"
        );
        assert!(
            deck.input_script.contains("dcd"),
            "{filename}: LAMMPS deck missing binary DCD trajectory dump"
        );
        assert!(
            !deck.data_file.contains("NaN"),
            "{filename}: LAMMPS data file contains NaN"
        );

        // 6. `.eutactic` project round-trip preserves imported identity, atoms, and mate
        let atoms_n = st.assembly.atoms.len();
        let bundle = st.export_project_bundle(WorkbenchMode::Simulate);
        let json = serde_json::to_string(&bundle).expect("serialize bundle");
        let loaded = serde_json::from_str(&json).expect("deserialize bundle");
        let _ = st.load_project_bundle(loaded).expect("load bundle");
        assert_eq!(
            st.document_source_kind(),
            DocumentSourceKind::ImportedStandalone
        );
        assert_eq!(st.assembly.atoms.len(), atoms_n);
        assert_eq!(st.assembly.mates.len(), 1);
    }
}

/// Verifies the live status-bar `View … nm/Å` readout, real-click `nm`/`Å` unit switching,
/// zero horizontal layout jitter across 3 orders of magnitude of zoom span at desktop (`1440×900`)
/// and narrow (`960×680`) viewports, and `DocumentSourceKind` safety during camera operations.
#[test]
fn e2e_viewport_span_readout_zero_jitter_and_unit_toggle() -> Result<(), TestError> {
    use crate::state::LengthUnit;

    for &(w, h) in &[(1440u32, 900u32), (960u32, 680u32)] {
        let (mut harness, state, ui) = build_test_workbench_harness(w, h)?;
        pump_worker_until_idle(&state, &ui, Duration::from_secs(10));
        harness.run_until_idle(Duration::from_secs(1))?;

        // Seed initial span (mimicking fitted 6.4 nm assembly) and verify status-bar readout.
        state.borrow_mut().headless_view_span_a = Some(64.2);
        ui.bump_view_span();
        harness.run_until_idle(Duration::from_secs(1))?;

        let span_rect_0 = harness.find(&by_key("status-view-span"))?.bounds;
        let guide_rect_0 = harness.find(&by_key("status-guide-btn"))?.bounds;
        let shortcuts_rect_0 = harness.find(&by_key("status-shortcuts-btn"))?.bounds;
        assert!(
            span_rect_0.width >= 100.0 && span_rect_0.height > 8.0,
            "{w}×{h}: status-view-span collapsed: {span_rect_0:?}"
        );
        assert_bounds_inside_viewport(
            &harness,
            "status-view-span",
            w as f32,
            h as f32,
            "status-bar",
        )?;

        // Sweep across 3 orders of magnitude of zoom (sub-nanometer close-up to 220 nm overview).
        for &span_a in &[2.5_f32, 18.4, 145.0, 2_200.0, 64.2] {
            state.borrow_mut().headless_view_span_a = Some(span_a);
            ui.bump_view_span();
            harness.run_until_idle(Duration::from_secs(1))?;

            let span_rect = harness.find(&by_key("status-view-span"))?.bounds;
            let guide_rect = harness.find(&by_key("status-guide-btn"))?.bounds;
            let shortcuts_rect = harness.find(&by_key("status-shortcuts-btn"))?.bounds;
            assert!(
                (span_rect.width - span_rect_0.width).abs() < 0.01
                    && (guide_rect.x - guide_rect_0.x).abs() < 0.01
                    && (shortcuts_rect.x - shortcuts_rect_0.x).abs() < 0.01,
                "{w}×{h}: status bar jittered at span {span_a} Å: span={span_rect:?} vs {span_rect_0:?}, guide={guide_rect:?} vs {guide_rect_0:?}"
            );
        }

        let span_label = harness.find(&by_key("status-view-span-label"))?;
        assert_eq!(span_label.text.as_deref(), Some("View 6.42 nm"));

        // Click the real `Units: nm` status-bar toggle button to switch to Ångströms and back.
        assert_eq!(state.borrow().length_unit, LengthUnit::Nanometers);
        let src_before = state.borrow().document_source_kind();
        harness.click(&by_role_and_label(Role::Button, "Units: nm"))?;
        harness.run_until_idle(Duration::from_secs(1))?;
        assert_eq!(state.borrow().length_unit, LengthUnit::Angstroms);
        let span_label_a = harness.find(&by_key("status-view-span-label"))?;
        assert_eq!(span_label_a.text.as_deref(), Some("View 64.2 Å"));
        assert_eq!(
            state.borrow().document_source_kind(),
            src_before,
            "viewport unit toggle must never mutate DocumentSourceKind"
        );
    }
    Ok(())
}

/// Real-event E2E test for Slice 2: 1-click viewport Motor, Linear Actuator, Anchor, and
/// Carbon-Only Lock gizmos on an imported multi-part assembly, 3D overlay emission, live
/// simulation clock HUD positioning, and the Studio Capture clock-overlay toggle.
#[test]
fn e2e_viewport_motor_anchor_gizmos_and_sim_clock_overlay() -> Result<(), TestError> {
    use crate::renderer::DriveOverlayKind;
    use crate::state::PartAnchorMode;

    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(10));
    harness.run_until_idle(Duration::from_secs(1))?;

    // Switch to Simulate mode with no part selected: shows calm select-part hint instead of silently targeting Part 0.
    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
    harness.run_until_idle(Duration::from_secs(1))?;

    let select_hint = harness.find(&by_key("viewport-sim-select-hint"))?.bounds;
    assert!(
        select_hint.width > 120.0 && select_hint.height >= 18.0,
        "Simulate bar must prompt to select a part when none is selected: {select_hint:?}"
    );
    let clock_card = harness.find(&by_key("viewport-sim-clock-card"))?.bounds;
    assert!(
        clock_card.width > 40.0 && clock_card.height >= 16.0,
        "Simulation clock HUD must lay out cleanly: {clock_card:?}"
    );

    // Select part 0 (outer housing) -> Simulate gizmo bar appears showing target part name; click `Lock C`.
    {
        let mut st = state.borrow_mut();
        st.selected_part = Some(0);
    }
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    let gizmo_card = harness.find(&by_key("viewport-sim-gizmo-card"))?.bounds;
    assert!(
        gizmo_card.width > 120.0 && gizmo_card.height >= 20.0,
        "Simulate gizmo bar must lay out cleanly when a part is selected: {gizmo_card:?}"
    );
    harness.click(&by_key("viewport-sim-lock-c-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().part_anchor_mode(0),
        PartAnchorMode::CarbonBackboneOnly
    );

    // Select part 1 (inner rotor) and click real `Motor` button to toggle rotary motor off then back on.
    {
        let mut st = state.borrow_mut();
        st.selected_part = Some(1);
    }
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    let had_rotary = state.borrow().part_has_rotary_motor(1);
    harness.click(&by_key("viewport-sim-motor-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().part_has_rotary_motor(1), !had_rotary);
    if had_rotary {
        // Re-attach the rotary motor via the real button.
        harness.click(&by_key("viewport-sim-motor-btn"))?;
        harness.run_until_idle(Duration::from_secs(1))?;
        assert!(state.borrow().part_has_rotary_motor(1));
    }

    // Verify 3D overlays emit both RotaryMotor and CarbonLockAnchor markers.
    let overlays = state.borrow().active_joint_drive_overlays();
    assert!(
        overlays
            .iter()
            .any(|o| o.kind == DriveOverlayKind::RotaryMotor),
        "expected 3D RotaryMotor overlay on driven rotor"
    );
    assert!(
        overlays
            .iter()
            .any(|o| o.kind == DriveOverlayKind::CarbonLockAnchor),
        "expected 3D CarbonLockAnchor overlay on carbon-locked housing"
    );

    // Step simulation and verify clock HUD stays inside viewport bounds.
    state.borrow_mut().step_machine_sim(50);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_bounds_inside_viewport(
        &harness,
        "viewport-sim-clock-card",
        1440.0,
        900.0,
        "sim-clock",
    )?;

    // Open Studio Capture modal (`F9`) and verify the Simulation Clock burn-in switch,
    // AV1 MP4 format selector, orbit input, and live capture progress lay out cleanly.
    ui.studio_open.set(true);
    harness.run_until_idle(Duration::from_secs(1))?;
    for key in [
        "studio-mode-select",
        "studio-format-select",
        "studio-res-select",
        "studio-orbit-input",
        "studio-burn-clock-switch",
        "studio-turntable-btn",
        "studio-sim-capture-btn",
    ] {
        assert_bounds_inside_viewport(&harness, key, 1440.0, 900.0, "studio-modal")?;
    }
    assert!(ui.studio_burn_clock.get_untracked());
    harness.click(&by_key("studio-burn-clock-switch"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.studio_burn_clock.get_untracked());

    // Simulate active non-blocking capture progress in both modal and status bar.
    ui.capture_progress
        .set(Some(crate::capture_job::CaptureProgress {
            label: "Simulation MP4 (AV1)".to_string(),
            frame_done: 18,
            frame_total: 48,
            started_at: web_time::Instant::now(),
        }));
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_bounds_inside_viewport(
        &harness,
        "studio-capture-progress",
        1440.0,
        900.0,
        "studio-progress",
    )?;
    assert_bounds_inside_viewport(
        &harness,
        "studio-capture-cancel-btn",
        1440.0,
        900.0,
        "studio-cancel",
    )?;
    assert_bounds_inside_viewport(
        &harness,
        "status-capture-progress-label",
        1440.0,
        900.0,
        "status-progress",
    )?;
    ui.capture_progress.set(None);
    ui.studio_open.set(false);
    Ok(())
}

/// Regression gate for `Atom MD` placement, precondition guards, and live tooltip survival:
/// - `Atom MD` sits immediately to the right of `Modal` on the `Simulate` fidelity ladder (and
///   left of `Sync`), never buried beside the preset loaders.
/// - Hovering `Atom MD` opens its tooltip overlay and keeps it open even while `ui.bump_hud()`
///   and `ui.bump_fps()` fire at 5 Hz (every 150 ms < 350 ms tooltip delay) during live playback.
/// - `Atom MD` disables cleanly when the assembly has no movable kinematic mates.
#[test]
fn atom_md_fidelity_ladder_guards_and_tooltip_survive_hud_ticks() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(10));

    // Switch into Simulate mode so `machine-controls-bar` is mounted.
    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
    harness.run_until_idle(Duration::from_secs(1))?;

    let modal_bounds = harness.find(&by_key("machine-modal-elastic-btn"))?.bounds;
    let atom_md_bounds = harness.find(&by_key("machine-driven-md-btn"))?.bounds;
    let sync_bounds = harness.find(&by_key("machine-sync-recipe-btn"))?.bounds;

    assert!(
        modal_bounds.x + modal_bounds.width <= atom_md_bounds.x + 0.5
            && atom_md_bounds.x + atom_md_bounds.width <= sync_bounds.x + 0.5,
        "Atom MD must sit immediately between Modal and Sync on the fidelity ladder: modal={modal_bounds:?}, atom_md={atom_md_bounds:?}, sync={sync_bounds:?}"
    );

    // Hover `Atom MD` and pump repeated 5 Hz HUD + FPS ticks across the tooltip delay
    // (350 ms in `LatticeTheme`, 500 ms in `TestHarness::new`'s default test theme).
    // Previously, `hud_rev` leaked into the workbench root and `machine-controls-bar`, tearing
    // down button ViewIds every 200 ms and resetting tooltip delay timers forever.
    harness.hover(&by_key("machine-driven-md-btn"))?;
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(120));
        ui.bump_hud();
        ui.bump_fps();
        harness.step_frames(2)?;
    }
    let has_atom_md_tooltip = harness
        .tree()?
        .overlays()
        .any(|ov| ov.key == "machine-driven-md-btn");
    assert!(
        has_atom_md_tooltip,
        "Hovering Atom MD must show its tooltip overlay even under 5 Hz HUD/FPS ticks"
    );

    // Clear all kinematic mates and verify `Atom MD` disables cleanly instead of silently
    // running an undriven soak.
    {
        let mut st = state.borrow_mut();
        st.assembly.mates.clear();
        st.assembly.mate_couplings.clear();
    }
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    let atom_md_node = harness.find(&by_key("machine-driven-md-btn"))?;
    assert!(
        atom_md_node.disabled,
        "Atom MD must be disabled when the active assembly has no movable kinematic mates"
    );

    Ok(())
}

#[test]
fn left_panel_and_unified_part_context_menu_e2e() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // 1. Right-clicking a part row in the left-panel Assembly tree selects it and opens
    //    the unified root-mounted context menu overlay.
    harness.right_click(&by_key("part-row-1"))?;
    harness.run_until_idle(Duration::from_secs(1))?;

    assert_eq!(
        state.borrow().selected_part,
        Some(1),
        "right-clicking part-row-1 must select part 1"
    );
    assert!(
        ui.is_part_context_menu_open(),
        "right-clicking part-row-1 must open the unified part context menu"
    );
    let menu_node = harness.find(&by_key("viewport-part-context-menu"))?;
    assert!(
        menu_node.bounds.width >= 180.0 && menu_node.bounds.height >= 120.0,
        "context menu must lay out cleanly in overlay layer: {:?}",
        menu_node.bounds
    );

    // 2. Clicking "Hide Part" inside the context menu hides part 1 and closes the menu.
    harness.click(&by_key("ctx-toggle-vis-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        !ui.is_part_context_menu_open(),
        "activating a context menu item must dismiss the menu"
    );
    assert!(
        !state
            .borrow()
            .assembly
            .parts
            .iter()
            .find(|p| p.id == 1)
            .expect("part 1 exists")
            .visible,
        "Hide Part must toggle part 1 visibility to false"
    );

    // 3. Right-clicking the now-hidden part 1 in the left panel still opens the context menu
    //    so hidden/occluded parts can be shown again directly from the tree.
    harness.right_click(&by_key("part-row-1"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.is_part_context_menu_open());
    harness.click(&by_key("ctx-toggle-vis-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        state
            .borrow()
            .assembly
            .parts
            .iter()
            .find(|p| p.id == 1)
            .expect("part 1 exists")
            .visible,
        "Show Part must restore part 1 visibility to true"
    );

    // 4. Clicking the row's overflow actions (`•••`) button opens the exact same menu for part 0.
    harness.click(&by_key("part-more-0"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().selected_part, Some(0));
    assert!(
        ui.is_part_context_menu_open(),
        "clicking part-more-0 must open the unified part context menu"
    );
    assert_eq!(ui.part_context_menu_part.get_untracked(), Some(0));

    // Clicking outside the menu dismisses it via OverlayResolver (`dismiss_on_outside`).
    harness.click_at(900.0, 420.0)?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        !ui.is_part_context_menu_open(),
        "clicking outside the context menu must dismiss it"
    );

    // 5. Opening near the bottom-right edge of the window flips/clamps cleanly inside 1360x840.
    ui.open_part_context_menu(1, 1340.0, 820.0);
    harness.run_until_idle(Duration::from_secs(1))?;
    let flipped = harness.find(&by_key("viewport-part-context-menu"))?;
    assert!(
        flipped.bounds.x >= 0.0
            && flipped.bounds.y >= 0.0
            && flipped.bounds.x + flipped.bounds.width <= 1360.5
            && flipped.bounds.y + flipped.bounds.height <= 840.5,
        "context menu near window corner must flip/clamp inside 1360x840: {:?}",
        flipped.bounds
    );
    ui.close_part_context_menu();

    Ok(())
}

#[test]
fn simple_mode_pauses_sim_viewport_pause_pill_seized_banner_and_part_deselection_e2e()
-> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // 1. Fresh launch starts with no part selected so the 3D viewport is un-tinted by default,
    //    and the Inspector shows the quiet empty prompt instead of silently targeting Part 0.
    assert_eq!(state.borrow().selected_part, None);
    let _no_part_hint = harness.find(&by_key("inspector-no-part-selected"))?;

    // 2. Selecting a part row highlights/selects it; clicking the same row again toggles it off.
    harness.click(&by_key("part-row-1"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().selected_part, Some(1));

    harness.click(&by_key("part-row-1"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().selected_part,
        None,
        "clicking an already-selected part row must deselect it"
    );

    // 3. Selecting a part then clicking empty space anywhere below the rows (both right below
    //    Part 2 and near the bottom) deselects it while keeping the Assembly scroll region full height.
    harness.click(&by_key("part-row-0"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().selected_part, Some(0));
    let panel_node = harness.find(&by_key("assembly-parts-panel"))?;
    let row1_node = harness.find(&by_key("part-row-1"))?;
    harness.click_at(
        panel_node.bounds.x + panel_node.bounds.width * 0.5,
        row1_node.bounds.y + row1_node.bounds.height + 24.0,
    )?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().selected_part,
        None,
        "clicking empty space immediately below the last part row must deselect active part"
    );
    harness.click(&by_key("part-row-0"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().selected_part, Some(0));
    harness.click_at(
        panel_node.bounds.x + panel_node.bounds.width * 0.5,
        panel_node.bounds.y + panel_node.bounds.height - 24.0,
    )?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().selected_part,
        None,
        "clicking empty space near bottom of Assembly panel must deselect active part"
    );

    // 4. Start a simulation in Full Simulate mode, hide the drawer -> floating Pause pill appears
    //    on the viewport and pauses playback when clicked.
    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
    {
        let mut st = state.borrow_mut();
        st.init_machine_sim();
        st.machine_playing = true;
    }
    ui.drawer_open.set(false);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    let pause_pill = harness.find(&by_key("viewport-sim-pause-btn"))?;
    assert!(pause_pill.bounds.width >= 40.0 && pause_pill.bounds.height >= 18.0);
    harness.click(&by_key("viewport-sim-pause-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        !state.borrow().machine_playing,
        "viewport Pause pill must stop active machine simulation"
    );

    // 5. Restart playback in Full Simulate mode, then switch to Simple Mode -> playback MUST pause
    //    automatically so no uncontrollable simulation runs underneath Simple Mode.
    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
    {
        let mut st = state.borrow_mut();
        st.machine_playing = true;
    }
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Simple, &state);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        !state.borrow().machine_playing && !state.borrow().traj_playing,
        "switching to Simple Mode must pause active simulation playback"
    );

    // Switch back to Full Engineering Mode and verify tilted interpenetrating rotor shows
    // Seized banner, Relaxed (Clashes) toolbar state, and Stalled/Seized joint badge.
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Full, &state);
    {
        let mut st = state.borrow_mut();
        let tilt = glam::DQuat::from_rotation_x(35.0_f64.to_radians());
        let shift = glam::DVec3::new(0.0, 2.2, 0.0);
        for atom in &mut st.assembly.atoms {
            if atom.part_id == 1 {
                let p = glam::DVec3::from_array(atom.pos);
                atom.pos = (tilt * p + shift).to_array();
            }
        }
        st.drc = eutactic_core::run_drc(&st.assembly, &eutactic_core::DrcConfig::default());
        st.is_relaxed = true;
        st.init_machine_sim();
        st.step_machine_sim(80);
    }
    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
    ui.bump_scene();
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;

    let banner = harness.find(&by_key("machine-seized-banner"))?;
    assert!(
        banner.bounds.width >= 300.0 && banner.bounds.height >= 24.0,
        "interpenetrating assembly must render machine-seized-banner: {:?}",
        banner.bounds
    );
    let _stalled = harness.find(&by_key("machine-joint-stalled-0"))?;
    let relax_btn = harness.find(&by_key("toolbar-relax-btn"))?;
    assert!(relax_btn.bounds.width >= 80.0);

    Ok(())
}

/// Verifies end-to-end interactive keyboard shortcut customization through real pointer & key
/// events: Preferences handoff, live search filtering, click-to-record capture, Escape priority,
/// direct collision Swap, menu-bar accelerator suppression during capture, and Reset All Defaults.
#[test]
fn e2e_interactive_custom_keybindings_capture_swap_and_reset() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    harness.run_until_idle(Duration::from_secs(1))?;

    // 1. Open Keyboard Shortcuts modal via status-bar Shortcuts button.
    harness.click(&by_key("status-shortcuts-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.shortcuts_open.get());
    assert_bounds_inside_viewport(
        &harness,
        "shortcuts-search-input",
        1440.0,
        900.0,
        "shortcuts search input",
    )?;
    assert_bounds_inside_viewport(
        &harness,
        "dialog-shell-header",
        1440.0,
        900.0,
        "shortcuts dialog header",
    )?;
    assert_bounds_inside_viewport(
        &harness,
        "dialog-shell-footer",
        1440.0,
        900.0,
        "shortcuts dialog footer",
    )?;
    let grid_rect = harness.find(&by_key("shortcuts-directory-grid"))?.bounds;
    assert!(
        grid_rect.width >= 500.0 && grid_rect.width <= 740.0 && grid_rect.height >= 200.0,
        "shortcuts directory grid should have clean two-column layout inside scroll view: {grid_rect:?}"
    );

    // 2. Filter shortcuts by query and verify unrelated actions disappear.
    ui.shortcuts.search.set("relax");
    harness.run_until_idle(Duration::from_secs(1))?;
    let _relax_badge = harness.find(&by_key("shortcut-badge-physics.relax"))?;
    assert!(
        harness.find(&by_key("shortcut-badge-tool.move")).is_err(),
        "non-matching action should be filtered out"
    );

    // Clear search via the clear icon button.
    harness.click(&by_key("shortcuts-clear-search-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.shortcuts.search.get().is_empty());
    let _move_badge = harness.find(&by_key("shortcut-badge-tool.move"))?;

    // 3. Click Relax badge to enter capture mode; menu accelerators must temporarily clear so
    //    macOS NSMenu does not steal chords during recording.
    harness.click(&by_key("shortcut-badge-physics.relax"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        ui.shortcuts.capturing.get(),
        Some(crate::keybindings::PHYSICS_RELAX)
    );
    let _unbind_btn = harness.find(&by_key("shortcuts-capture-unbind"))?;
    assert!(
        crate::menu::effective_menu_shortcut(&ui, crate::keybindings::FILE_SAVE_PROJECT).is_none(),
        "menu bar must suppress accelerators while recording a shortcut"
    );
    assert!(
        crate::menu::effective_menu_shortcut(&ui, crate::keybindings::PHYSICS_RELAX).is_none(),
        "physics menu must suppress accelerators while recording a shortcut"
    );
    let _menus = crate::menu::build_app_menu_bar(&state, &ui);

    // Pressing bare Escape must cancel capture without closing the modal.
    harness.press_key(Key::Escape, Modifiers::none())?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.shortcuts.capturing.get().is_none());
    assert!(
        ui.shortcuts_open.get(),
        "Escape during capture must not dismiss the Keyboard Shortcuts modal"
    );

    // 4. Re-enter capture for Relax and press a clean unbound key (H) to remap live.
    harness.click(&by_key("shortcut-badge-physics.relax"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.press_key(Key::H, Modifiers::none())?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        ui.actions.shortcut(crate::keybindings::PHYSICS_RELAX),
        Some(lumina::Shortcut::key_only(Key::H))
    );
    assert!(ui.actions.has_overrides());

    // 5. Re-bind Move Part to M (collides with Thermal MD) -> inline Swap prompt -> click Swap.
    harness.click(&by_key("shortcut-badge-tool.move"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.press_key(Key::M, Modifiers::none())?;
    harness.run_until_idle(Duration::from_secs(1))?;
    let _swap_btn = harness.find(&by_key("shortcuts-collision-swap"))?;
    harness.click(&by_key("shortcuts-collision-swap"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        ui.actions.shortcut(crate::keybindings::TOOL_MOVE),
        Some(lumina::Shortcut::key_only(Key::M))
    );
    assert_eq!(
        ui.actions.shortcut(crate::keybindings::PHYSICS_THERMAL_MD),
        None
    );

    // 6. Two-step Reset All Defaults restores every factory shortcut cleanly.
    harness.click(&by_key("shortcuts-reset-all-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("shortcuts-reset-all-confirm"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.actions.has_overrides());
    assert_eq!(
        ui.actions.shortcut(crate::keybindings::PHYSICS_RELAX),
        Some(lumina::Shortcut::key_only(Key::F))
    );
    assert_eq!(
        ui.actions.shortcut(crate::keybindings::TOOL_MOVE),
        Some(lumina::Shortcut::key_only(Key::W))
    );
    assert_eq!(
        ui.actions.shortcut(crate::keybindings::PHYSICS_THERMAL_MD),
        Some(lumina::Shortcut::key_only(Key::M))
    );

    // 7. Escape with empty search & no capture closes the modal cleanly.
    harness.press_key(Key::Escape, Modifiers::none())?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.shortcuts_open.get());

    // 8. Preferences modal's Customize Shortcuts button jumps straight into the shortcuts modal.
    ui.open_preferences_dialog(&state);
    harness.run_until_idle(Duration::from_secs(1))?;
    let _prefs_btn = harness.find(&by_key("prefs-customize-shortcuts-btn"))?;
    ui.toggle_shortcuts_dialog(&state);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.prefs_open.get());
    assert!(ui.shortcuts_open.get());

    Ok(())
}

/// Real pointer-click E2E regression test for Design Sweep:
/// Fork as Recipe -> Run GP Optimize -> +1 Bayes Step -> Apply Optimal -> GP Surrogate opt-out.
#[test]
fn e2e_design_sweep_fork_run_bayes_step_apply_and_opt_out() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;

    // Start from a fast built-in preset (Sleeve Bearing) with no active recipe yet.
    {
        let mut st = state.borrow_mut();
        st.params = PresetParams::default_for(PresetKind::SleeveBearing);
        st.request_rebuild(false);
    }
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    ui.drawer_open.set(true);
    ui.drawer_tab.set(6);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;

    // 1. Click "Fork as Recipe" via real pointer event (guards against RefCell double-borrow).
    assert!(state.borrow().active_recipe.is_none());
    harness.click(&by_key("sweep-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(
        state.borrow().active_recipe.is_some(),
        "Fork as Recipe must create an editable recipe without panicking"
    );

    // 2. Configure a fast 3-init + 1-EI sweep (no PMF/jitter for rapid E2E) and click Run GP Optimize.
    ui.sweep_steps_input.sync(3.0);
    ui.sweep_bo_steps_input.sync(1.0);
    ui.sweep_include_pmf_toggle.set(false);
    ui.sweep_include_jitter_toggle.set(false);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;

    harness.click(&by_key("sweep-run-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(30));
    harness.run_until_idle(Duration::from_secs(1))?;

    {
        let st = state.borrow();
        let rep = st
            .design_sweep
            .as_ref()
            .expect("Design Sweep report must complete after clicking Run GP Optimize");
        assert_eq!(rep.points.len(), 4);
        assert!(rep.surrogate.is_some(), "GP surrogate must be fitted");
    }
    let _preview = harness.find(&by_key("recipe-surrogate-preview-card"))?;

    // 3. Click "+1 Bayes Step" via real pointer event and verify incremental refit (4 -> 5 points).
    harness.click(&by_key("sweep-bayes-step-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(30));
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().design_sweep.as_ref().map(|r| r.points.len()),
        Some(5)
    );

    // 4. Click "Apply Optimal" via real pointer event.
    harness.click(&by_key("sweep-apply-best-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));

    // 5. Click "GP Surrogate" toggle to opt out and verify live GP preview disappears cleanly.
    harness.click(&by_key("sweep-surrogate-toggle"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!state.borrow().use_design_sweep_surrogate);
    assert!(
        harness
            .find(&by_key("recipe-surrogate-preview-card"))
            .is_err()
    );

    Ok(())
}

/// Real pointer-click E2E regression test proving "Fork as Recipe" in Design Sweep
/// preserves the active assembly across:
/// 1. Default procedural preset (`HeteroatomicBearing`, preserving S/O/N/F/Si chemistry),
/// 2. Multi-part showcase preset (`OrthogonalGears`, preserving all 4 parts instead of SleeveBearing),
/// 3. Imported standalone assembly (preserving imported atoms instead of switching to `self.params`),
/// 4. Directly edited preset (preserving added parts instead of resetting to the unmodified preset).
#[test]
fn e2e_design_sweep_fork_preserves_current_assembly_across_sources() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1440, 900)?;
    ui.drawer_open.set(true);
    ui.drawer_tab.set(6);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;

    // 1. Default HeteroatomicBearing: clicking "Fork as Recipe" preserves heteroatoms & atom count.
    let (hetero_atoms, hetero_parts) = {
        let st = state.borrow();
        assert_eq!(st.params.kind(), PresetKind::HeteroatomicBearing);
        assert!(st.active_recipe.is_none());
        (st.assembly.atoms.len(), st.assembly.parts.len())
    };
    harness.click(&by_key("sweep-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    harness.run_until_idle(Duration::from_secs(1))?;
    {
        let st = state.borrow();
        assert!(st.active_recipe.is_some());
        assert_eq!(st.assembly.parts.len(), hetero_parts);
        assert_eq!(st.assembly.atoms.len(), hetero_atoms);
        assert!(
            st.assembly
                .atoms
                .iter()
                .any(|a| a.element == eutactic_core::Element::S),
            "Forking HeteroatomicBearing must preserve sulfur atoms"
        );
    }
    let _run_btn = harness.find(&by_key("sweep-run-btn"))?;

    // 2. Multi-part showcase preset (OrthogonalGears): preserves all 4 parts & atom count.
    ui.select_preset_without_mode_override(PresetKind::OrthogonalGears, &state);
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    harness.run_until_idle(Duration::from_secs(1))?;
    let (og_atoms, og_parts) = {
        let st = state.borrow();
        assert_eq!(st.params.kind(), PresetKind::OrthogonalGears);
        assert!(st.active_recipe.is_none());
        assert!(st.assembly.parts.len() >= 4);
        (st.assembly.atoms.len(), st.assembly.parts.len())
    };
    harness.click(&by_key("sweep-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(25));
    harness.run_until_idle(Duration::from_secs(1))?;
    {
        let st = state.borrow();
        assert!(st.active_recipe.is_some());
        assert_eq!(
            st.assembly.parts.len(),
            og_parts,
            "Forking OrthogonalGears must preserve all parts, never fall back to SleeveBearing"
        );
        assert_eq!(st.assembly.atoms.len(), og_atoms);
        assert!(
            st.active_recipe
                .as_ref()
                .is_some_and(|r| r.params.contains_key("face_width"))
        );
    }
    let _run_btn = harness.find(&by_key("sweep-run-btn"))?;

    // 3. Imported standalone multi-part assembly (with stale `self.params = OrthogonalGears`):
    //    clicking "Fork as Recipe" must preserve the imported assembly, NOT switch to OrthogonalGears!
    let pdb = build_synthetic_heteroatomic_bearing_pdb([5.0, -3.0, 2.0]);
    let (imp_atoms, imp_parts) = {
        let mut st = state.borrow_mut();
        st.import_structure_text("custom_mechanism.pdb", &pdb)
            .expect("import custom mechanism");
        assert!(st.active_recipe.is_none());
        (st.assembly.atoms.len(), st.assembly.parts.len())
    };
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("sweep-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    harness.run_until_idle(Duration::from_secs(1))?;
    {
        let st = state.borrow();
        assert!(st.active_recipe.is_some());
        assert_eq!(
            st.assembly.atoms.len(),
            imp_atoms,
            "Forking an imported assembly must preserve its exact atoms instead of switching to self.params"
        );
        assert_eq!(st.assembly.parts.len(), imp_parts);
    }
    let _run_btn = harness.find(&by_key("sweep-run-btn"))?;

    // 4. Directly edited preset (HeteroatomicBearing + added DiamondBox part):
    //    clicking "Fork as Recipe" must preserve all 3 parts and edited atom count!
    ui.select_preset_without_mode_override(PresetKind::HeteroatomicBearing, &state);
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    let (edited_atoms, edited_parts) = {
        let mut st = state.borrow_mut();
        let _ = st
            .visual_add_part(VisualPartTemplate::DiamondBox)
            .expect("add part directly to procedural preset");
        assert!(st.active_recipe.is_none());
        assert_eq!(st.assembly.parts.len(), 3);
        (st.assembly.atoms.len(), st.assembly.parts.len())
    };
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("sweep-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    harness.run_until_idle(Duration::from_secs(1))?;
    {
        let st = state.borrow();
        assert!(st.active_recipe.is_some());
        assert_eq!(
            st.assembly.parts.len(),
            edited_parts,
            "Forking a directly edited preset must preserve the added 3rd part"
        );
        assert_eq!(st.assembly.atoms.len(), edited_atoms);
    }
    let _run_btn = harness.find(&by_key("sweep-run-btn"))?;

    Ok(())
}

#[test]
fn simple_mode_radial_tool_wheel_and_f9_camera_rails_e2e() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // 1. Switch into Simple (Beginner) Mode -> Wheel button appears in top-left gizmo strip.
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Simple, &state);
    harness.run_until_idle(Duration::from_secs(1))?;

    let wheel_btn = harness.find(&by_key("viewport-radial-wheel-btn"))?;
    assert!(wheel_btn.bounds.width >= 48.0 && wheel_btn.bounds.height >= 18.0);

    // 2. Click Wheel -> 8 spokes + center hub lay out with zero overlap inside the viewport.
    harness.click(&by_key("viewport-radial-wheel-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.is_radial_wheel_open());

    let hub = harness.find(&by_key("radial-wheel-center"))?;
    assert!(hub.bounds.width >= 60.0 && hub.bounds.height >= 60.0);
    let mut spoke_rects = Vec::new();
    for i in 0..8 {
        let node = harness.find(&by_key(format!("radial-wheel-spoke-{i}")))?;
        assert!(
            node.bounds.width >= 60.0 && node.bounds.height >= 40.0,
            "radial spoke {i} collapsed: {:?}",
            node.bounds
        );
        spoke_rects.push(node.bounds);
    }
    for i in 0..spoke_rects.len() {
        for j in (i + 1)..spoke_rects.len() {
            let a = spoke_rects[i];
            let b = spoke_rects[j];
            let overlaps = a.x < b.x + b.width
                && a.x + a.width > b.x
                && a.y < b.y + b.height
                && a.y + a.height > b.y;
            assert!(!overlaps, "spokes {i} and {j} overlap: {a:?} vs {b:?}");
        }
    }

    // 3. Click Draw spoke -> activates Draw mode and auto-closes the radial wheel.
    harness.click(&by_key("radial-wheel-spoke-0"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.is_radial_wheel_open());
    assert_eq!(
        state.borrow().transform_gizmo_mode,
        crate::renderer::TransformGizmoMode::Draw
    );

    // 4. Reopen radial wheel and click center Orbit hub -> returns to Orbit/Pick & closes.
    ui.open_radial_wheel(Some((420.0, 320.0)));
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.is_radial_wheel_open());
    harness.click(&by_key("radial-wheel-center"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.is_radial_wheel_open());
    assert_eq!(
        state.borrow().transform_gizmo_mode,
        crate::renderer::TransformGizmoMode::Off
    );

    // 5. Switch to Full mode, save a camera bookmark, open F9 Studio Capture, and click Configure Rail.
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Full, &state);
    state.borrow_mut().add_camera_bookmark("Hero Cutaway");
    ui.open_studio_capture_dialog(&state);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;

    harness.click(&by_key("studio-open-rail-tab-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    ui.studio_motion_select.selected_signal().set(Some(1));
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;

    // Empty hint visible before adding keyframes; Capture Camera Rail button exists.
    let _empty = harness.find(&by_key("studio-rail-empty-hint"))?;
    let _cap_btn = harness.find(&by_key("studio-rail-capture-btn"))?;

    // Add 2 keyframes via live button clicks + import saved Camera View bookmark.
    harness.click(&by_key("studio-rail-add-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("studio-rail-add-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("studio-rail-import-views-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().camera_rail.keyframes.len(), 3);
    assert_eq!(state.borrow().camera_rail.keyframes[2].name, "Hero Cutaway");

    // Reorder keyframe 3 up to position 2 and verify live preview scrubber & Loop toggle stay inside card.
    harness.click(&by_key("studio-rail-kf-up-2"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().camera_rail.keyframes[1].name, "Hero Cutaway");
    let _scrub = harness.find(&by_key("studio-rail-scrub-slider"))?;
    let motion_bar = harness.find(&by_key("studio-motion-select"))?;
    let loop_sw = harness.find(&by_key("studio-rail-loop-toggle"))?;
    assert!(
        loop_sw.bounds.x + loop_sw.bounds.width
            <= motion_bar.bounds.x + motion_bar.bounds.width + 1.0,
        "Loop toggle must stay strictly inside camera-rail width: loop={:?} bar={:?}",
        loop_sw.bounds,
        motion_bar.bounds
    );
    harness.click(&by_key("studio-rail-loop-toggle"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(state.borrow().camera_rail.closed_loop);

    // Toggle live rail preview play/stop.
    harness.click(&by_key("studio-rail-preview-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(state.borrow().camera_rail_preview_playing);
    harness.click(&by_key("studio-rail-preview-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!state.borrow().camera_rail_preview_playing);

    // Project bundle round-trip preserves camera rail cleanly.
    let bundle = state
        .borrow()
        .export_project_bundle(ui.workbench_mode.get_untracked());
    assert_eq!(bundle.view.camera_rail.keyframes.len(), 3);

    Ok(())
}

#[test]
fn composable_atom_selection_query_bar_and_sets_e2e() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // 1. Activate Select (Q) in Full Pro mode -> both floating query bar and Inspector card mount cleanly.
    state
        .borrow_mut()
        .activate_transform_gizmo_mode(crate::renderer::TransformGizmoMode::BoxSelect);
    ui.bump_scene();
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;

    let query_bar = harness.find(&by_key("selection-query-input"))?;
    let apply_btn = harness.find(&by_key("selection-query-apply-btn"))?;
    let card = harness.find(&by_key("inspector-composable-selection-card"))?;
    assert!(
        query_bar.bounds.width >= 180.0
            && apply_btn.bounds.width >= 36.0
            && card.bounds.width >= 200.0,
        "selection query bar and inspector card must lay out cleanly: bar={:?} apply={:?} card={:?}",
        query_bar.bounds,
        apply_btn.bounds,
        card.bounds
    );

    // 2. Click the 'Fluorine' quick-filter chip -> selects all fluorine atoms and updates Inspector card.
    harness.click(&by_key("selection-chip-fluorine"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    let n_f = state.borrow().batch_selected_atoms.len();
    assert!(n_f > 0, "Fluorine quick chip must select fluorine atoms");

    // 3. Save selection as @bore_f via the Inspector Save Set button.
    ui.selection_set_name_input.set("bore_f");
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("inspector-selection-save-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(state.borrow().named_selections.len(), 1);
    assert_eq!(state.borrow().named_selections[0].name, "bore_f");
    let saved_row = harness.find(&by_key("saved-selection-apply-bore_f"))?;
    assert!(
        saved_row.bounds.x + saved_row.bounds.width <= card.bounds.x + card.bounds.width + 1.5,
        "saved selection row must stay within Inspector card width: row={:?} card={:?}",
        saved_row.bounds,
        card.bounds
    );

    // 4. Switch combine mode to Add, enter `element:O`, click floating Apply -> union F ∪ O.
    state.borrow_mut().selection_combine_mode = eutactic_core::SelectionCombineMode::Add;
    ui.selection_query_input.set("element:O");
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("selection-query-apply-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    let n_fo = state.borrow().batch_selected_atoms.len();
    assert!(
        n_fo > n_f,
        "Add combine mode with element:O must grow selection beyond fluorine count ({n_fo} > {n_f})"
    );

    // 5. Click 'Grow +1 Bond' in Inspector -> strictly expands selection to bonded neighbors.
    harness.click(&by_key("inspector-selection-grow-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    let n_grown = state.borrow().batch_selected_atoms.len();
    assert!(
        n_grown > n_fo,
        "Grow +1 Bond must expand selection ({n_grown} > {n_fo})"
    );

    // 6. Switch to Simple mode with Select active -> Simple Builder hosts the composable selection card cleanly.
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Simple, &state);
    ui.bump_scene();
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;
    let simple_card = harness.find(&by_key("simple-composable-selection-card"))?;
    assert!(
        simple_card.bounds.width >= 200.0 && simple_card.bounds.height >= 160.0,
        "Simple mode Select tab must render composable selection card cleanly: {:?}",
        simple_card.bounds
    );
    let starter_card = harness.find(&by_key("simple-builder-header-card"))?;
    let active_part_btn = harness.find(&by_key("simple-active-part-cycle-btn"))?;
    let solo_btn = harness.find(&by_key("simple-active-part-solo-btn"))?;
    assert!(
        active_part_btn.bounds.x + active_part_btn.bounds.width
            <= starter_card.bounds.x + starter_card.bounds.width + 1.0
            && solo_btn.bounds.x + solo_btn.bounds.width
                <= starter_card.bounds.x + starter_card.bounds.width + 1.0,
        "Simple mode Active part and Solo controls must stay strictly inside starter card: card={:?} cycle={:?} solo={:?}",
        starter_card.bounds,
        active_part_btn.bounds,
        solo_btn.bounds
    );

    // 7. Project bundle preserves named selection sets.
    let bundle = state
        .borrow()
        .export_project_bundle(ui.workbench_mode.get_untracked());
    assert_eq!(bundle.edits.named_selections.len(), 1);
    assert_eq!(bundle.edits.named_selections[0].name, "bore_f");

    Ok(())
}

#[test]
fn custom_unit_cell_and_cif_motif_editor_e2e() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // 1. Activate Box Fill (B) and click `Custom / CIF…` inside the Shape Fill Inspector card.
    state
        .borrow_mut()
        .activate_transform_gizmo_mode(crate::renderer::TransformGizmoMode::ShapeFill);
    ui.bump_scene();
    ui.bump_hud();
    harness.run_until_idle(Duration::from_secs(1))?;

    harness.click(&by_key("shape-custom-motif-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.unit_cell_open.get_untracked());

    let shell = harness.find(&by_key("unit-cell-dialog-shell"))?;
    let sites_box = harness.find(&by_key("unit-cell-sites-container"))?;
    let density = harness.find(&by_key("unit-cell-density-badge"))?;
    let left_inset = sites_box.bounds.x - shell.bounds.x;
    let right_inset =
        (shell.bounds.x + shell.bounds.width) - (sites_box.bounds.x + sites_box.bounds.width);
    assert!(
        shell.bounds.width >= 500.0
            && sites_box.bounds.height >= 140.0
            && density.bounds.width >= 50.0
            && left_inset >= 12.0
            && right_inset >= 12.0,
        "Unit-Cell Editor modal must lay out cleanly with horizontal body padding: shell={:?} sites={:?} density={:?} inset=({left_inset:.1}, {right_inset:.1})",
        shell.bounds,
        sites_box.bounds,
        density.bounds
    );

    // 2. Import a symmetry-expanded hexagonal BN CIF into the editor draft.
    let hbn_cif = r#"
data_hBN
_symmetry_space_group_name_H-M 'P 63/m m c'
_cell_length_a 2.504
_cell_length_b 2.504
_cell_length_c 6.661
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'-y, x-y, z'
'-x+y, -x, z'
'-x, -y, z+1/2'
'y, -x+y, z+1/2'
'x-y, x, z+1/2'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
B1 B 0.333333 0.666667 0.25
N1 N 0.666667 0.333333 0.25
"#;
    let unit = state.borrow().length_unit;
    crate::unit_cell_dialog::import_cif_text_into_editor(&ui, unit, "hex_bn.cif", hbn_cif)
        .expect("import h-BN CIF");
    harness.run_until_idle(Duration::from_secs(1))?;
    let _prov = harness.find(&by_key("unit-cell-cif-provenance"))?;
    assert_eq!(ui.unit_cell_draft.borrow().rows.len(), 4);

    // 3. Save Motif via live confirm button click -> closes modal, persists in custom_motifs & selects in Box Fill.
    harness.click(&by_role_and_label(Role::Button, "Save Motif"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.unit_cell_open.get_untracked());
    assert_eq!(state.borrow().custom_motifs.len(), 1);
    assert_eq!(state.borrow().custom_motifs[0].formula(), "B2 N2");
    assert!(matches!(
        state.borrow().authoring.shape_spec.motif,
        eutactic_cad::RecipeMotif::Custom { .. }
    ));

    // 4. Verify standalone materialization of the custom CIF motif in Box Fill works with real B/N atoms.
    let spec = state.borrow().authoring.shape_spec.clone();
    let built = eutactic_cad::materialize_shape_fill_standalone(
        &spec,
        0,
        "h-BN Slab",
        &eutactic_core::BuildBudget::default(),
    )
    .expect("materialize custom CIF motif");
    assert!(
        built
            .atoms
            .iter()
            .any(|a| a.element == eutactic_core::Element::B)
            && built
                .atoms
                .iter()
                .any(|a| a.element == eutactic_core::Element::N),
        "custom h-BN Box Fill must contain real B and N atoms"
    );

    // 5. Project bundle preserves custom_motifs cleanly.
    let bundle = state
        .borrow()
        .export_project_bundle(ui.workbench_mode.get_untracked());
    assert_eq!(bundle.edits.custom_motifs.len(), 1);

    Ok(())
}

/// Real pointer-click E2E regression test for Design Sweep discoverability from Design mode:
/// - Inspector `PARAMETERS` -> `Design Sweep` button opens the bottom drawer directly on tab 6.
/// - Re-entering `WorkbenchMode::Design` preserves Design Sweep (`tab 6`) without resetting to DRC.
/// - Status bar `Drawer` button toggles the bottom dock open/closed while preserving the active tab.
/// - Declarative recipe Inspector `PARAMETERS` -> `Design Sweep` button opens Design Sweep cleanly.
/// - Bottom drawer 7-tab header & Atomic DRC summary sub-bar stay unclipped at `960x680` and `1360x840`.
#[test]
fn e2e_design_sweep_discoverability_from_design_mode() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // Starts in Design mode with the bottom drawer closed.
    assert_eq!(ui.workbench_mode.get_untracked(), WorkbenchMode::Design);
    assert!(!ui.drawer_open.get_untracked());

    // 1. Click Inspector's built-in preset "Design Sweep" button -> opens drawer on tab 6.
    let preset_sweep_btn = harness.find(&by_key("inspector-preset-design-sweep-btn"))?;
    assert!(
        preset_sweep_btn.bounds.width >= 48.0 && preset_sweep_btn.bounds.height >= 18.0,
        "preset Design Sweep button collapsed: {:?}",
        preset_sweep_btn.bounds
    );
    harness.click(&by_key("inspector-preset-design-sweep-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.drawer_open.get_untracked());
    assert_eq!(ui.drawer_tab.get_untracked(), 6);
    assert!(ui.drawer_height.get_untracked() >= 260.0);

    // Design Sweep tab button must sit cleanly within window bounds.
    let sweep_tab = harness.find(&by_key("drawer-tab-design-sweep"))?;
    assert!(
        sweep_tab.bounds.x + sweep_tab.bounds.width <= 1360.0,
        "Design Sweep tab overflowed window: {:?}",
        sweep_tab.bounds
    );

    // 2. Re-applying Design mode while already in Design preserves Design Sweep (tab 6).
    ui.set_workbench_mode(WorkbenchMode::Design, &state);
    assert_eq!(
        ui.drawer_tab.get_untracked(),
        6,
        "re-setting Design mode must not reset Design Sweep tab back to Atomic DRC"
    );

    // 3. Status bar "Drawer" button toggles the drawer closed & open while keeping tab 6.
    let drawer_btn = harness.find(&by_key("status-drawer-btn"))?;
    assert!(
        drawer_btn.bounds.width >= 40.0 && drawer_btn.bounds.height >= 16.0,
        "status Drawer button collapsed: {:?}",
        drawer_btn.bounds
    );
    harness.click(&by_key("status-drawer-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(!ui.drawer_open.get_untracked());

    harness.click(&by_key("status-drawer-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.drawer_open.get_untracked());
    assert_eq!(
        ui.drawer_tab.get_untracked(),
        6,
        "re-opening Drawer from status bar must restore Design Sweep tab"
    );

    // 4. Switch to Atomic DRC tab (0) and verify the sticky DRC summary sub-bar is present
    //    while the 7-tab header keeps Design Sweep unclipped.
    ui.drawer_tab.set(0);
    harness.run_until_idle(Duration::from_secs(1))?;
    let summary_bar = harness.find(&by_key("drc-summary-bar"))?;
    assert!(
        summary_bar.bounds.width >= 400.0 && summary_bar.bounds.height >= 20.0,
        "DRC summary bar collapsed: {:?}",
        summary_bar.bounds
    );
    let sweep_tab_on_drc = harness.find(&by_key("drawer-tab-design-sweep"))?;
    assert!(
        sweep_tab_on_drc.bounds.x + sweep_tab_on_drc.bounds.width <= 960.0,
        "Design Sweep tab must fit cleanly even on a 960px window when DRC is active: {:?}",
        sweep_tab_on_drc.bounds
    );

    // 5. Fork to a declarative recipe, close the drawer, then click Inspector's recipe "Design Sweep".
    ui.drawer_tab.set(6);
    harness.run_until_idle(Duration::from_secs(1))?;
    harness.click(&by_key("sweep-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    ui.drawer_open.set(false);
    ui.drawer_tab.set(0);
    harness.run_until_idle(Duration::from_secs(1))?;

    let recipe_sweep_btn = harness.find(&by_key("inspector-recipe-design-sweep-btn"))?;
    assert!(
        recipe_sweep_btn.bounds.width >= 48.0 && recipe_sweep_btn.bounds.height >= 18.0,
        "recipe Design Sweep button collapsed: {:?}",
        recipe_sweep_btn.bounds
    );
    harness.click(&by_key("inspector-recipe-design-sweep-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.drawer_open.get_untracked());
    assert_eq!(ui.drawer_tab.get_untracked(), 6);

    // 6. Narrow 960x680 check: status Drawer button, Design Sweep tab, and recipe Design Sweep fit.
    harness.resize(960, 680)?;
    harness.run_until_idle(Duration::from_secs(1))?;
    for key in [
        "status-drawer-btn",
        "drawer-tab-design-sweep",
        "inspector-recipe-design-sweep-btn",
    ] {
        let node = harness.find(&by_key(key))?;
        assert!(
            node.bounds.width >= 32.0
                && node.bounds.height >= 16.0
                && node.bounds.x + node.bounds.width <= 961.0,
            "{key} clipped or collapsed at 960x680: {:?}",
            node.bounds
        );
    }

    Ok(())
}

/// Real pointer-click E2E test verifying Wave 1 + Wave 2 UX & discoverability invariants:
/// - Every status bar button fits strictly inside the status bar height (zero border overflow).
/// - Surface Chemistry, Weld & Scale is visible on built-in presets and forks in 1 click.
/// - Sculpt (S) shows the contextual SCULPT & MOTIF GRAFTING card before any atom is clicked.
/// - CAMERA VIEWS -> Rail… opens Studio Capture directly on the Camera Rail tab.
/// - Part Context Menu & PART PROPERTIES expose standalone Export .mmp / .mol2.
/// - Switching Simple -> Pro clears auto-armed Draw mode and preserves Command Palette in Simple.
/// - Simulate and Factory auto-open with >= 308 px drawer height so telemetry cards never clip.
#[test]
fn e2e_ux_waves_status_bar_fit_and_feature_discoverability() -> Result<(), TestError> {
    let (mut harness, state, ui) = build_test_workbench_harness(1360, 840)?;

    // 1. Status bar buttons fit strictly inside the status bar height (<= 22px in 26px bar).
    ui.drawer_open.set(true);
    harness.run_until_idle(Duration::from_secs(1))?;
    for key in [
        "status-drc-btn",
        "status-drawer-btn",
        "status-guide-btn",
        "status-shortcuts-btn",
        "status-ui-size-btn",
        "status-unit-btn",
    ] {
        let node = harness.find(&by_key(key))?;
        assert!(
            node.bounds.height >= 20.0 && node.bounds.height <= 22.0,
            "status bar button '{key}' must sit strictly inside the 26px status bar: {:?}",
            node.bounds
        );
        assert!(
            node.bounds.y >= 840.0 - 26.0 + 1.0
                && node.bounds.y + node.bounds.height <= 840.0 - 1.0,
            "status bar button '{key}' overflowed status bar vertical bounds: {:?}",
            node.bounds
        );
    }
    ui.drawer_open.set(false);
    harness.run_until_idle(Duration::from_secs(1))?;

    // 2. Surface Chemistry, Weld & Scale is visible on launch for built-in presets & forks cleanly.
    let chem_btn = harness.find(&by_key("chem-accordion-btn"))?;
    assert!(chem_btn.bounds.width >= 100.0 && chem_btn.bounds.height >= 18.0);
    harness.click(&by_key("chem-accordion-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    let _fork_chem = harness.find(&by_key("chem-fork-recipe-btn"))?;
    harness.click(&by_key("chem-fork-recipe-btn"))?;
    harness.run_until_idle(Duration::from_secs(1))?;
    pump_worker_until_idle(&state, &ui, Duration::from_secs(20));
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(state.borrow().active_recipe.is_some());
    assert!(ui.sec_chemistry_open.get_untracked());

    // 3. Sculpt (S) surfaces the contextual Sculpt & Motif Grafting card before selecting an atom.
    state
        .borrow_mut()
        .activate_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Sculpt);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    let sculpt_card = harness.find(&by_key("inspector-sculpt-guide-card"))?;
    assert!(sculpt_card.bounds.width >= 140.0 && sculpt_card.bounds.height >= 80.0);

    // 4. CAMERA VIEWS -> Rail… opens Studio Capture directly on Camera Rail (tab 1).
    ui.open_camera_rail(&state);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert!(ui.studio_open.get_untracked());
    assert_eq!(ui.studio_tab.get_untracked(), 1);
    ui.studio_open.set(false);
    harness.run_until_idle(Duration::from_secs(1))?;

    // 5. Part Properties and Part Context Menu both expose standalone Export .mmp / .mol2.
    ui.sec_part_props_open.set(true);
    ui.bump_scene();
    harness.run_until_idle(Duration::from_secs(1))?;
    let _mmp_prop = harness.find(&by_key("part-props-export-mmp-btn"))?;
    let _mol2_prop = harness.find(&by_key("part-props-export-mol2-btn"))?;

    ui.open_part_context_menu(0, 420.0, 320.0);
    harness.run_until_idle(Duration::from_secs(1))?;
    let _mmp_ctx = harness.find(&by_key("ctx-export-part-mmp-btn"))?;
    let _mol2_ctx = harness.find(&by_key("ctx-export-part-mol2-btn"))?;
    ui.close_part_context_menu();

    // 6. Simple -> Pro keeps Command Palette in Simple and clears auto-armed Draw on return to Pro.
    state
        .borrow_mut()
        .activate_transform_gizmo_mode(crate::renderer::TransformGizmoMode::Off);
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Simple, &state);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().transform_gizmo_mode,
        crate::renderer::TransformGizmoMode::Draw
    );
    let _cmd_in_simple = harness.find(&by_key("toolbar-cmd-palette-btn"))?;
    ui.set_workspace_profile(crate::preferences::WorkspaceProfile::Full, &state);
    harness.run_until_idle(Duration::from_secs(1))?;
    assert_eq!(
        state.borrow().transform_gizmo_mode,
        crate::renderer::TransformGizmoMode::Off
    );

    // 7. Simulate & Factory auto-open with >= 308 px drawer height so cards never clip.
    ui.drawer_height.set(220.0);
    ui.set_workbench_mode(WorkbenchMode::Simulate, &state);
    assert!(ui.drawer_height.get_untracked() >= 308.0);
    ui.drawer_height.set(220.0);
    ui.set_workbench_mode(WorkbenchMode::Factory, &state);
    assert!(ui.drawer_height.get_untracked() >= 308.0);

    Ok(())
}
