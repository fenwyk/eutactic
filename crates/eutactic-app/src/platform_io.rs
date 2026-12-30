//! Cross-platform non-blocking file import and export helpers.
//!
//! Uses [`lumina::FileDialog`] (`present_*`) sheets/dialogs on desktop targets
//! and HTML `<input type="file">` / `Blob` downloads on `wasm32`.

use eutactic_core::Assembly;
use eutactic_phys::{
    LammpsDeck, LammpsExportOptions, LammpsWriteReport, ReactiveLammpsDeck, SamsonExportReport,
    TopologyExportReport, write_gromacs_streaming, write_lammps_deck, write_lammps_deck_streaming,
    write_psf_pdb_streaming, write_reactive_lammps_deck, write_samson_bundle,
};

/// Saves a calibrated M5b reactive sub-box LAMMPS deck (`atoms.data`, `in.lmp`, `coupling.json`).
#[cfg(not(target_arch = "wasm32"))]
pub fn save_reactive_lammps_deck(
    deck: ReactiveLammpsDeck,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title("Export Calibrated Reactive Sub-Box Deck");
    lumina::FileDialog::present_open_directory(cfg, move |dir| {
        let Some(dir) = dir else {
            on_result(Ok(None));
            return;
        };
        let res = write_reactive_lammps_deck(&deck, &dir)
            .map(|()| Some(dir.display().to_string()))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads a calibrated M5b reactive sub-box LAMMPS deck via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_reactive_lammps_deck(
    deck: ReactiveLammpsDeck,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let _ = write_reactive_lammps_deck;
    let res = download_text("atoms.data", &deck.data_file)
        .and_then(|()| download_text("in.lmp", &deck.input_script))
        .and_then(|()| download_text("coupling.json", &deck.coupling_json))
        .map(|()| Some("atoms.data, in.lmp & coupling.json".to_string()));
    on_result(res);
}

/// Saves a LAMMPS deck (`atoms.data` + `in.lmp`) to a chosen folder on desktop, or triggers
/// browser downloads on `wasm32`. Delivers `Ok(Some(label))` on save, `Ok(None)` if cancelled.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_lammps_deck(
    deck: LammpsDeck,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title("Export LAMMPS Deck Folder");
    lumina::FileDialog::present_open_directory(cfg, move |dir| {
        let Some(dir) = dir else {
            on_result(Ok(None));
            return;
        };
        let res = write_lammps_deck(&deck, &dir)
            .map(|()| Some(dir.display().to_string()))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads `atoms.data` and `in.lmp` as browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_lammps_deck(
    deck: LammpsDeck,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let _ = write_lammps_deck;
    let res = download_text("atoms.data", &deck.data_file)
        .and_then(|()| download_text("in.lmp", &deck.input_script))
        .map(|()| Some("atoms.data & in.lmp".to_string()));
    on_result(res);
}

/// Streams a LAMMPS deck (`atoms.data` + `in.lmp`) directly to a chosen folder on desktop
/// (zero multi-GB allocations even for 1M+ atom assemblies), or downloads Blobs on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_lammps_deck_streaming(
    assembly: Assembly,
    opts: LammpsExportOptions,
    on_result: impl FnOnce(Result<Option<(String, LammpsWriteReport)>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title("Export LAMMPS Deck Folder");
    lumina::FileDialog::present_open_directory(cfg, move |dir| {
        let Some(dir) = dir else {
            on_result(Ok(None));
            return;
        };
        let res = write_lammps_deck_streaming(&assembly, &opts, &dir)
            .map(|rep| Some((dir.display().to_string(), rep)))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads a LAMMPS deck via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_lammps_deck_streaming(
    assembly: Assembly,
    opts: LammpsExportOptions,
    on_result: impl FnOnce(Result<Option<(String, LammpsWriteReport)>, String>) + 'static,
) {
    let _ = write_lammps_deck_streaming;
    let res = (|| {
        let deck =
            eutactic_phys::export_lammps_deck(&assembly, &opts).map_err(|e| e.to_string())?;
        let counts = eutactic_phys::count_topology_terms(&assembly);
        let data_bytes = deck.data_file.len() as u64;
        download_text("atoms.data", &deck.data_file)?;
        download_text("in.lmp", &deck.input_script)?;
        let (bonds, angles, dihedrals) =
            if opts.potential == eutactic_phys::LammpsPotential::BondedMolecular {
                (counts.bonds, counts.angles, counts.dihedrals)
            } else {
                (0, 0, 0)
            };
        Ok(Some((
            "atoms.data & in.lmp".to_string(),
            LammpsWriteReport {
                atoms: counts.atoms,
                bonds,
                angles,
                dihedrals,
                species_order: deck.species_order,
                data_bytes,
            },
        )))
    })();
    on_result(res);
}

/// Streams a SAMSON handoff bundle (`<slug>.mol2`, `<slug>.pdb`, `<slug>_samson_setup.py`,
/// and `manifest.json`) to a chosen folder on desktop, or downloads `.mol2` + `.py` on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_samson_bundle_streaming(
    assembly: Assembly,
    slug: String,
    on_result: impl FnOnce(Result<Option<(String, SamsonExportReport)>, String>) + 'static,
) {
    let cfg =
        lumina::FileDialogConfig::new().title("Export SAMSON Bundle (.mol2 + .pdb + Python setup)");
    lumina::FileDialog::present_open_directory(cfg, move |dir| {
        let Some(dir) = dir else {
            on_result(Ok(None));
            return;
        };
        let res = write_samson_bundle(&assembly, &slug, &dir)
            .map(|rep| Some((dir.display().to_string(), rep)))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads SAMSON TRIPOS `.mol2` + Python setup script via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_samson_bundle_streaming(
    assembly: Assembly,
    slug: String,
    on_result: impl FnOnce(Result<Option<(String, SamsonExportReport)>, String>) + 'static,
) {
    let _ = write_samson_bundle;
    let res = (|| {
        let clean = if slug.trim().is_empty() {
            "eutactic_assembly"
        } else {
            slug.trim()
        };
        let mol2_name = format!("{clean}.mol2");
        let py_name = format!("{clean}_samson_setup.py");
        let mol2 = eutactic_phys::export_mol2_string(&assembly).map_err(|e| e.to_string())?;
        let py = eutactic_phys::generate_samson_setup_script(&assembly, &mol2_name);
        let frozen_atoms = assembly
            .atoms
            .iter()
            .filter(|a| a.flags.contains(eutactic_core::AtomFlags::FROZEN))
            .count();
        let bonds = eutactic_phys::count_topology_terms(&assembly).bonds;
        let rep = SamsonExportReport {
            atoms: assembly.atoms.len(),
            bonds,
            parts: assembly.parts.len().max(1),
            frozen_atoms,
            mol2_bytes: mol2.len() as u64,
        };
        download_text(&mol2_name, &mol2)?;
        download_text(&py_name, &py)?;
        Ok(Some((format!("{mol2_name} & {py_name}"), rep)))
    })();
    on_result(res);
}

/// Opens an external relaxed structure or LAMMPS dump file for round-trip verification.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_relaxed_structure_file(
    on_result: impl FnOnce(Result<(String, String), String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Compare Relaxed Structure (.mol2, .pdb, .xyz, .data, .gro, .lammpstrj)")
        .filter(lumina::FileFilter::new(
            "Relaxed Structures & Dumps",
            &[
                "mol2",
                "pdb",
                "xyz",
                "extxyz",
                "data",
                "lmpdata",
                "gro",
                "cif",
                "mmp",
                "sdf",
                "lammpstrj",
            ],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        let name = path.file_name().map_or_else(
            || "relaxed.xyz".to_string(),
            |s| s.to_string_lossy().to_string(),
        );
        match std::fs::read_to_string(&path) {
            Ok(text) => on_result(Ok((name, text))),
            Err(err) => on_result(Err(format!("Could not read relaxed structure: {err}"))),
        }
    });
}

/// Opens an external relaxed structure or LAMMPS dump file via browser file picker on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_relaxed_structure_file(
    on_result: impl FnOnce(Result<(String, String), String>) + 'static,
) {
    pick_browser_file_text(
        ".mol2,.pdb,.xyz,.extxyz,.data,.lmpdata,.gro,.cif,.mmp,.sdf,.lammpstrj,.dump,text/plain",
        on_result,
    );
}

/// Streams a GROMACS (`system.gro` + `topol.top`) topology directly to a chosen folder on desktop,
/// or downloads Blobs on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_gromacs_streaming(
    assembly: Assembly,
    on_result: impl FnOnce(Result<Option<(String, TopologyExportReport)>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title("Export GROMACS Topology (.gro + .top)");
    lumina::FileDialog::present_open_directory(cfg, move |dir| {
        let Some(dir) = dir else {
            on_result(Ok(None));
            return;
        };
        let res = write_gromacs_streaming(&assembly, &dir)
            .map(|rep| Some((dir.display().to_string(), rep)))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads GROMACS `system.gro` and `topol.top` via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_gromacs_streaming(
    assembly: Assembly,
    on_result: impl FnOnce(Result<Option<(String, TopologyExportReport)>, String>) + 'static,
) {
    let _ = write_gromacs_streaming;
    let res = (|| {
        let (gro, top, rep) =
            eutactic_phys::export_gromacs_strings(&assembly).map_err(|e| e.to_string())?;
        download_text("system.gro", &gro)?;
        download_text("topol.top", &top)?;
        Ok(Some(("system.gro & topol.top".to_string(), rep)))
    })();
    on_result(res);
}

/// Streams an OpenMM / NAMD X-PLOR (`system.psf` + `system.pdb`) topology directly to a chosen
/// folder on desktop, or downloads Blobs on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_psf_pdb_streaming(
    assembly: Assembly,
    on_result: impl FnOnce(Result<Option<(String, TopologyExportReport)>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title("Export OpenMM / NAMD Topology (.psf + .pdb)");
    lumina::FileDialog::present_open_directory(cfg, move |dir| {
        let Some(dir) = dir else {
            on_result(Ok(None));
            return;
        };
        let res = write_psf_pdb_streaming(&assembly, &dir)
            .map(|rep| Some((dir.display().to_string(), rep)))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads OpenMM / NAMD `system.psf` and `system.pdb` via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_psf_pdb_streaming(
    assembly: Assembly,
    on_result: impl FnOnce(Result<Option<(String, TopologyExportReport)>, String>) + 'static,
) {
    let _ = write_psf_pdb_streaming;
    let res = (|| {
        let (psf, pdb, rep) =
            eutactic_phys::export_psf_pdb_strings(&assembly).map_err(|e| e.to_string())?;
        download_text("system.psf", &psf)?;
        download_text("system.pdb", &pdb)?;
        Ok(Some(("system.psf & system.pdb".to_string(), rep)))
    })();
    on_result(res);
}

/// Saves an Extended XYZ file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_extxyz_file(
    default_name: &str,
    content: String,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Export Extended XYZ")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("Extended XYZ", &["xyz", "extxyz"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = std::fs::write(&path, content)
            .map(|()| Some(path.display().to_string()))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads an Extended XYZ file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_extxyz_file(
    default_name: &str,
    content: String,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = download_text(default_name, &content).map(|()| Some(default_name.to_string()));
    on_result(res);
}

/// Saves a NanoEngineer-1 `.mmp` file on desktop (streaming) or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_mmp_file(
    assembly: Assembly,
    default_name: &str,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Export NanoEngineer-1 (.mmp)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("NanoEngineer-1 MMP", &["mmp"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = eutactic_phys::write_mmp_file(&assembly, &path)
            .map(|_| Some(path.display().to_string()))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads a NanoEngineer-1 `.mmp` file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_mmp_file(
    assembly: Assembly,
    default_name: &str,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = eutactic_phys::export_mmp_string(&assembly)
        .map_err(|e| e.to_string())
        .and_then(|content| download_text(default_name, &content))
        .map(|()| Some(default_name.to_string()));
    on_result(res);
}

/// Saves a standalone bond-preserving Tripos `.mol2` file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_mol2_file(
    assembly: Assembly,
    default_name: &str,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Export Standalone Part (.mol2)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("Tripos MOL2", &["mol2"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = eutactic_phys::export_mol2_string(&assembly)
            .map_err(|e| e.to_string())
            .and_then(|content| std::fs::write(&path, content).map_err(|e| e.to_string()))
            .map(|()| Some(path.display().to_string()));
        on_result(res);
    });
}

/// Downloads a standalone bond-preserving Tripos `.mol2` file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_mol2_file(
    assembly: Assembly,
    default_name: &str,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = eutactic_phys::export_mol2_string(&assembly)
        .map_err(|e| e.to_string())
        .and_then(|content| download_text(default_name, &content))
        .map(|()| Some(default_name.to_string()));
    on_result(res);
}

/// Saves a standalone bond-preserving Hybrid-36 `.pdb` file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_pdb_file(
    assembly: Assembly,
    default_name: &str,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Export Bond-Preserving PDB (.pdb)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("Protein Data Bank", &["pdb"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = eutactic_phys::write_pdb_file(&assembly, &path)
            .map(|_| Some(path.display().to_string()))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads a standalone bond-preserving Hybrid-36 `.pdb` file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_pdb_file(
    assembly: Assembly,
    default_name: &str,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = eutactic_phys::export_pdb_string(&assembly)
        .map_err(|e| e.to_string())
        .and_then(|content| download_text(default_name, &content))
        .map(|()| Some(default_name.to_string()));
    on_result(res);
}

/// Saves a `steric` calibrated PDK JSON file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_json_file(
    default_name: &str,
    content: String,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Export steric PDK Calibration JSON")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("JSON", &["json"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = std::fs::write(&path, content)
            .map(|()| Some(path.display().to_string()))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads a `steric` calibrated PDK JSON file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_json_file(
    default_name: &str,
    content: String,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = download_text(default_name, &content).map(|()| Some(default_name.to_string()));
    on_result(res);
}

/// Opens a LAMMPS dump, binary `.dcd`, multi-frame `.gro`, or Extended XYZ trajectory file.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_trajectory_file(on_result: impl FnOnce(Result<(String, Vec<u8>), String>) + 'static) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Open Trajectory (DCD, LAMMPS Dump, GRO, or Extended XYZ)")
        .filter(lumina::FileFilter::new(
            "Trajectories",
            &["dcd", "lammpstrj", "dump", "gro", "xyz", "extxyz", "txt"],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "trajectory".to_string());
        match std::fs::read(&path) {
            Ok(bytes) => on_result(Ok((name, bytes))),
            Err(err) => on_result(Err(format!("Could not read trajectory file: {err}"))),
        }
    });
}

/// Opens a binary `.dcd`, LAMMPS dump, `.gro`, or Extended XYZ trajectory file via browser picker on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_trajectory_file(on_result: impl FnOnce(Result<(String, Vec<u8>), String>) + 'static) {
    pick_browser_file_bytes(
        ".dcd,.lammpstrj,.dump,.gro,.xyz,.extxyz,.txt,application/octet-stream,text/plain",
        on_result,
    );
}

/// Opens a declarative `.eutactic.toml` or `.eutactic.json` assembly recipe.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_recipe_file(
    on_result: impl FnOnce(Result<(std::path::PathBuf, String), String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Open Declarative Assembly Recipe")
        .filter(lumina::FileFilter::new(
            "Eutactic Recipe",
            &["toml", "json"],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => on_result(Ok((path, text))),
            Err(err) => on_result(Err(format!("Could not read recipe file: {err}"))),
        }
    });
}

/// Opens a declarative `.eutactic.toml` or `.eutactic.json` assembly recipe via browser picker on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_recipe_file(
    on_result: impl FnOnce(Result<(std::path::PathBuf, String), String>) + 'static,
) {
    pick_browser_file_text(
        ".toml,.json,.eutactic.toml,.eutactic.json,application/json,text/plain",
        move |res| {
            on_result(res.map(|(name, text)| (std::path::PathBuf::from(name), text)));
        },
    );
}

/// Saves a declarative assembly recipe to disk on desktop, or downloads it as a Blob on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_recipe_file(
    default_name: &str,
    content: String,
    on_result: impl FnOnce(Result<Option<std::path::PathBuf>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Save Declarative Assembly Recipe")
        .default_name(default_name)
        .filter(lumina::FileFilter::new(
            "Eutactic Recipe (TOML / JSON)",
            &["toml", "json"],
        ));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = std::fs::write(&path, content)
            .map(|()| Some(path))
            .map_err(|e| e.to_string());
        on_result(res);
    });
}

/// Downloads a declarative assembly recipe via browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_recipe_file(
    default_name: &str,
    content: String,
    on_result: impl FnOnce(Result<Option<std::path::PathBuf>, String>) + 'static,
) {
    let res = download_text(default_name, &content)
        .map(|()| Some(std::path::PathBuf::from(default_name)));
    on_result(res);
}

/// Opens a serialized two-scale Δ-potential `.edelta` binary or JSON weight pack.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_delta_weights_file(
    on_result: impl FnOnce(Result<(String, Vec<u8>), String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Load Two-Scale Δ-NN Weight Pack (.edelta / JSON)")
        .filter(lumina::FileFilter::new(
            "Delta Potential (.edelta / JSON)",
            &["edelta", "json"],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "delta_weights.edelta".to_string());
        match std::fs::read(&path) {
            Ok(bytes) => on_result(Ok((name, bytes))),
            Err(err) => on_result(Err(format!("Could not read weight pack: {err}"))),
        }
    });
}

/// Opens a custom `.edelta` binary or JSON Δ-NN weight pack via browser picker on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_delta_weights_file(
    on_result: impl FnOnce(Result<(String, Vec<u8>), String>) + 'static,
) {
    pick_browser_file_bytes(
        ".edelta,.json,application/octet-stream,application/json",
        on_result,
    );
}

/// Opens an external atomic structure file (`.xyz`, `.pdb`, `.mmp`, `.data`, `.cif`, `.gro`,
/// `.mol`, `.sdf`, `.mol2`), delivering `(display_name, path_or_name, contents)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_structure_file_with_path(
    on_result: impl FnOnce(Result<(String, String, String), String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Import Atomic Structure (.xyz, .pdb, .mmp, .data, .cif, .gro, .sdf, .mol2)")
        .filter(lumina::FileFilter::new(
            "Atomic Structures",
            &[
                "xyz", "extxyz", "pdb", "ent", "mmp", "data", "lmpdata", "cif", "mcif", "mmcif",
                "gro", "mol", "sdf", "mol2",
            ],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "imported_structure.xyz".to_string());
        let full_path = path.to_string_lossy().to_string();
        match std::fs::read(&path) {
            Ok(bytes) => {
                let text = match String::from_utf8(bytes) {
                    Ok(s) => s,
                    Err(e) => {
                        let raw = e.into_bytes();
                        if raw.contains(&0) {
                            on_result(Err(format!(
                                "Could not read '{name}' as a text structure file."
                            )));
                            return;
                        }
                        String::from_utf8_lossy(&raw).into_owned()
                    }
                };
                let clean = text.strip_prefix('\u{feff}').unwrap_or(&text).to_string();
                on_result(Ok((name, full_path, clean)));
            }
            Err(err) => on_result(Err(format!("Could not read structure file: {err}"))),
        }
    });
}

/// Opens an external atomic structure file via browser picker on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_structure_file_with_path(
    on_result: impl FnOnce(Result<(String, String, String), String>) + 'static,
) {
    pick_browser_file_text(
        ".xyz,.extxyz,.pdb,.ent,.mmp,.data,.lmpdata,.cif,.mcif,.mmcif,.gro,.mol,.sdf,.mol2,text/plain",
        move |res| {
            on_result(res.map(|(name, text)| (name.clone(), name, text)));
        },
    );
}

/// Opens an atomic structure file, delivering `(display_name, contents)`.
pub fn open_structure_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    open_structure_file_with_path(move |res| {
        on_result(res.map(|(name, _path, text)| (name, text)));
    });
}

/// Saves a unified `.eutactic` project bundle to disk on desktop, or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_project_file(
    default_name: &str,
    bundle: eutactic_cad::ProjectBundle,
    on_result: impl FnOnce(Result<Option<std::path::PathBuf>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Save Eutactic Project Bundle (.eutactic)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new(
            "Eutactic Project",
            &["eutactic", "json"],
        ));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = bundle
            .to_json_string()
            .map_err(|e| e.to_string())
            .and_then(|json| std::fs::write(&path, json).map_err(|e| e.to_string()))
            .map(|()| Some(path));
        on_result(res);
    });
}

/// Downloads a unified `.eutactic` project bundle via browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_project_file(
    default_name: &str,
    bundle: eutactic_cad::ProjectBundle,
    on_result: impl FnOnce(Result<Option<std::path::PathBuf>, String>) + 'static,
) {
    let res = bundle
        .to_json_string()
        .map_err(|e| e.to_string())
        .and_then(|json| download_text(default_name, &json))
        .map(|()| Some(std::path::PathBuf::from(default_name)));
    on_result(res);
}

/// Opens a unified `.eutactic` project file (or `.eutactic/` directory bundle).
#[cfg(not(target_arch = "wasm32"))]
pub fn open_project_file(
    on_result: impl FnOnce(Result<(std::path::PathBuf, eutactic_cad::ProjectBundle), String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Open Eutactic Project Bundle (.eutactic)")
        .filter(lumina::FileFilter::new(
            "Eutactic Project",
            &["eutactic", "json"],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        match eutactic_cad::ProjectBundle::read_path(&path) {
            Ok(bundle) => on_result(Ok((path, bundle))),
            Err(err) => on_result(Err(err.to_string())),
        }
    });
}

/// Opens a portable `.eutactic` JSON project bundle via browser picker on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_project_file(
    on_result: impl FnOnce(Result<(std::path::PathBuf, eutactic_cad::ProjectBundle), String>) + 'static,
) {
    pick_browser_file_text(".eutactic,.json,application/json,text/plain", move |res| {
        on_result(res.and_then(|(name, text)| {
            let bundle =
                eutactic_cad::ProjectBundle::from_json_str(&text).map_err(|e| e.to_string())?;
            Ok((std::path::PathBuf::from(name), bundle))
        }));
    });
}

/// Picks an output directory for a self-contained Engineering Review Package on desktop.
#[cfg(not(target_arch = "wasm32"))]
pub fn pick_engineering_package_dir(
    default_folder_name: String,
    on_result: impl FnOnce(Option<std::path::PathBuf>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title("Choose Folder for Engineering Review Package");
    lumina::FileDialog::present_open_directory(cfg, move |parent| {
        on_result(parent.map(|dir| dir.join(&default_folder_name)));
    });
}

/// Downloads `REPORT.md` and `report.json` via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn download_engineering_report_web(
    slug: &str,
    markdown: &str,
    json: &str,
) -> Result<String, String> {
    let md_name = format!("{slug}_REPORT.md");
    let json_name = format!("{slug}_report.json");
    download_text(&md_name, markdown)?;
    download_text(&json_name, json)?;
    Ok(format!("{md_name} + {json_name}"))
}

/// Opens a custom Lumina theme file (`.toml` or `.json`), delivering `(display_or_path, contents)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_theme_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Load Custom Theme File")
        .filter(lumina::FileFilter::new(
            "Lumina Theme (TOML / JSON)",
            &["toml", "json"],
        ));
    lumina::FileDialog::present_open_file(cfg, move |path| {
        let Some(path) = path else {
            return;
        };
        let display_path = path.display().to_string();
        match std::fs::read_to_string(&path) {
            Ok(raw) => on_result(Ok((display_path, raw))),
            Err(err) => on_result(Err(format!("Could not read theme file: {err}"))),
        }
    });
}

/// Opens a custom Lumina theme file via browser `<input type="file">` on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_theme_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    pick_browser_file_text(".toml,.json,application/json,text/plain", on_result);
}

#[cfg(target_arch = "wasm32")]
fn pick_browser_file_text(
    accept: &str,
    on_result: impl FnOnce(Result<(String, String), String>) + 'static,
) {
    pick_browser_file_bytes(accept, move |res| {
        on_result(res.and_then(|(name, bytes)| {
            String::from_utf8(bytes)
                .map(|text| (name, text))
                .map_err(|_| "Selected file could not be decoded as UTF-8 text".to_owned())
        }));
    });
}

#[cfg(target_arch = "wasm32")]
fn pick_browser_file_bytes(
    accept: &str,
    on_result: impl FnOnce(Result<(String, Vec<u8>), String>) + 'static,
) {
    use std::cell::RefCell;
    use std::rc::Rc;
    use wasm_bindgen::JsCast;
    use wasm_bindgen::closure::Closure;

    let Some(window) = web_sys::window() else {
        on_result(Err("Browser window unavailable".to_owned()));
        return;
    };
    let Some(document) = window.document() else {
        on_result(Err("Browser document unavailable".to_owned()));
        return;
    };
    let Ok(el) = document.create_element("input") else {
        on_result(Err("Could not create file input".to_owned()));
        return;
    };
    let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() else {
        on_result(Err("Unexpected element type".to_owned()));
        return;
    };
    input.set_type("file");
    input.set_accept(accept);
    let _ = input.set_attribute("style", "display:none");

    let cb_slot: Rc<RefCell<Option<Box<dyn FnOnce(Result<(String, Vec<u8>), String>)>>>> =
        Rc::new(RefCell::new(Some(Box::new(on_result))));

    let input_for_change = input.clone();
    let on_change = Closure::<dyn FnMut()>::new(move || {
        let Some(files) = input_for_change.files() else {
            return;
        };
        let Some(file) = files.get(0) else {
            return;
        };
        let fname = file.name();
        let Ok(reader) = web_sys::FileReader::new() else {
            if let Some(cb) = cb_slot.borrow_mut().take() {
                cb(Err("FileReader unavailable".to_owned()));
            }
            return;
        };
        let reader_clone = reader.clone();
        let cb_inner = Rc::clone(&cb_slot);
        let on_load = Closure::<dyn FnMut()>::new(move || {
            let Some(cb) = cb_inner.borrow_mut().take() else {
                return;
            };
            match reader_clone.result() {
                Ok(val) => {
                    let bytes = js_sys::Uint8Array::new(&val).to_vec();
                    cb(Ok((fname.clone(), bytes)));
                }
                Err(_) => cb(Err("Failed reading selected file".to_owned())),
            }
        });
        reader.set_onloadend(Some(on_load.as_ref().unchecked_ref()));
        on_load.forget();
        let _ = reader.read_as_array_buffer(&file);
        input_for_change.remove();
    });

    input.set_onchange(Some(on_change.as_ref().unchecked_ref()));
    on_change.forget();

    if let Some(body) = document.body() {
        let _ = body.append_child(&input);
    }
    input.click();
}

/// Saves the active theme as a `.theme.toml` or `.theme.json` starter file.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_theme_file(
    default_name: &str,
    toml_content: String,
    json_content: String,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let default_owned = default_name.to_owned();
    let cfg = lumina::FileDialogConfig::new()
        .title("Export Current Theme")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("Lumina Theme (TOML)", &["toml"]))
        .filter(lumina::FileFilter::new("Lumina Theme (JSON)", &["json"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let is_json = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        let body = if is_json { json_content } else { toml_content };
        match std::fs::write(&path, body) {
            Ok(()) => {
                let name = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .map_or(default_owned, str::to_owned);
                on_result(Ok(Some(name)));
            }
            Err(e) => on_result(Err(format!("Could not write theme file: {e}"))),
        }
    });
}

/// Triggers a browser download of the active theme as TOML on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_theme_file(
    default_name: &str,
    toml_content: String,
    _json_content: String,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = download_text(default_name, &toml_content).map(|()| Some(default_name.to_owned()));
    on_result(res);
}

/// Saves a rendered PNG image on desktop or downloads it as a Blob on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_png_file(
    default_name: &str,
    png_bytes: Vec<u8>,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Save Studio Still (.png)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("PNG Image", &["png"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = std::fs::write(&path, png_bytes)
            .map(|()| Some(path.display().to_string()))
            .map_err(|e| format!("Could not write PNG: {e}"));
        on_result(res);
    });
}

/// Downloads a rendered PNG image via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_png_file(
    default_name: &str,
    png_bytes: Vec<u8>,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = download_bytes(default_name, &png_bytes, "image/png")
        .map(|()| Some(default_name.to_owned()));
    on_result(res);
}

/// Saves a rendered lossless Animated PNG (`.apng` / `.png`) on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_apng_file(
    default_name: &str,
    apng_bytes: Vec<u8>,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Save Animated PNG (.apng)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("Animated PNG", &["apng", "png"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = std::fs::write(&path, apng_bytes)
            .map(|()| Some(path.display().to_string()))
            .map_err(|e| format!("Could not write APNG: {e}"));
        on_result(res);
    });
}

/// Downloads a rendered lossless Animated PNG via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_apng_file(
    default_name: &str,
    apng_bytes: Vec<u8>,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = download_bytes(default_name, &apng_bytes, "image/apng")
        .map(|()| Some(default_name.to_owned()));
    on_result(res);
}

/// Saves a rendered MP4 video (`.mp4`) on desktop or downloads it as a Blob on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_mp4_file(
    default_name: &str,
    mp4_bytes: Vec<u8>,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title("Save MP4 Video (.mp4)")
        .default_name(default_name)
        .filter(lumina::FileFilter::new("MP4 Video", &["mp4"]));
    lumina::FileDialog::present_save_file(cfg, move |path| {
        let Some(path) = path else {
            on_result(Ok(None));
            return;
        };
        let res = std::fs::write(&path, mp4_bytes)
            .map(|()| Some(path.display().to_string()))
            .map_err(|e| format!("Could not write MP4 video: {e}"));
        on_result(res);
    });
}

/// Downloads a rendered MP4 video via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_mp4_file(
    default_name: &str,
    mp4_bytes: Vec<u8>,
    on_result: impl FnOnce(Result<Option<String>, String>) + 'static,
) {
    let res = download_bytes(default_name, &mp4_bytes, "video/mp4")
        .map(|()| Some(default_name.to_owned()));
    on_result(res);
}

/// Picks an output file path for a video or APNG export on desktop via a non-blocking dialog.
#[cfg(not(target_arch = "wasm32"))]
pub fn pick_video_save_file(
    title: &str,
    default_name: &str,
    filter_label: &'static str,
    extensions: &'static [&'static str],
    on_result: impl FnOnce(Option<std::path::PathBuf>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new()
        .title(title)
        .default_name(default_name)
        .filter(lumina::FileFilter::new(filter_label, extensions));
    lumina::FileDialog::present_save_file(cfg, on_result);
}

/// Picks an output directory for deterministic PNG frame sequences via a non-blocking dialog.
#[cfg(not(target_arch = "wasm32"))]
pub fn pick_capture_folder(
    title: &str,
    on_result: impl FnOnce(Option<std::path::PathBuf>) + 'static,
) {
    let cfg = lumina::FileDialogConfig::new().title(title);
    lumina::FileDialog::present_open_directory(cfg, on_result);
}

/// Triggers a browser download of binary bytes with `mime_type` on `wasm32`.
#[cfg(target_arch = "wasm32")]
fn download_bytes(filename: &str, bytes: &[u8], mime_type: &str) -> Result<(), String> {
    use wasm_bindgen::JsCast;
    let window = web_sys::window().ok_or("Browser window unavailable")?;
    let document = window.document().ok_or("Browser document unavailable")?;
    let uint8 = js_sys::Uint8Array::from(bytes);
    let arr = js_sys::Array::new();
    arr.push(&uint8.buffer());
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type(mime_type);
    let blob = web_sys::Blob::new_with_buffer_source_sequence_and_options(&arr, &opts)
        .map_err(|_| "Could not create binary download Blob")?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)
        .map_err(|_| "Could not create object URL")?;
    let el = document
        .create_element("a")
        .map_err(|_| "Could not create anchor")?;
    let anchor: web_sys::HtmlAnchorElement = el
        .dyn_into()
        .map_err(|_| "Unexpected anchor element type")?;
    anchor.set_href(&url);
    anchor.set_download(filename);
    anchor.click();
    let _ = web_sys::Url::revoke_object_url(&url);
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn download_text(filename: &str, content: &str) -> Result<(), String> {
    use wasm_bindgen::JsCast;
    let window = web_sys::window().ok_or("Browser window unavailable")?;
    let document = window.document().ok_or("Browser document unavailable")?;
    let arr = js_sys::Array::new();
    arr.push(&wasm_bindgen::JsValue::from_str(content));
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type("text/plain;charset=utf-8");
    let blob = web_sys::Blob::new_with_str_sequence_and_options(&arr, &opts)
        .map_err(|_| "Could not create download Blob")?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)
        .map_err(|_| "Could not create object URL")?;
    let el = document
        .create_element("a")
        .map_err(|_| "Could not create anchor")?;
    let anchor: web_sys::HtmlAnchorElement = el
        .dyn_into()
        .map_err(|_| "Unexpected anchor element type")?;
    anchor.set_href(&url);
    anchor.set_download(filename);
    anchor.click();
    let _ = web_sys::Url::revoke_object_url(&url);
    Ok(())
}
