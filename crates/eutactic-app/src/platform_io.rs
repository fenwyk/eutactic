//! Cross-platform file export helpers (native `rfd` dialogs + `wasm32` Blob downloads).

use eutactic_core::Assembly;
use eutactic_phys::{
    LammpsDeck, LammpsExportOptions, LammpsWriteReport, ReactiveLammpsDeck, SamsonExportReport,
    TopologyExportReport, write_gromacs_streaming, write_lammps_deck, write_lammps_deck_streaming,
    write_psf_pdb_streaming, write_reactive_lammps_deck, write_samson_bundle,
};

/// Saves a calibrated M5b reactive sub-box LAMMPS deck (`atoms.data`, `in.lmp`, `coupling.json`).
#[cfg(not(target_arch = "wasm32"))]
pub fn save_reactive_lammps_deck(deck: &ReactiveLammpsDeck) -> Result<Option<String>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Export Calibrated Reactive Sub-Box Deck")
        .pick_folder()
    else {
        return Ok(None);
    };
    write_reactive_lammps_deck(deck, &dir).map_err(|e| e.to_string())?;
    Ok(Some(dir.display().to_string()))
}

/// Downloads a calibrated M5b reactive sub-box LAMMPS deck via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_reactive_lammps_deck(deck: &ReactiveLammpsDeck) -> Result<Option<String>, String> {
    let _ = write_reactive_lammps_deck;
    download_text("atoms.data", &deck.data_file)?;
    download_text("in.lmp", &deck.input_script)?;
    download_text("coupling.json", &deck.coupling_json)?;
    Ok(Some("atoms.data, in.lmp & coupling.json".to_string()))
}

/// Saves a LAMMPS deck (`atoms.data` + `in.lmp`) to a chosen folder on desktop, or triggers
/// browser downloads on `wasm32`. Returns `Ok(Some(label))` on save, `Ok(None)` if cancelled.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_lammps_deck(deck: &LammpsDeck) -> Result<Option<String>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Export LAMMPS Deck Folder")
        .pick_folder()
    else {
        return Ok(None);
    };
    write_lammps_deck(deck, &dir).map_err(|e| e.to_string())?;
    Ok(Some(dir.display().to_string()))
}

/// Downloads `atoms.data` and `in.lmp` as browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_lammps_deck(deck: &LammpsDeck) -> Result<Option<String>, String> {
    let _ = write_lammps_deck;
    download_text("atoms.data", &deck.data_file)?;
    download_text("in.lmp", &deck.input_script)?;
    Ok(Some("atoms.data & in.lmp".to_string()))
}

/// Streams a LAMMPS deck (`atoms.data` + `in.lmp`) directly to a chosen folder on desktop
/// (zero multi-GB allocations even for 1M+ atom assemblies), or downloads Blobs on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_lammps_deck_streaming(
    assembly: &Assembly,
    opts: &LammpsExportOptions,
) -> Result<Option<(String, LammpsWriteReport)>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Export LAMMPS Deck Folder")
        .pick_folder()
    else {
        return Ok(None);
    };
    let rep = write_lammps_deck_streaming(assembly, opts, &dir).map_err(|e| e.to_string())?;
    Ok(Some((dir.display().to_string(), rep)))
}

/// Downloads a LAMMPS deck via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_lammps_deck_streaming(
    assembly: &Assembly,
    opts: &LammpsExportOptions,
) -> Result<Option<(String, LammpsWriteReport)>, String> {
    let _ = write_lammps_deck_streaming;
    let deck = eutactic_phys::export_lammps_deck(assembly, opts).map_err(|e| e.to_string())?;
    let counts = eutactic_phys::count_topology_terms(assembly);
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
}

/// Streams a SAMSON handoff bundle (`<slug>.mol2`, `<slug>.pdb`, `<slug>_samson_setup.py`,
/// and `manifest.json`) to a chosen folder on desktop, or downloads `.mol2` + `.py` on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_samson_bundle_streaming(
    assembly: &Assembly,
    slug: &str,
) -> Result<Option<(String, SamsonExportReport)>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Export SAMSON Bundle (.mol2 + .pdb + Python setup)")
        .pick_folder()
    else {
        return Ok(None);
    };
    let rep = write_samson_bundle(assembly, slug, &dir).map_err(|e| e.to_string())?;
    Ok(Some((dir.display().to_string(), rep)))
}

/// Downloads SAMSON TRIPOS `.mol2` + Python setup script via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_samson_bundle_streaming(
    assembly: &Assembly,
    slug: &str,
) -> Result<Option<(String, SamsonExportReport)>, String> {
    let _ = write_samson_bundle;
    let clean = if slug.trim().is_empty() {
        "eutactic_assembly"
    } else {
        slug.trim()
    };
    let mol2_name = format!("{clean}.mol2");
    let py_name = format!("{clean}_samson_setup.py");
    let mol2 = eutactic_phys::export_mol2_string(assembly).map_err(|e| e.to_string())?;
    let py = eutactic_phys::generate_samson_setup_script(assembly, &mol2_name);
    let frozen_atoms = assembly
        .atoms
        .iter()
        .filter(|a| a.flags.contains(eutactic_core::AtomFlags::FROZEN))
        .count();
    let bonds = eutactic_phys::count_topology_terms(assembly).bonds;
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
}

/// Opens an external relaxed structure or LAMMPS dump file for round-trip verification.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_relaxed_structure_file() -> Result<Option<(String, String)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Compare Relaxed Structure (.mol2, .pdb, .xyz, .data, .gro, .lammpstrj)")
        .add_filter(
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
        )
        .pick_file()
    else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let name = path.file_name().map_or_else(
        || "relaxed.xyz".to_string(),
        |s| s.to_string_lossy().to_string(),
    );
    Ok(Some((name, text)))
}

/// Returns an explanatory message on `wasm32` where arbitrary relaxed-file comparison uses desktop/CLI.
#[cfg(target_arch = "wasm32")]
pub fn open_relaxed_structure_file() -> Result<Option<(String, String)>, String> {
    Err("Relaxed-structure file picker is available on native desktop and via `eutactic compare-relaxed` CLI.".to_string())
}

/// Streams a GROMACS (`system.gro` + `topol.top`) topology directly to a chosen folder on desktop,
/// or downloads Blobs on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_gromacs_streaming(
    assembly: &Assembly,
) -> Result<Option<(String, TopologyExportReport)>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Export GROMACS Topology (.gro + .top)")
        .pick_folder()
    else {
        return Ok(None);
    };
    let rep = write_gromacs_streaming(assembly, &dir).map_err(|e| e.to_string())?;
    Ok(Some((dir.display().to_string(), rep)))
}

/// Downloads GROMACS `system.gro` and `topol.top` via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_gromacs_streaming(
    assembly: &Assembly,
) -> Result<Option<(String, TopologyExportReport)>, String> {
    let _ = write_gromacs_streaming;
    let (gro, top, rep) =
        eutactic_phys::export_gromacs_strings(assembly).map_err(|e| e.to_string())?;
    download_text("system.gro", &gro)?;
    download_text("topol.top", &top)?;
    Ok(Some(("system.gro & topol.top".to_string(), rep)))
}

/// Streams an OpenMM / NAMD X-PLOR (`system.psf` + `system.pdb`) topology directly to a chosen
/// folder on desktop, or downloads Blobs on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_psf_pdb_streaming(
    assembly: &Assembly,
) -> Result<Option<(String, TopologyExportReport)>, String> {
    let Some(dir) = rfd::FileDialog::new()
        .set_title("Export OpenMM / NAMD Topology (.psf + .pdb)")
        .pick_folder()
    else {
        return Ok(None);
    };
    let rep = write_psf_pdb_streaming(assembly, &dir).map_err(|e| e.to_string())?;
    Ok(Some((dir.display().to_string(), rep)))
}

/// Downloads OpenMM / NAMD `system.psf` and `system.pdb` via browser Blobs on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_psf_pdb_streaming(
    assembly: &Assembly,
) -> Result<Option<(String, TopologyExportReport)>, String> {
    let _ = write_psf_pdb_streaming;
    let (psf, pdb, rep) =
        eutactic_phys::export_psf_pdb_strings(assembly).map_err(|e| e.to_string())?;
    download_text("system.psf", &psf)?;
    download_text("system.pdb", &pdb)?;
    Ok(Some(("system.psf & system.pdb".to_string(), rep)))
}

/// Saves an Extended XYZ file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_extxyz_file(default_name: &str, content: &str) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export Extended XYZ")
        .set_file_name(default_name)
        .add_filter("Extended XYZ", &["xyz", "extxyz"])
        .save_file()
    else {
        return Ok(None);
    };
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    Ok(Some(path.display().to_string()))
}

/// Downloads an Extended XYZ file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_extxyz_file(default_name: &str, content: &str) -> Result<Option<String>, String> {
    download_text(default_name, content)?;
    Ok(Some(default_name.to_string()))
}

/// Saves a NanoEngineer-1 `.mmp` file on desktop (streaming) or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_mmp_file(assembly: &Assembly, default_name: &str) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export NanoEngineer-1 (.mmp)")
        .set_file_name(default_name)
        .add_filter("NanoEngineer-1 MMP", &["mmp"])
        .save_file()
    else {
        return Ok(None);
    };
    eutactic_phys::write_mmp_file(assembly, &path).map_err(|e| e.to_string())?;
    Ok(Some(path.display().to_string()))
}

/// Downloads a NanoEngineer-1 `.mmp` file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_mmp_file(assembly: &Assembly, default_name: &str) -> Result<Option<String>, String> {
    let content = eutactic_phys::export_mmp_string(assembly).map_err(|e| e.to_string())?;
    download_text(default_name, &content)?;
    Ok(Some(default_name.to_string()))
}

/// Saves a standalone bond-preserving Hybrid-36 `.pdb` file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_pdb_file(assembly: &Assembly, default_name: &str) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export Bond-Preserving PDB (.pdb)")
        .set_file_name(default_name)
        .add_filter("Protein Data Bank", &["pdb"])
        .save_file()
    else {
        return Ok(None);
    };
    eutactic_phys::write_pdb_file(assembly, &path).map_err(|e| e.to_string())?;
    Ok(Some(path.display().to_string()))
}

/// Downloads a standalone bond-preserving Hybrid-36 `.pdb` file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_pdb_file(assembly: &Assembly, default_name: &str) -> Result<Option<String>, String> {
    let content = eutactic_phys::export_pdb_string(assembly).map_err(|e| e.to_string())?;
    download_text(default_name, &content)?;
    Ok(Some(default_name.to_string()))
}

/// Saves a `steric` calibrated PDK JSON file on desktop or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_json_file(default_name: &str, content: &str) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export steric PDK Calibration JSON")
        .set_file_name(default_name)
        .add_filter("JSON", &["json"])
        .save_file()
    else {
        return Ok(None);
    };
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    Ok(Some(path.display().to_string()))
}

/// Downloads a `steric` calibrated PDK JSON file via a browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_json_file(default_name: &str, content: &str) -> Result<Option<String>, String> {
    download_text(default_name, content)?;
    Ok(Some(default_name.to_string()))
}

/// Opens a LAMMPS dump, binary `.dcd`, multi-frame `.gro`, or Extended XYZ trajectory file on desktop.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_trajectory_file() -> Result<Option<(String, Vec<u8>)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Open Trajectory (DCD, LAMMPS Dump, GRO, or Extended XYZ)")
        .add_filter(
            "Trajectories",
            &["dcd", "lammpstrj", "dump", "gro", "xyz", "extxyz", "txt"],
        )
        .pick_file()
    else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "trajectory".to_string());
    Ok(Some((name, bytes)))
}

/// Browser trajectory file import placeholder (use desktop build for local disk trajectories).
#[cfg(target_arch = "wasm32")]
pub fn open_trajectory_file() -> Result<Option<(String, Vec<u8>)>, String> {
    Err(
        "Run Relax (FIRE) in browser mode to record trajectories, or open DCD/LAMMPS dumps on desktop."
            .to_string(),
    )
}

/// Opens a declarative `.eutactic.toml` or `.eutactic.json` assembly recipe from disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_recipe_file() -> Result<Option<(std::path::PathBuf, String)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Open Declarative Assembly Recipe")
        .add_filter("Eutactic Recipe", &["toml", "json"])
        .pick_file()
    else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    Ok(Some((path, text)))
}

/// Loads the built-in starter declarative recipe on `wasm32` where local file paths are unavailable.
#[cfg(target_arch = "wasm32")]
pub fn open_recipe_file() -> Result<Option<(std::path::PathBuf, String)>, String> {
    Ok(Some((
        std::path::PathBuf::from("starter_bearing.eutactic.toml"),
        eutactic_cad::RecipeTemplate::SleeveBearing
            .toml_source()
            .to_string(),
    )))
}

/// Saves a declarative assembly recipe to disk on desktop, or downloads it as a Blob on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_recipe_file(
    default_name: &str,
    content: &str,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Save Declarative Assembly Recipe")
        .set_file_name(default_name)
        .add_filter("Eutactic Recipe (TOML / JSON)", &["toml", "json"])
        .save_file()
    else {
        return Ok(None);
    };
    std::fs::write(&path, content).map_err(|e| e.to_string())?;
    Ok(Some(path))
}

/// Downloads a declarative assembly recipe via browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_recipe_file(
    default_name: &str,
    content: &str,
) -> Result<Option<std::path::PathBuf>, String> {
    download_text(default_name, content)?;
    Ok(Some(std::path::PathBuf::from(default_name)))
}

/// Opens a serialized two-scale Δ-potential `.edelta` binary or JSON weight pack from disk.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_delta_weights_file() -> Result<Option<(String, Vec<u8>)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Load Two-Scale Δ-NN Weight Pack (.edelta / JSON)")
        .add_filter("Delta Potential (.edelta / JSON)", &["edelta", "json"])
        .pick_file()
    else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "delta_weights.edelta".to_string());
    Ok(Some((name, bytes)))
}

/// Browser weight-pack picker placeholder (bundled AIREBO C/H and DFT 8-element packs are embedded).
#[cfg(target_arch = "wasm32")]
pub fn open_delta_weights_file() -> Result<Option<(String, Vec<u8>)>, String> {
    Err(
        "The bundled AIREBO C/H and DFT 8-element Δ-NN weight packs are embedded directly in browser builds; use desktop to load custom .edelta or JSON packs."
            .to_string(),
    )
}

/// Opens an external atomic structure file (`.xyz`, `.pdb`, `.mmp`, `.data`, `.cif`, `.gro`, `.sdf`, `.mol2`).
/// Opens an atomic structure file on desktop, returning `(display_name, full_path, contents)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_structure_file_with_path() -> Result<Option<(String, String, String)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Import Atomic Structure (.xyz, .pdb, .mmp, .data, .cif, .gro, .sdf, .mol2)")
        .add_filter(
            "Atomic Structures",
            &[
                "xyz", "extxyz", "pdb", "ent", "mmp", "data", "lmpdata", "cif", "mcif", "mmcif",
                "gro", "mol", "sdf", "mol2",
            ],
        )
        .pick_file()
    else {
        return Ok(None);
    };
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "imported_structure.xyz".to_string());
    let full_path = path.to_string_lossy().to_string();
    Ok(Some((name, full_path, text)))
}

/// Opens an atomic structure file on desktop, returning `(display_name, contents)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_structure_file() -> Result<Option<(String, String)>, String> {
    Ok(open_structure_file_with_path()?.map(|(name, _path, text)| (name, text)))
}

/// Loads an embedded NanoEngineer-1 `.mmp` adamantane sample on `wasm32` where local disk dialogs are unavailable.
#[cfg(target_arch = "wasm32")]
pub fn open_structure_file_with_path() -> Result<Option<(String, String, String)>, String> {
    Ok(open_structure_file()?.map(|(name, text)| (name.clone(), name, text)))
}

/// Loads an embedded NanoEngineer-1 `.mmp` adamantane sample on `wasm32` where local disk dialogs are unavailable.
#[cfg(target_arch = "wasm32")]
pub fn open_structure_file() -> Result<Option<(String, String)>, String> {
    const SAMPLE_MMP: &str = "\
mmpformat 050920 required; 051103 preferred
mol (Adamantane Diamondoid) def
atom 1 (6) (892, 892, 892) def
atom 2 (6) (-892, -892, 892) def
atom 3 (6) (-892, 892, -892) def
atom 4 (6) (892, -892, -892) def
atom 5 (6) (0, 0, 1784) def
bond1 1 2
atom 6 (6) (0, 1784, 0) def
bond1 1 3
atom 7 (6) (1784, 0, 0) def
bond1 1 4
atom 8 (6) (-1784, 0, 0) def
bond1 2 3
atom 9 (6) (0, -1784, 0) def
bond1 2 4
atom 10 (6) (0, 0, -1784) def
bond1 3 4
end
";
    Ok(Some((
        "adamantane_sample.mmp".to_string(),
        SAMPLE_MMP.to_string(),
    )))
}

/// Saves a unified `.eutactic` project bundle to disk on desktop, or downloads it on `wasm32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn save_project_file(
    default_name: &str,
    bundle: &eutactic_cad::ProjectBundle,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Save Eutactic Project Bundle (.eutactic)")
        .set_file_name(default_name)
        .add_filter("Eutactic Project", &["eutactic", "json"])
        .save_file()
    else {
        return Ok(None);
    };
    let json = bundle.to_json_string().map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| e.to_string())?;
    Ok(Some(path))
}

/// Downloads a unified `.eutactic` project bundle via browser Blob on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_project_file(
    default_name: &str,
    bundle: &eutactic_cad::ProjectBundle,
) -> Result<Option<std::path::PathBuf>, String> {
    let json = bundle.to_json_string().map_err(|e| e.to_string())?;
    download_text(default_name, &json)?;
    Ok(Some(std::path::PathBuf::from(default_name)))
}

/// Opens a unified `.eutactic` project file (or `.eutactic/` directory bundle) on desktop.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_project_file()
-> Result<Option<(std::path::PathBuf, eutactic_cad::ProjectBundle)>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Open Eutactic Project Bundle (.eutactic)")
        .add_filter("Eutactic Project", &["eutactic", "json"])
        .pick_file()
    else {
        return Ok(None);
    };
    let bundle = eutactic_cad::ProjectBundle::read_path(&path).map_err(|e| e.to_string())?;
    Ok(Some((path, bundle)))
}

/// Browser placeholder for opening local `.eutactic` project files.
#[cfg(target_arch = "wasm32")]
pub fn open_project_file()
-> Result<Option<(std::path::PathBuf, eutactic_cad::ProjectBundle)>, String> {
    Err(
        "Use Save Project to download a portable .eutactic bundle, or open local project files on desktop."
            .to_string(),
    )
}

/// Picks an output directory for a self-contained Engineering Review Package on desktop.
#[cfg(not(target_arch = "wasm32"))]
pub fn pick_engineering_package_dir(
    default_folder_name: &str,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(parent) = rfd::FileDialog::new()
        .set_title("Choose Folder for Engineering Review Package")
        .pick_folder()
    else {
        return Ok(None);
    };
    Ok(Some(parent.join(default_folder_name)))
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

/// Opens a custom Lumina theme file (`.toml` or `.json`), returning `(display_or_path, contents)`.
#[cfg(not(target_arch = "wasm32"))]
pub fn open_theme_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
    if let Some(path) = rfd::FileDialog::new()
        .set_title("Load Custom Theme File")
        .add_filter("Lumina Theme (TOML / JSON)", &["toml", "json"])
        .pick_file()
    {
        let display_path = path.display().to_string();
        match std::fs::read_to_string(&path) {
            Ok(raw) => on_result(Ok((display_path, raw))),
            Err(err) => on_result(Err(format!("Could not read theme file: {err}"))),
        }
    }
}

/// Opens a custom Lumina theme file via browser `<input type="file">` on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn open_theme_file(on_result: impl FnOnce(Result<(String, String), String>) + 'static) {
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
    input.set_accept(".toml,.json,application/json,text/plain");
    let _ = input.set_attribute("style", "display:none");

    let cb_slot: Rc<RefCell<Option<Box<dyn FnOnce(Result<(String, String), String>)>>>> =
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
                    if let Some(text) = val.as_string() {
                        cb(Ok((fname.clone(), text)));
                    } else {
                        cb(Err(
                            "Selected theme file could not be decoded as UTF-8 text".to_owned(),
                        ));
                    }
                }
                Err(_) => cb(Err("Failed reading selected theme file".to_owned())),
            }
        });
        reader.set_onloadend(Some(on_load.as_ref().unchecked_ref()));
        on_load.forget();
        let _ = reader.read_as_text(&file);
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
    toml_content: &str,
    json_content: &str,
) -> Result<Option<String>, String> {
    let Some(path) = rfd::FileDialog::new()
        .set_title("Export Current Theme")
        .set_file_name(default_name)
        .add_filter("Lumina Theme (TOML)", &["toml"])
        .add_filter("Lumina Theme (JSON)", &["json"])
        .save_file()
    else {
        return Ok(None);
    };
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"));
    let body = if is_json { json_content } else { toml_content };
    std::fs::write(&path, body).map_err(|e| format!("Could not write theme file: {e}"))?;
    let name = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or(default_name)
        .to_owned();
    Ok(Some(name))
}

/// Triggers a browser download of the active theme as TOML on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn save_theme_file(
    default_name: &str,
    toml_content: &str,
    _json_content: &str,
) -> Result<Option<String>, String> {
    download_text(default_name, toml_content)?;
    Ok(Some(default_name.to_owned()))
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
