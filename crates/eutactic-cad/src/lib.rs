//! Code-first parametric nanomechanical assembly builders and standard parts for `eutactic`.

pub mod heteroatomic;
pub mod presets;
pub mod standard_parts;
pub mod stewart_platform;

pub use heteroatomic::{HeteroatomicBearingParams, build_heteroatomic_bearing};
pub use presets::{
    BuildOutput, ConcaveChannelParams, PresetKind, PresetParams, SleeveBearingParams,
    TelescopingStrutParams, build_preset,
};
pub use standard_parts::{
    FlexureHingeParams, InvoluteGearParams, Pdk0InterlockParams, Pdk1RotaryParams,
    select_concentric_cnt_pair,
};
pub use stewart_platform::{
    StewartPlatformParams, build_stewart_platform, generate_stewart_pick_and_place_trajectory,
};
