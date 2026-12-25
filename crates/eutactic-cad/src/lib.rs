//! Code-first parametric nanomechanical assembly builders and standard parts for `eutactic`.

pub mod presets;
pub mod standard_parts;

pub use presets::{
    BuildOutput, ConcaveChannelParams, PresetKind, PresetParams, SleeveBearingParams,
    TelescopingStrutParams, build_preset,
};
pub use standard_parts::{
    FlexureHingeParams, InvoluteGearParams, Pdk0InterlockParams, Pdk1RotaryParams,
    select_concentric_cnt_pair,
};
