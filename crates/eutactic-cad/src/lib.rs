//! Code-first parametric nanomechanical assembly builders and presets for `eutactic`.

pub mod presets;

pub use presets::{
    BuildOutput, ConcaveChannelParams, PresetKind, PresetParams, SleeveBearingParams,
    TelescopingStrutParams, build_preset,
};
