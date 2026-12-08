#![cfg(feature = "rx7800xt-custom")]

//! SDMA-safe shutdown decision logic and 15-minute auto-tuner CLI argument builder.

use std::fmt;
use std::path::{Path, PathBuf};

pub const SDMA_DRAIN_TIMEOUT_MS: u64 = 4_500;
pub const SHUTDOWN_ENDPOINT: &str = "/api/control/shutdown";
pub const DEFAULT_TUNE_MINUTES: u16 = 15;
pub const MIN_TUNE_MINUTES: u16 = 5;
pub const MAX_TUNE_MINUTES: u16 = 60;
pub const TUNER_SCRIPT_REL_PATH: &str = "tools/strata_tune.py";
pub const STOP_REQUESTED_FLAG: &str = "STOP_REQUESTED.flag";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdmaShutdownState {
    pub sdma_inflight: u32,
    pub elapsed_ms: u64,
    pub shutdown_requested: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdmaShutdownAction {
    RequestShutdown { endpoint: &'static str },
    WaitDrain { remaining_ms: u64, inflight: u32 },
    SafeToExit,
    ForceExitWithWarning { inflight: u32, elapsed_ms: u64 },
}

pub const fn evaluate_sdma_shutdown(state: SdmaShutdownState) -> SdmaShutdownAction {
    if !state.shutdown_requested {
        return SdmaShutdownAction::RequestShutdown { endpoint: SHUTDOWN_ENDPOINT };
    }
    if state.sdma_inflight == 0 {
        return SdmaShutdownAction::SafeToExit;
    }
    if state.elapsed_ms < SDMA_DRAIN_TIMEOUT_MS {
        return SdmaShutdownAction::WaitDrain {
            remaining_ms: SDMA_DRAIN_TIMEOUT_MS - state.elapsed_ms,
            inflight: state.sdma_inflight,
        };
    }
    SdmaShutdownAction::ForceExitWithWarning {
        inflight: state.sdma_inflight,
        elapsed_ms: state.elapsed_ms,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TunerBridgeError {
    InvalidPath(&'static str),
    UnsupportedLever(String),
}

impl fmt::Display for TunerBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(field) => write!(f, "invalid path for {}", field),
            Self::UnsupportedLever(lever) => write!(f, "unsupported promotion lever: {}", lever),
        }
    }
}

impl std::error::Error for TunerBridgeError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TunerLaunchConfig {
    pub repo_root: PathBuf,
    pub minutes: u16,
    pub profile_path: Option<PathBuf>,
    pub state_db_path: Option<PathBuf>,
    pub stop_flag_dir: Option<PathBuf>,
    pub lever: Option<String>,
}

impl TunerLaunchConfig {
    pub fn default_15m(repo_root: impl Into<PathBuf>) -> Self {
        Self {
            repo_root: repo_root.into(),
            minutes: DEFAULT_TUNE_MINUTES,
            profile_path: None,
            state_db_path: None,
            stop_flag_dir: None,
            lever: None,
        }
    }
}

pub fn stop_flag_path(base_dir: &Path) -> PathBuf {
    base_dir.join(STOP_REQUESTED_FLAG)
}

pub fn is_stop_requested(base_dir: &Path) -> bool {
    stop_flag_path(base_dir).exists()
}

fn validate_path_text(path: &Path, field: &'static str) -> Result<String, TunerBridgeError> {
    let text = path.to_str().ok_or(TunerBridgeError::InvalidPath(field))?.trim();
    if text.is_empty() || text.contains('\0') || text.contains('\n') || text.contains('\r') {
        return Err(TunerBridgeError::InvalidPath(field));
    }
    Ok(text.to_string())
}

pub fn build_tuner_command_args(config: &TunerLaunchConfig) -> Result<Vec<String>, TunerBridgeError> {
    let root_text = validate_path_text(&config.repo_root, "repo_root")?;
    let script_path = Path::new(&root_text).join(TUNER_SCRIPT_REL_PATH);
    let script_text = validate_path_text(&script_path, "script_path")?;
    let clamped_minutes = config.minutes.clamp(MIN_TUNE_MINUTES, MAX_TUNE_MINUTES);
    let mut args = vec![script_text, "run".to_string(), "--minutes".to_string(), clamped_minutes.to_string()];

    if let Some(profile) = &config.profile_path {
        args.push("--profile".to_string());
        args.push(validate_path_text(profile, "profile_path")?);
    }
    if let Some(state_db) = &config.state_db_path {
        args.push("--state-db".to_string());
        args.push(validate_path_text(state_db, "state_db_path")?);
    }
    if let Some(stop_dir) = &config.stop_flag_dir {
        let dir_text = validate_path_text(stop_dir, "stop_flag_dir")?;
        let flag_path = stop_flag_path(Path::new(&dir_text));
        args.push("--stop-flag".to_string());
        args.push(validate_path_text(&flag_path, "stop_flag")?);
    }
    if let Some(lever) = &config.lever {
        let trimmed = lever.trim();
        match trimmed {
            "runtime_flags" | "moe_pin" | "spec_stack" => {
                args.push("--lever".to_string());
                args.push(trimmed.to_string());
            }
            _ => return Err(TunerBridgeError::UnsupportedLever(lever.clone())),
        }
    }
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdma_shutdown_state_machine_transitions() {
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState { sdma_inflight: 2, elapsed_ms: 0, shutdown_requested: false }),
            SdmaShutdownAction::RequestShutdown { endpoint: SHUTDOWN_ENDPOINT }
        );
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState { sdma_inflight: 1, elapsed_ms: 1_200, shutdown_requested: true }),
            SdmaShutdownAction::WaitDrain { remaining_ms: 3_300, inflight: 1 }
        );
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState { sdma_inflight: 0, elapsed_ms: 1_500, shutdown_requested: true }),
            SdmaShutdownAction::SafeToExit
        );
        assert_eq!(
            evaluate_sdma_shutdown(SdmaShutdownState { sdma_inflight: 1, elapsed_ms: SDMA_DRAIN_TIMEOUT_MS, shutdown_requested: true }),
            SdmaShutdownAction::ForceExitWithWarning { inflight: 1, elapsed_ms: SDMA_DRAIN_TIMEOUT_MS }
        );
    }

    #[test]
    fn builds_default_15m_args_and_rejects_bad_lever() {
        let cfg = TunerLaunchConfig::default_15m("K:\\Strata");
        let args = build_tuner_command_args(&cfg).unwrap();
        assert_eq!(args[1], "run");
        assert_eq!(args[2], "--minutes");
        assert_eq!(args[3], "15");

        let mut bad = cfg;
        bad.lever = Some("invalid_lever".to_string());
        assert!(matches!(build_tuner_command_args(&bad), Err(TunerBridgeError::UnsupportedLever(_))));
    }
}
