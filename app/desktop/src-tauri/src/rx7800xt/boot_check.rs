#![cfg(feature = "rx7800xt-custom")]

//! Fast boot-time invariant verification for Windows 11 / RX 7800 XT (gfx1101).

use std::env;

pub const ENV_GPU_MAX_HW_QUEUES: &str = "GPU_MAX_HW_QUEUES";
pub const ENV_STRATA_HC_Q8: &str = "STRATA_HC_Q8";
pub const ENV_STRATA_HIP_GRAPH: &str = "STRATA_HIP_GRAPH";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckSeverity {
    Pass,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootCheckItem {
    pub key: &'static str,
    pub severity: CheckSeverity,
    pub actual: Option<String>,
    pub expected: &'static str,
    pub message_ja: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootCheckReport {
    pub ok: bool,
    pub items: Vec<BootCheckItem>,
}

impl BootCheckReport {
    pub fn errors(&self) -> Vec<&BootCheckItem> {
        self.items.iter().filter(|i| i.severity == CheckSeverity::Error).collect()
    }

    pub fn summary_ja(&self) -> String {
        if self.ok {
            return "RX 7800 XT 起動前チェック: 全3項目正常".to_string();
        }
        let failed: Vec<&str> = self.errors().into_iter().map(|i| i.key).collect();
        format!("RX 7800 XT 起動前チェック: {}件の環境設定違反 ({})", failed.len(), failed.join(", "))
    }
}

pub fn verify_current_env() -> BootCheckReport {
    verify_env_with(|key| env::var(key).ok())
}

pub fn verify_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    let items = vec![
        check_gpu_max_hw_queues(lookup(ENV_GPU_MAX_HW_QUEUES)),
        check_exact_zero(ENV_STRATA_HC_Q8, lookup(ENV_STRATA_HC_Q8), "gfx1101 では STRATA_HC_Q8=0 を明示設定してください。"),
        check_exact_zero(ENV_STRATA_HIP_GRAPH, lookup(ENV_STRATA_HIP_GRAPH), "Windows 11 HIP では STRATA_HIP_GRAPH=0 を明示設定してください。"),
    ];
    let ok = items.iter().all(|item| item.severity == CheckSeverity::Pass);
    BootCheckReport { ok, items }
}

fn check_gpu_max_hw_queues(actual: Option<String>) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        BootCheckItem {
            key: ENV_GPU_MAX_HW_QUEUES,
            severity: CheckSeverity::Pass,
            actual,
            expected: "<unset>",
            message_ja: "GPU_MAX_HW_QUEUES は未設定です（正常）。".to_string(),
        }
    } else {
        BootCheckItem {
            key: ENV_GPU_MAX_HW_QUEUES,
            severity: CheckSeverity::Error,
            actual: Some(trimmed.to_string()),
            expected: "<unset>",
            message_ja: format!("GPU_MAX_HW_QUEUES={} が設定されています。未設定にしてください。", trimmed),
        }
    }
}

fn check_exact_zero(key: &'static str, actual: Option<String>, remediation_ja: &'static str) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim);
    if trimmed == Some("0") {
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual: Some("0".to_string()),
            expected: "0",
            message_ja: format!("{}=0 を確認しました（正常）。", key),
        }
    } else {
        let shown = match trimmed {
            Some(v) if !v.is_empty() => format!("={}", v),
            _ => " が未設定です".to_string(),
        };
        BootCheckItem {
            key,
            severity: CheckSeverity::Error,
            actual,
            expected: "0",
            message_ja: format!("{}{}。{}", key, shown, remediation_ja),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn verifies_all_three_invariants() {
        let mut ok_env = BTreeMap::new();
        ok_env.insert(ENV_STRATA_HC_Q8, "0");
        ok_env.insert(ENV_STRATA_HIP_GRAPH, "0");
        assert!(verify_env_with(|k| ok_env.get(k).map(|v| (*v).to_string())).ok);

        let mut bad_env = ok_env.clone();
        bad_env.insert(ENV_GPU_MAX_HW_QUEUES, "1");
        let rep = verify_env_with(|k| bad_env.get(k).map(|v| (*v).to_string()));
        assert!(!rep.ok);
        assert_eq!(rep.errors()[0].key, ENV_GPU_MAX_HW_QUEUES);
    }
}
