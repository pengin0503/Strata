#![cfg(feature = "rx7800xt-custom")]

//! Fast boot-time invariant verification for Windows 11 / RX 7800 XT (gfx1101).

use std::env;

pub const ENV_GPU_MAX_HW_QUEUES: &str = "GPU_MAX_HW_QUEUES";
pub const ENV_STRATA_HC_Q8: &str = "STRATA_HC_Q8";
pub const ENV_STRATA_HIP_GRAPH: &str = "STRATA_HIP_GRAPH";
pub const ENV_STRATA_HIP_VMM: &str = "STRATA_HIP_VMM";
pub const ENV_STRATA_VERIFY_ASYNC_LAUNCH: &str = "STRATA_VERIFY_ASYNC_LAUNCH";
pub const ENV_PAL_DISABLE_SDMA: &str = "PAL_DISABLE_SDMA";
pub const ENV_STRATA_RDNA23_NO_PLE_MMAP: &str = "STRATA_RDNA23_NO_PLE_MMAP";
pub const ENV_STRATA_DRIVE_TEMP: &str = "STRATA_DRIVE_TEMP";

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
            return format!("RX 7800 XT 起動前チェック: 全{}項目正常", self.items.len());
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
        check_unset(ENV_GPU_MAX_HW_QUEUES, lookup(ENV_GPU_MAX_HW_QUEUES)),
        check_exact_value(ENV_STRATA_HC_Q8, "0", lookup(ENV_STRATA_HC_Q8), "gfx1101 では STRATA_HC_Q8=0 を明示設定してください。"),
        check_exact_value(ENV_STRATA_HIP_GRAPH, "0", lookup(ENV_STRATA_HIP_GRAPH), "Windows 11 HIP では STRATA_HIP_GRAPH=0 を明示設定してください。"),
    ];
    let ok = items.iter().all(|item| item.severity == CheckSeverity::Pass);
    BootCheckReport { ok, items }
}

/// Extended Round 24 P0 boot invariant check (includes VMM, async launch, CP-DMA, and PLE mmap guard).
pub fn verify_p0_extended_env_with<F>(lookup: F) -> BootCheckReport
where
    F: Fn(&str) -> Option<String>,
{
    let items = vec![
        check_unset(ENV_GPU_MAX_HW_QUEUES, lookup(ENV_GPU_MAX_HW_QUEUES)),
        check_exact_value(ENV_STRATA_HC_Q8, "0", lookup(ENV_STRATA_HC_Q8), "gfx1101 では STRATA_HC_Q8=0 を明示設定してください。"),
        check_exact_value(ENV_STRATA_HIP_GRAPH, "0", lookup(ENV_STRATA_HIP_GRAPH), "Windows 11 HIP では STRATA_HIP_GRAPH=0 を明示設定してください。"),
        check_exact_value(ENV_STRATA_HIP_VMM, "0", lookup(ENV_STRATA_HIP_VMM), "Windows 11 WDDM では #8720 対策として STRATA_HIP_VMM=0 を設定してください。"),
        check_exact_value(ENV_STRATA_VERIFY_ASYNC_LAUNCH, "0", lookup(ENV_STRATA_VERIFY_ASYNC_LAUNCH), "ROCm 10.2 では STRATA_VERIFY_ASYNC_LAUNCH=0 を設定してください。"),
        check_exact_value(ENV_PAL_DISABLE_SDMA, "1", lookup(ENV_PAL_DISABLE_SDMA), "CP-DMA 16 GB/s 経路維持のため PAL_DISABLE_SDMA=1 を設定してください。"),
        check_unset(ENV_STRATA_RDNA23_NO_PLE_MMAP, lookup(ENV_STRATA_RDNA23_NO_PLE_MMAP)),
        check_unset(ENV_STRATA_DRIVE_TEMP, lookup(ENV_STRATA_DRIVE_TEMP)),
    ];
    let ok = items.iter().all(|item| item.severity == CheckSeverity::Pass);
    BootCheckReport { ok, items }
}

fn check_unset(key: &'static str, actual: Option<String>) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual,
            expected: "<unset>",
            message_ja: format!("{} は未設定です（正常）。", key),
        }
    } else {
        BootCheckItem {
            key,
            severity: CheckSeverity::Error,
            actual: Some(trimmed.to_string()),
            expected: "<unset>",
            message_ja: format!("{}={} が設定されています。未設定にしてください。", key, trimmed),
        }
    }
}

fn check_exact_value(key: &'static str, expected: &'static str, actual: Option<String>, remediation_ja: &'static str) -> BootCheckItem {
    let trimmed = actual.as_deref().map(str::trim);
    if trimmed == Some(expected) {
        BootCheckItem {
            key,
            severity: CheckSeverity::Pass,
            actual: Some(expected.to_string()),
            expected,
            message_ja: format!("{}={} を確認しました（正常）。", key, expected),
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
            expected,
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

    #[test]
    fn verifies_p0_extended_invariants() {
        let mut ok_env = BTreeMap::new();
        ok_env.insert(ENV_STRATA_HC_Q8, "0");
        ok_env.insert(ENV_STRATA_HIP_GRAPH, "0");
        ok_env.insert(ENV_STRATA_HIP_VMM, "0");
        ok_env.insert(ENV_STRATA_VERIFY_ASYNC_LAUNCH, "0");
        ok_env.insert(ENV_PAL_DISABLE_SDMA, "1");
        assert!(verify_p0_extended_env_with(|k| ok_env.get(k).map(|v| (*v).to_string())).ok);
    }
}
