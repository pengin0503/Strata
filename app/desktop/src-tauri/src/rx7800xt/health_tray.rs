#![cfg(feature = "rx7800xt-custom")]

//! System tray health indicator and Japanese tooltip formatter for RX 7800 XT.

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HealthLevel {
    Green,
    Yellow,
    Orange,
    Red,
}

impl HealthLevel {
    pub fn from_snapshot(s: &HealthSnapshot) -> Self {
        if s.reboot_required || !s.zero_ssd_ok || s.vram_used_mib > 14_500 {
            return Self::Red;
        }
        if let Some(t_mem) = s.t_mem_c {
            if t_mem >= 92.0 {
                return Self::Red;
            }
        }
        if s.vram_used_mib >= 13_824 {
            return Self::Orange;
        }
        if let Some(t_mem) = s.t_mem_c {
            if t_mem >= 86.0 {
                return Self::Orange;
            }
        }
        if s.vram_used_mib >= 13_000 || s.sdma_inflight > 0 {
            return Self::Yellow;
        }
        if let Some(t_mem) = s.t_mem_c {
            if t_mem >= 80.0 {
                return Self::Yellow;
            }
        }
        Self::Green
    }

    pub const fn ja_label(self) -> &'static str {
        match self {
            Self::Green => "正常",
            Self::Yellow => "注意",
            Self::Orange => "警告",
            Self::Red => "要対応",
        }
    }

    pub const fn icon_key(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Orange => "orange",
            Self::Red => "red",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HealthSnapshot {
    pub vram_used_mib: u32,
    pub vram_budget_mib: u32,
    pub zero_ssd_ok: bool,
    pub sdma_inflight: u32,
    pub t_mem_c: Option<f32>,
    pub jpy_per_1m_out: Option<f32>,
    pub reboot_required: bool,
}

impl HealthSnapshot {
    pub const fn healthy_default() -> Self {
        Self {
            vram_used_mib: 0,
            vram_budget_mib: 14_848,
            zero_ssd_ok: true,
            sdma_inflight: 0,
            t_mem_c: None,
            jpy_per_1m_out: None,
            reboot_required: false,
        }
    }
}

pub fn format_tray_tooltip(snapshot: &HealthSnapshot) -> String {
    let level = HealthLevel::from_snapshot(snapshot);
    let used_gib = f64::from(snapshot.vram_used_mib) / 1024.0;
    let budget_gib = f64::from(snapshot.vram_budget_mib) / 1024.0;
    let ssd_text = if snapshot.zero_ssd_ok { "0-SSD OK" } else { "0-SSD 超過" };

    let mut parts = vec![
        format!("Strata RX 7800 XT [{}]", level.ja_label()),
        format!("VRAM {:.2}/{:.2} GiB", used_gib, budget_gib),
        ssd_text.to_string(),
        format!("SDMA {}", snapshot.sdma_inflight),
    ];
    if let Some(t_mem) = snapshot.t_mem_c {
        parts.push(format!("T_mem {:.1}°C", t_mem));
    }
    if let Some(jpy) = snapshot.jpy_per_1m_out {
        parts.push(format!("{:.2}円/1M出力", jpy));
    }
    if snapshot.reboot_required {
        parts.push("再起動推奨".to_string());
    }
    parts.join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_green_and_formats_ja_tooltip() {
        let snap = HealthSnapshot {
            vram_used_mib: 12_288,
            vram_budget_mib: 14_848,
            zero_ssd_ok: true,
            sdma_inflight: 0,
            t_mem_c: Some(74.5),
            jpy_per_1m_out: Some(13.30),
            reboot_required: false,
        };
        assert_eq!(HealthLevel::from_snapshot(&snap), HealthLevel::Green);
        let tip = format_tray_tooltip(&snap);
        assert!(tip.contains("Strata RX 7800 XT [正常]"));
        assert!(tip.contains("VRAM 12.00/14.50 GiB"));
    }

    #[test]
    fn classifies_red_on_zero_ssd_or_thermal() {
        let mut ssd_bad = HealthSnapshot::healthy_default();
        ssd_bad.zero_ssd_ok = false;
        assert_eq!(HealthLevel::from_snapshot(&ssd_bad), HealthLevel::Red);
        let mut hot = HealthSnapshot::healthy_default();
        hot.t_mem_c = Some(92.0);
        assert_eq!(HealthLevel::from_snapshot(&hot), HealthLevel::Red);
    }
}
