#![cfg(feature = "rx7800xt-custom")]

//! System tray health indicator, Japanese tooltip formatter, and unified 6-field
//! telemetry snapshot for RX 7800 XT (ADLX+DXGI -> HWiNFO64 -> unavailable).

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
            if t_mem >= 94.0 {
                return Self::Red;
            }
        }
        if s.vram_used_mib >= 13_824 {
            return Self::Orange;
        }
        if let Some(t_mem) = s.t_mem_c {
            if t_mem >= 90.0 {
                return Self::Orange;
            }
        }
        if s.vram_used_mib >= 13_000 || s.sdma_inflight > 0 {
            return Self::Yellow;
        }
        if let Some(t_mem) = s.t_mem_c {
            if t_mem >= 86.0 {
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

    pub const fn ladder_name(self) -> &'static str {
        match self {
            Self::Green => "GREEN",
            Self::Yellow => "YELLOW",
            Self::Orange => "ORANGE",
            Self::Red => "RED",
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
    let ssd_text = if snapshot.zero_ssd_ok {
        "0-SSD OK"
    } else {
        "0-SSD 超過"
    };

    let mut parts = vec![
        format!("Strata RX 7800 XT [{}]", level.ja_label()),
        format!("VRAM {:.2}/{:.2} GiB", used_gib, budget_gib),
        ssd_text.to_string(),
        format!("SDMA {}", snapshot.sdma_inflight),
    ];
    if let Some(t_mem) = snapshot.t_mem_c.filter(|v| v.is_finite()) {
        parts.push(format!("T_mem {:.1}°C", t_mem));
    }
    if let Some(jpy) = snapshot.jpy_per_1m_out.filter(|v| v.is_finite()) {
        parts.push(format!("{:.2}円/1M出力", jpy));
    }
    if snapshot.reboot_required {
        parts.push("再起動推奨".to_string());
    }
    parts.join(" | ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetrySource {
    AdlxDxgi,
    Hwinfo64,
    Unavailable,
}

impl TelemetrySource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdlxDxgi => "adlx+dxgi",
            Self::Hwinfo64 => "hwinfo64",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Unified 6-field telemetry contract shared with Zone-A Node host (`/api/rx7800xt/telemetry`).
#[derive(Debug, Clone, PartialEq)]
pub struct TelemetrySnapshot {
    pub source: TelemetrySource,
    pub tbp_watts: Option<f32>,
    pub t_mem_c: Option<f32>,
    pub vram_global_used_mib: u32,
    pub dxgi_budget_mib: u32,
    pub ladder_state: HealthLevel,
    pub session_jpy: f32,
}

pub trait TelemetryProvider {
    fn poll_snapshot(&mut self) -> TelemetrySnapshot;
}

impl TelemetrySnapshot {
    pub fn from_collector<P, F>(collector: &mut P, hwinfo: F) -> Self
    where
        P: TelemetryProvider,
        F: FnOnce() -> Option<Self>,
    {
        let primary = collector.poll_snapshot();
        if primary.source != TelemetrySource::Unavailable {
            return primary;
        }
        Self::from_providers(|| None, hwinfo)
    }

    pub fn from_providers<F1, F2>(adlx_dxgi: F1, hwinfo: F2) -> Self
    where
        F1: FnOnce() -> Option<Self>,
        F2: FnOnce() -> Option<Self>,
    {
        if let Some(snap) = adlx_dxgi() {
            return Self {
                source: TelemetrySource::AdlxDxgi,
                ..snap
            };
        }
        if let Some(snap) = hwinfo() {
            return Self {
                source: TelemetrySource::Hwinfo64,
                ..snap
            };
        }
        Self {
            source: TelemetrySource::Unavailable,
            tbp_watts: None,
            t_mem_c: None,
            vram_global_used_mib: 0,
            dxgi_budget_mib: 14_848,
            ladder_state: HealthLevel::Green,
            session_jpy: 0.0,
        }
    }

    pub fn to_json_string(&self) -> String {
        let tbp = match self.tbp_watts {
            Some(v) if v.is_finite() => format!("{:.2}", v),
            _ => "null".to_string(),
        };
        let tmem = match self.t_mem_c {
            Some(v) if v.is_finite() => format!("{:.2}", v),
            _ => "null".to_string(),
        };
        let jpy = if self.session_jpy.is_finite() {
            self.session_jpy
        } else {
            0.0
        };
        format!(
            "{{\"source\":\"{}\",\"tbp_watts\":{},\"t_mem_c\":{},\"vram_global_used_mib\":{},\"dxgi_budget_mib\":{},\"ladder_state\":\"{}\",\"session_jpy\":{:.4}}}",
            self.source.as_str(),
            tbp,
            tmem,
            self.vram_global_used_mib,
            self.dxgi_budget_mib,
            self.ladder_state.ladder_name(),
            jpy
        )
    }
}

impl From<&TelemetrySnapshot> for HealthSnapshot {
    fn from(t: &TelemetrySnapshot) -> Self {
        Self {
            vram_used_mib: t.vram_global_used_mib,
            vram_budget_mib: t.dxgi_budget_mib,
            zero_ssd_ok: true,
            sdma_inflight: 0,
            t_mem_c: t.t_mem_c.filter(|v| v.is_finite()),
            jpy_per_1m_out: None,
            reboot_required: false,
        }
    }
}

pub fn format_tray_tooltip_telemetry(t: &TelemetrySnapshot) -> String {
    let base = format_tray_tooltip(&HealthSnapshot::from(t));
    let mut extra = vec![base];
    if let Some(w) = t.tbp_watts.filter(|v| v.is_finite()) {
        extra.push(format!("TBP {:.0}W", w));
    }
    let jpy = if t.session_jpy.is_finite() {
        t.session_jpy
    } else {
        0.0
    };
    extra.push(format!("累計 {:.2}円", jpy));
    extra.join(" | ")
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockProvider(TelemetrySnapshot);

    impl TelemetryProvider for MockProvider {
        fn poll_snapshot(&mut self) -> TelemetrySnapshot {
            self.0.clone()
        }
    }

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
        assert!(tip.contains("13.30円/1M出力"));
    }

    #[test]
    fn classifies_all_ladder_levels_and_labels() {
        let mut yellow_sdma = HealthSnapshot::healthy_default();
        yellow_sdma.sdma_inflight = 1;
        assert_eq!(HealthLevel::from_snapshot(&yellow_sdma), HealthLevel::Yellow);
        assert_eq!(HealthLevel::Yellow.ja_label(), "注意");
        assert_eq!(HealthLevel::Yellow.icon_key(), "yellow");
        assert_eq!(HealthLevel::Yellow.ladder_name(), "YELLOW");

        let mut orange_vram = HealthSnapshot::healthy_default();
        orange_vram.vram_used_mib = 13_824;
        assert_eq!(HealthLevel::from_snapshot(&orange_vram), HealthLevel::Orange);
        assert_eq!(HealthLevel::Orange.ja_label(), "警告");
        assert_eq!(HealthLevel::Orange.icon_key(), "orange");
        assert_eq!(HealthLevel::Orange.ladder_name(), "ORANGE");

        let mut red_reboot = HealthSnapshot::healthy_default();
        red_reboot.reboot_required = true;
        assert_eq!(HealthLevel::from_snapshot(&red_reboot), HealthLevel::Red);
        assert!(format_tray_tooltip(&red_reboot).contains("再起動推奨"));
        assert_eq!(HealthLevel::Red.ja_label(), "要対応");
        assert_eq!(HealthLevel::Red.icon_key(), "red");
        assert_eq!(HealthLevel::Red.ladder_name(), "RED");
    }

    #[test]
    fn classifies_red_on_zero_ssd_or_thermal() {
        let mut ssd_bad = HealthSnapshot::healthy_default();
        ssd_bad.zero_ssd_ok = false;
        assert_eq!(HealthLevel::from_snapshot(&ssd_bad), HealthLevel::Red);
        assert!(format_tray_tooltip(&ssd_bad).contains("0-SSD 超過"));

        let mut hot = HealthSnapshot::healthy_default();
        hot.t_mem_c = Some(94.0);
        assert_eq!(HealthLevel::from_snapshot(&hot), HealthLevel::Red);
    }

    #[test]
    fn telemetry_fallback_and_json_contract() {
        let snap = TelemetrySnapshot::from_providers(
            || None,
            || {
                Some(TelemetrySnapshot {
                    source: TelemetrySource::Hwinfo64,
                    tbp_watts: Some(180.0),
                    t_mem_c: Some(82.0),
                    vram_global_used_mib: 12_000,
                    dxgi_budget_mib: 14_848,
                    ladder_state: HealthLevel::Green,
                    session_jpy: 1.25,
                })
            },
        );
        assert_eq!(snap.source, TelemetrySource::Hwinfo64);
        let js = snap.to_json_string();
        assert!(js.contains("\"source\":\"hwinfo64\""));
        assert!(js.contains("\"tbp_watts\":180.00"));
        assert!(format_tray_tooltip_telemetry(&snap).contains("TBP 180W"));
    }

    #[test]
    fn collector_falls_back_when_unavailable_and_sanitizes_nan_json() {
        let mut unavail = MockProvider(TelemetrySnapshot::from_providers(|| None, || None));
        let fallback = TelemetrySnapshot::from_collector(&mut unavail, || None);
        assert_eq!(fallback.source, TelemetrySource::Unavailable);

        let mut active = MockProvider(TelemetrySnapshot {
            source: TelemetrySource::AdlxDxgi,
            tbp_watts: Some(f32::NAN),
            t_mem_c: Some(f32::INFINITY),
            vram_global_used_mib: 10_000,
            dxgi_budget_mib: 14_848,
            ladder_state: HealthLevel::Green,
            session_jpy: f32::NAN,
        });
        let primary = TelemetrySnapshot::from_collector(&mut active, || None);
        assert_eq!(primary.source, TelemetrySource::AdlxDxgi);
        let js = primary.to_json_string();
        assert!(js.contains("\"tbp_watts\":null"));
        assert!(js.contains("\"t_mem_c\":null"));
        assert!(js.contains("\"session_jpy\":0.0000"));
    }
}
