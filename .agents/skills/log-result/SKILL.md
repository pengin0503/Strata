---
name: log-result
description: Persist measured benchmark wins or failures to docs/RX7800XT_MEASURED_LEDGER.md, refresh docs/NEXT_ACTION.md, and push cleanly on Windows 11.
---

# Session Persistence & Git Push Procedure

Use this at the end of a benchmark or optimization cycle so the next chat inherits every measured win and dead end.

## 1. Update Ledger (`docs/RX7800XT_MEASURED_LEDGER.md`)
- Record both **wins** and **confirmed failures/regressions** with:
  - Date, model/stack, exact flags, context length
  - Measured `tok/s`, `wait for rings` / `pool` ms, VRAM MiB, and KLD/needle status
  - Clear verdict (`Adopted opt-in`, `Keep OFF`, or `Reverted`)

## 2. Refresh Active State (`docs/NEXT_ACTION.md`)
- Update **Current Records**, **Recommended Opt-In Flags** (if a new flag won), and the **Next Action Queue**.
- Do **not** edit `AGENTS.md` for routine score updates (keeping `AGENTS.md` static preserves prompt caching).

## 3. Commit & Push on Windows 11
Use OpenSSL SSL backend to avoid Windows schannel `SEC_E_UNTRUSTED_ROOT (0x80090325)`:

```powershell
git status -s
git add docs/RX7800XT_MEASURED_LEDGER.md docs/NEXT_ACTION.md
git commit -m "docs(ledger): log <short summary of measured result>"
git -c http.sslBackend=openssl push origin rx7800xt-opt
```
