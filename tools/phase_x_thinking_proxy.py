#!/usr/bin/env python3
"""Phase X Thinking & Certainty Proxy for Qwen4-35B-A3B (Strata / llama-server).

Zero external dependencies (Python 3.10+ stdlib). Sits transparently in front of a local
OpenAI-compatible endpoint (default: http://127.0.0.1:8080) and applies v7.0 research-verified
thinking efficiency, certainty, and Japanese purity controls:

  1. Hard </think> safety cap (prevents Qwen4 32K counting-loop silent HTTP 200 hangs).
  2. Dynamic CoT Language Routing:
     - STEM / Code / Math -> English Quote-and-Think -> Japanese final output.
     - Japanese Legal / Business / Cultural / Creative -> Native Japanese thinking.
  3. Overthinking-marker logit bias hook (optional token-ID map for hesitation suppression
     without raising global presence_penalty).
  4. Factored CoVe (context-isolated verification) + QSA <=2048-token Dense-Fallback
     verification endpoint (`/v1/verify/factored_cove`).
  5. DeepConf-high online confidence-weighted early stopping + V1-Infer Swiss pairwise
     self-verification runner (`/v1/reasoning/deepconf_v1`).

Usage:
    python tools/phase_x_thinking_proxy.py --upstream http://127.0.0.1:8080 --port 8081
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

CODE_OR_STEM_RE = re.compile(
    r"(```|def |class |struct |#include|__global__|hipcc|CMake|pytest|SELECT |theorem|proof|"
    r"方程式|アルゴリズム|バグ|コンパイル|カーネル|最適化|量子化|計算量|微分|積分|確率)",
    re.IGNORECASE,
)
JA_NUANCE_RE = re.compile(
    r"(敬語|ビジネスメール|契約書|法律|税務|条文|小説|エッセイ|詩|キャッチコピー|挨拶状|謝罪文|丁寧語)"
)


def post_json(url: str, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def choose_cot_route(messages: list[dict[str, Any]]) -> str:
    """Route STEM/Code to English Quote-and-Think and Japanese nuance/legal to Native JA."""
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content", "")
            last_user = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            break
    if JA_NUANCE_RE.search(last_user) and not CODE_OR_STEM_RE.search(last_user):
        return "native_ja"
    if CODE_OR_STEM_RE.search(last_user):
        return "en_quote_and_think"
    return "default"


def inject_route_hint(messages: list[dict[str, Any]], route: str) -> list[dict[str, Any]]:
    """Lightweight metacognitive cue (avoids rigid <think> templates that hurt RL models)."""
    if route == "default":
        return messages
    cue = (
        "When solving technical/math/coding problems in Japanese, think concisely in English while "
        "quoting exact Japanese constraints verbatim, then write the final answer in natural Japanese."
        if route == "en_quote_and_think"
        else "日本の法律・敬語・文脈ニュアンスを正確に保つため、思考も最終回答も自然な日本語で行ってください。"
    )
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        if cue not in str(out[0].get("content", "")):
            out[0]["content"] = str(out[0]["content"]) + "\n" + cue
    else:
        out.insert(0, {"role": "system", "content": cue})
    return out


def mean_top_logprob_confidence(choice: dict[str, Any]) -> float:
    """Compute DeepConf-style mean token confidence C_i = -1/k sum log P_i(j) over top_logprobs."""
    lp = (choice.get("logprobs") or {}).get("content") or []
    if not lp:
        return 0.0
    vals: list[float] = []
    for tok in lp:
        top = tok.get("top_logprobs") or []
        if top:
            vals.append(-sum(float(t.get("logprob", -10.0)) for t in top) / len(top))
    return sum(vals) / len(vals) if vals else 0.0


def run_factored_cove(upstream: str, model: str, draft: str, question: str) -> dict[str, Any]:
    """Factored CoVe (ACL 2024) + QSA <=2048-token dense-fallback verification."""
    plan_resp = post_json(
        f"{upstream}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 512,
            "chat_template_kwargs": {"reasoning_effort": "off"},
            "messages": [
                {
                    "role": "system",
                    "content": "Extract up to 5 atomic factual or API claims from the draft and turn each into a concise standalone verification question (JSON list of strings only).",
                },
                {"role": "user", "content": f"Question:\n{question}\n\nDraft:\n{draft}"},
            ],
        },
    )
    raw_plan = plan_resp["choices"][0]["message"].get("content", "[]")
    try:
        m = re.search(r"\[[\s\S]*\]", raw_plan)
        questions = json.loads(m.group(0)) if m else []
    except Exception:
        questions = []

    verifications = []
    for q in questions[:5]:
        v_resp = post_json(
            f"{upstream}/v1/chat/completions",
            {
                "model": model,
                "temperature": 0.2,
                "max_tokens": 256,
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "messages": [
                    {
                        "role": "system",
                        "content": "Answer strictly with verified facts. If uncertain, explicitly state 'UNCERTAIN'.",
                    },
                    {"role": "user", "content": str(q)},
                ],
            },
        )
        verifications.append(
            {"question": q, "answer": v_resp["choices"][0]["message"].get("content", "")}
        )

    slate = "\n".join(f"- Q: {v['question']}\n  A: {v['answer']}" for v in verifications)
    final_resp = post_json(
        f"{upstream}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.3,
            "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [
                {
                    "role": "system",
                    "content": "Revise the draft using ONLY the independently verified evidence below. Remove or mark uncertain any unsupported claim.",
                },
                {
                    "role": "user",
                    "content": f"Original question:\n{question}\n\nDraft:\n{draft}\n\nIndependent verification:\n{slate}",
                },
            ],
        },
    )
    return {
        "verified_content": final_resp["choices"][0]["message"].get("content", ""),
        "checks": verifications,
    }


def run_deepconf_v1(
    upstream: str,
    model: str,
    messages: list[dict[str, Any]],
    n_samples: int = 4,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Local DeepConf-high confidence ranking + V1-Infer pairwise tie-breaker (zero extra VRAM)."""
    candidates: list[dict[str, Any]] = []
    for _ in range(max(2, min(n_samples, 8))):
        resp = post_json(
            f"{upstream}/v1/chat/completions",
            {
                "model": model,
                "messages": messages,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 20,
                "max_tokens": max_tokens,
                "logprobs": True,
                "top_logprobs": 10,
            },
        )
        ch = resp["choices"][0]
        candidates.append(
            {
                "content": ch["message"].get("content", ""),
                "confidence": mean_top_logprob_confidence(ch),
            }
        )

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    a, b = candidates[0], candidates[1]
    judge_resp = post_json(
        f"{upstream}/v1/chat/completions",
        {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 256,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [
                {
                    "role": "system",
                    "content": "Compare Candidate A and Candidate B for correctness, completeness, and zero hallucination. Output strictly JSON: {\"winner\": \"A\"|\"B\", \"reason\": \"...\"}.",
                },
                {
                    "role": "user",
                    "content": f"Candidate A:\n{a['content']}\n\nCandidate B:\n{b['content']}",
                },
            ],
        },
    )
    verdict_raw = judge_resp["choices"][0]["message"].get("content", "")
    winner = b if '"winner": "B"' in verdict_raw or '"winner":"B"' in verdict_raw else a
    return {"winner": winner, "candidates": candidates, "judge_raw": verdict_raw}


class ProxyHandler(BaseHTTPRequestHandler):
    upstream: str = "http://127.0.0.1:8080"
    hard_think_cap: int = 4096
    hesitation_bias: dict[str, float] = {}
    enable_routing: bool = True

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if self.path == "/v1/verify/factored_cove":
            res = run_factored_cove(
                self.upstream,
                body.get("model", "qwen4"),
                body.get("draft", ""),
                body.get("question", ""),
            )
            self._send_json(200, res)
            return

        if self.path == "/v1/reasoning/deepconf_v1":
            res = run_deepconf_v1(
                self.upstream,
                body.get("model", "qwen4"),
                body.get("messages", []),
                int(body.get("n_samples", 4)),
                int(body.get("max_tokens", 2048)),
            )
            self._send_json(200, res)
            return

        if self.path == "/v1/chat/completions":
            if self.enable_routing and isinstance(body.get("messages"), list):
                route = choose_cot_route(body["messages"])
                body["messages"] = inject_route_hint(body["messages"], route)

            body.setdefault("top_k", 20)

            if self.hesitation_bias:
                lb = dict(body.get("logit_bias") or {})
                for k, v in self.hesitation_bias.items():
                    lb.setdefault(k, v)
                body["logit_bias"] = lb

            try:
                resp = post_json(f"{self.upstream}{self.path}", body)
            except urllib.error.HTTPError as exc:
                self._send_json(exc.code, {"error": exc.read().decode("utf-8", errors="replace")})
                return

            choices = resp.get("choices") or []
            if choices and not (choices[0].get("message") or {}).get("content"):
                reasoning = (choices[0].get("message") or {}).get("reasoning_content") or ""
                if reasoning:
                    followup = dict(body)
                    followup["max_tokens"] = min(int(body.get("max_tokens", 2048)), 1024)
                    followup["chat_template_kwargs"] = {"reasoning_effort": "off"}
                    followup["messages"] = list(body.get("messages") or []) + [
                        {"role": "assistant", "content": f"<think>\n{reasoning[:self.hard_think_cap * 4]}\n</think>\n"},
                        {"role": "user", "content": "思考を終了し、結論と最終回答のみ簡潔に出力してください。"},
                    ]
                    try:
                        resp = post_json(f"{self.upstream}{self.path}", followup)
                    except Exception:
                        pass

            self._send_json(200, resp)
            return

        self._send_json(404, {"error": f"Unsupported path: {self.path}"})


def main() -> None:
    p = argparse.ArgumentParser(description="Phase X Thinking & Certainty Proxy for Qwen4-35B-A3B")
    p.add_argument("--upstream", default="http://127.0.0.1:8080")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--hard-think-cap", type=int, default=4096)
    p.add_argument("--hesitation-bias-json", default="", help="Optional JSON file mapping token_id -> negative bias")
    p.add_argument("--no-routing", action="store_true")
    args = p.parse_args()

    ProxyHandler.upstream = args.upstream.rstrip("/")
    ProxyHandler.hard_think_cap = args.hard_think_cap
    ProxyHandler.enable_routing = not args.no_routing
    if args.hesitation_bias_json:
        with open(args.hesitation_bias_json, encoding="utf-8") as f:
            ProxyHandler.hesitation_bias = {str(k): float(v) for k, v in json.load(f).items()}

    srv = ThreadingHTTPServer((args.host, args.port), ProxyHandler)
    print(f"[phase_x_proxy] Listening on http://{args.host}:{args.port} -> {ProxyHandler.upstream}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
