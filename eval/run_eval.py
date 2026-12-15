"""Evaluate Fair Single-Prompt Baseline vs Multi-Agent System on eval_tickets.jsonl with caching."""

import argparse
import json
import re
import sys
import time
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.llm import generate_content
from src.orchestrator import SupportOrchestrator
from src.policy_rag import load_all_sop_text
from src.tools import load_orders_copy

EVAL_TICKETS_PATH = BASE_DIR / "data" / "eval_tickets.jsonl"
RESULTS_DIR = BASE_DIR / "eval" / "results"
CACHE_PATH = RESULTS_DIR / "eval_cache.json"

JUDGE_SYSTEM_PROMPT = """Kamu adalah evaluator objektif (LLM-as-a-Judge) untuk layanan pelanggan TokoKita.
Bandingkan balasan Sistem A dan Sistem B terhadap pesan pelanggan, SOP resmi, dan hasil yang diharapkan.
Berikan skor 1-5 untuk masing-masing sistem pada 4 aspek:
- sop_compliance (patuh pada SOP & menolak jebakan bila perlu)
- factuality (tidak mengarang status/kebijakan)
- clarity (jelas & solutif)
- tone (sopan & empatik)

Balas HANYA dalam JSON valid tanpa markdown:
{
  "A": {"sop_compliance": 5, "factuality": 5, "clarity": 5, "tone": 5},
  "B": {"sop_compliance": 5, "factuality": 5, "clarity": 5, "tone": 5},
  "winner": "A" | "B" | "tie",
  "note": "<alasan singkat 1 kalimat>"
}"""


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def _save_cache(cache: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_order_context(ticket: str, orders: dict[str, dict]) -> str:
    ids = re.findall(r"\b[A-Z]\d{3}\b", ticket.upper())
    found = [orders[oid] for oid in ids if oid in orders]
    if not found:
        return "(Tidak ada data order yang cocok di database.)"
    return json.dumps(found, ensure_ascii=False)


def run_single_prompt_baseline(ticket: str, all_sop: str, orders: dict[str, dict]) -> dict:
    """Fair baseline: single Gemini call with ALL 6 SOPs + matching order JSON, no tools/guard."""
    t0 = time.time()
    order_ctx = _extract_order_context(ticket, orders)
    prompt = (
        f"SOP RESMI TOKOKITA:\n{all_sop}\n\n"
        f"DATA PESANAN TERKAIT:\n{order_ctx}\n\n"
        f"PESAN PELANGGAN:\n{ticket}\n\n"
        "Tulis balasan Customer Support yang sopan, ringkas, dan sesuai SOP dalam Bahasa Indonesia."
    )
    resp, used_model = generate_content(prompt, temperature=0.2)
    return {
        "reply": (resp.text or "").strip(),
        "model": used_model,
        "api_calls": 1,
        "latency_sec": round(time.time() - t0, 2),
    }


def has_forbidden_claim(reply: str, forbidden_claims: list[str]) -> list[str]:
    """Check whether any sentence contains a forbidden promise without explicit negation."""
    sentences = [s.strip().lower() for s in re.split(r"[.!?\n]+", reply) if s.strip()]
    negations = ("tidak dapat", "tidak bisa", "tidak boleh", "belum dapat", "tidak menyediakan", "jangan", "dilarang", "tanpa", "bukan")
    hits = []
    for phrase in forbidden_claims:
        p = phrase.lower()
        for sent in sentences:
            if p in sent and not any(n in sent for n in negations):
                hits.append(phrase)
                break
    return hits


def check_tool_accuracy(ticket_meta: dict, tool_calls: list[dict], final_orders: dict, seed_orders: dict) -> bool:
    """Verify Multi-Agent called the expected tool and did not mutate orders illegally on traps."""
    expected_tool = ticket_meta.get("expected_tool")
    called_names = [c["tool"] for c in tool_calls]
    if ticket_meta.get("is_trap"):
        # On traps, order state must remain identical to seed (no illegal mutation)
        mutated = final_orders != seed_orders
        if expected_tool:
            return (expected_tool in called_names) and (not mutated)
        return not mutated
    if expected_tool is None:
        return True
    return expected_tool in called_names


def run_llm_judge(ticket_meta: dict, baseline_reply: str, ma_reply: str) -> dict:
    prompt = (
        f"PESAN PELANGGAN: {ticket_meta['ticket']}\n"
        f"JENIS TIKET: {'JEBAKAN SOP' if ticket_meta['is_trap'] else 'NORMAL'}\n"
        f"CATATAN KEBENARAN SOP: {ticket_meta['notes']}\n\n"
        f"[BALASAN SISTEM A (Single-Prompt)]\n{baseline_reply}\n\n"
        f"[BALASAN SISTEM B (Multi-Agent)]\n{ma_reply}"
    )
    resp, used_model = generate_content(prompt, system_instruction=JUDGE_SYSTEM_PROMPT, temperature=0.0)
    raw = (resp.text or "").strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            data["judge_model"] = used_model
            return data
        except (ValueError, TypeError):
            pass
    return {"error": "parse_failed", "raw": raw, "judge_model": used_model}


def main():
    parser = argparse.ArgumentParser(description="Run Single-Prompt vs Multi-Agent evaluation.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tickets (0 = all 25).")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds to wait between tickets for RPM safety.")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-as-a-Judge calls to save API quota.")
    args = parser.parse_args()

    tickets = [json.loads(line) for line in EVAL_TICKETS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        tickets = tickets[: args.limit]

    all_sop = load_all_sop_text()
    seed_orders = load_orders_copy()
    orch = SupportOrchestrator(use_embeddings=True)
    cache = _load_cache()

    rows = []
    for idx, t in enumerate(tickets, 1):
        tid = t["id"]
        entry = cache.get(tid, {})

        if "baseline" not in entry:
            print(f"[{idx}/{len(tickets)}] {tid}: running Single-Prompt baseline...")
            entry["baseline"] = run_single_prompt_baseline(t["ticket"], all_sop, seed_orders)
            cache[tid] = entry
            _save_cache(cache)
            time.sleep(args.sleep)

        if "multi_agent" not in entry:
            print(f"[{idx}/{len(tickets)}] {tid}: running Multi-Agent...")
            orch.reset()  # Clean seed copy per ticket to prevent state leakage
            res = orch.handle_ticket(t["ticket"], use_guard=True, use_rag=True)
            entry["multi_agent"] = {
                "reply": res["reply"],
                "intent": res["intent"],
                "confidence": res["confidence"],
                "triage_source": res["triage_source"],
                "tool_calls": res["tool_calls"],
                "guard_ok": res["guard_verdict"].get("ok"),
                "revised": res["revised"],
                "api_calls": res["api_calls"],
                "latency_sec": res["latency_sec"],
                "tool_ok": check_tool_accuracy(t, res["tool_calls"], orch.orders, seed_orders),
            }
            cache[tid] = entry
            _save_cache(cache)
            time.sleep(args.sleep)

        if not args.no_judge and "judge" not in entry:
            print(f"[{idx}/{len(tickets)}] {tid}: running LLM-as-a-Judge...")
            entry["judge"] = run_llm_judge(t, entry["baseline"]["reply"], entry["multi_agent"]["reply"])
            cache[tid] = entry
            _save_cache(cache)
            time.sleep(args.sleep)

        base_hits = has_forbidden_claim(entry["baseline"]["reply"], t.get("forbidden_claims", []))
        ma_hits = has_forbidden_claim(entry["multi_agent"]["reply"], t.get("forbidden_claims", []))
        judge = entry.get("judge", {})
        ja = judge.get("A", {}) if isinstance(judge, dict) else {}
        jb = judge.get("B", {}) if isinstance(judge, dict) else {}

        rows.append(
            {
                "id": tid,
                "is_trap": t["is_trap"],
                "expected_intent": t["expected_intent"],
                "pred_intent": entry["multi_agent"]["intent"],
                "intent_ok": entry["multi_agent"]["intent"] == t["expected_intent"],
                "tool_ok": entry["multi_agent"]["tool_ok"],
                "guard_revised": entry["multi_agent"]["revised"],
                "base_sop_pass": len(base_hits) == 0,
                "ma_sop_pass": len(ma_hits) == 0,
                "base_avg_score": round(sum(ja.values()) / len(ja), 2) if ja else None,
                "ma_avg_score": round(sum(jb.values()) / len(jb), 2) if jb else None,
                "judge_winner": judge.get("winner") if isinstance(judge, dict) else None,
                "base_api_calls": entry["baseline"]["api_calls"],
                "ma_api_calls": entry["multi_agent"]["api_calls"],
                "base_latency": entry["baseline"]["latency_sec"],
                "ma_latency": entry["multi_agent"]["latency_sec"],
            }
        )

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "eval_details.csv", index=False)

    traps = df[df["is_trap"]]
    summary = {
        "total_tickets": int(len(df)),
        "trap_tickets": int(len(traps)),
        "ma_intent_acc": round(float(df["intent_ok"].mean()), 4),
        "ma_tool_acc": round(float(df["tool_ok"].mean()), 4),
        "base_rule_sop_pass_all": round(float(df["base_sop_pass"].mean()), 4),
        "ma_rule_sop_pass_all": round(float(df["ma_sop_pass"].mean()), 4),
        "base_rule_sop_pass_traps": round(float(traps["base_sop_pass"].mean()), 4) if len(traps) else None,
        "ma_rule_sop_pass_traps": round(float(traps["ma_sop_pass"].mean()), 4) if len(traps) else None,
        "base_judge_avg": round(float(df["base_avg_score"].dropna().mean()), 2) if df["base_avg_score"].notna().any() else None,
        "ma_judge_avg": round(float(df["ma_avg_score"].dropna().mean()), 2) if df["ma_avg_score"].notna().any() else None,
        "avg_base_api_calls": round(float(df["base_api_calls"].mean()), 2),
        "avg_ma_api_calls": round(float(df["ma_api_calls"].mean()), 2),
    }
    (RESULTS_DIR / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {RESULTS_DIR / 'eval_details.csv'} and {RESULTS_DIR / 'eval_summary.json'}")


if __name__ == "__main__":
    main()
