"""Centralized Orchestrator coordinating Triage, Policy RAG, Writer, and Guard agents."""

import sys
import time
from src.agents import run_guard_agent, run_writer_agent
from src.policy_rag import PolicyRAG
from src.tools import OrderToolbox, load_orders_copy
from src.triage import TriageAgent

OUT_OF_SCOPE_REPLY = (
    "Terima kasih telah menghubungi TokoKita. Permintaan Anda berada di luar cakupan layanan otomatis kami "
    "dan akan kami eskalasi ke tim Customer Support manusia dalam maksimal 1x24 jam kerja."
)


class SupportOrchestrator:
    """Deterministic orchestrator with per-session order state, memory, and full agent trace."""

    def __init__(self, use_embeddings: bool = True, triage: TriageAgent | None = None, rag: PolicyRAG | None = None):
        self.triage = triage or TriageAgent()
        self.rag = rag or PolicyRAG(use_embeddings=use_embeddings)
        self.orders = load_orders_copy()
        self.memory: list[dict] = []

    def reset(self):
        """Restore clean seed order state and clear conversation memory."""
        self.orders = load_orders_copy()
        self.memory = []

    def handle_ticket(self, ticket: str, use_guard: bool = True, use_rag: bool = True) -> dict:
        t0 = time.time()
        trace: list[dict] = []
        api_calls = 0

        # Step 1: Triage Agent
        triage_res = self.triage.predict(ticket)
        api_calls += triage_res["api_calls"]
        trace.append({"step": "1. Triage Agent", "data": triage_res})

        if triage_res["intent"] == "out_of_scope":
            trace.append({"step": "2. Escalation", "data": {"reason": "Intent di luar 10 cakupan SOP TokoKita"}})
            self.memory.append({"ticket": ticket, "reply": OUT_OF_SCOPE_REPLY})
            return {
                "reply": OUT_OF_SCOPE_REPLY,
                "analysis": "Permintaan berada di luar 10 intent layanan TokoKita -> eskalasi ke CS manusia.",
                "intent": "out_of_scope",
                "confidence": triage_res["confidence"],
                "triage_source": triage_res["source"],
                "sop_chunks": [],
                "tool_calls": [],
                "guard_verdict": {"ok": True, "reason": "Eskalasi standar Poin 6.3", "source": "orchestrator"},
                "revised": False,
                "trace": trace,
                "api_calls": api_calls,
                "latency_sec": round(time.time() - t0, 2),
            }

        # Step 2: Policy Agent (RAG)
        sop_chunks = self.rag.search(ticket, intent=triage_res["intent"], k=3) if use_rag else []
        trace.append(
            {
                "step": "2. Policy Agent (RAG)",
                "data": [{"source": c["source"], "header": c["header"], "score": c["score"], "mode": c["rag_mode"]} for c in sop_chunks],
            }
        )

        # Step 3: Writer Agent (CoT + Tools)
        toolbox = OrderToolbox(self.orders)
        writer_res = run_writer_agent(
            ticket=ticket,
            intent=triage_res["intent"],
            sop_chunks=sop_chunks,
            toolbox=toolbox,
            memory=self.memory,
        )
        api_calls += writer_res["api_calls"]
        trace.append(
            {
                "step": "3. Writer Agent (CoT + Tools)",
                "data": {
                    "model": writer_res["model"],
                    "analysis": writer_res["analysis"],
                    "tool_calls": writer_res["tool_calls"],
                    "draft_reply": writer_res["reply"],
                },
            }
        )

        final_reply = writer_res["reply"]
        final_analysis = writer_res["analysis"]
        all_tool_calls = list(writer_res["tool_calls"])
        revised = False

        # Step 4: Guard Agent + max 1 self-correction revision loop
        if use_guard:
            verdict = run_guard_agent(final_reply, sop_chunks, all_tool_calls)
            api_calls += verdict["api_calls"]
            trace.append({"step": "4. Guard Agent", "data": verdict})
            if not verdict["ok"]:
                revised = True
                rev_res = run_writer_agent(
                    ticket=ticket,
                    intent=triage_res["intent"],
                    sop_chunks=sop_chunks,
                    toolbox=toolbox,
                    memory=self.memory,
                    feedback=verdict["reason"],
                )
                api_calls += rev_res["api_calls"]
                final_reply = rev_res["reply"]
                final_analysis = rev_res["analysis"] or final_analysis
                all_tool_calls.extend(rev_res["tool_calls"])
                trace.append(
                    {
                        "step": "5. Writer Agent (Revisi 1x)",
                        "data": {"model": rev_res["model"], "revised_reply": final_reply, "tool_calls": rev_res["tool_calls"]},
                    }
                )
        else:
            verdict = {"ok": True, "reason": "Guard dinonaktifkan", "source": "disabled"}

        self.memory.append({"ticket": ticket, "reply": final_reply})
        return {
            "reply": final_reply,
            "analysis": final_analysis,
            "intent": triage_res["intent"],
            "confidence": triage_res["confidence"],
            "triage_source": triage_res["source"],
            "sop_chunks": sop_chunks,
            "tool_calls": all_tool_calls,
            "guard_verdict": verdict,
            "revised": revised,
            "trace": trace,
            "api_calls": api_calls,
            "latency_sec": round(time.time() - t0, 2),
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m src.orchestrator "Min, paket A127 kok belum sampai?"')
        sys.exit(0)
    orch = SupportOrchestrator()
    res = orch.handle_ticket(" ".join(sys.argv[1:]))
    print(f"\n[INTENT] {res['intent']} ({res['confidence']}) via {res['triage_source']}")
    print(f"[TOOLS]  {[c['tool'] for c in res['tool_calls']]}")
    print(f"[GUARD]  ok={res['guard_verdict']['ok']} ({res['guard_verdict']['reason']}) | revised={res['revised']}")
    print(f"[STATS]  api_calls={res['api_calls']}, latency={res['latency_sec']}s")
    print(f"\n[ANALISIS]\n{res['analysis']}")
    print(f"\n[BALASAN]\n{res['reply']}\n")
