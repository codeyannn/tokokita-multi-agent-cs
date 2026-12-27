/* TokoKita Multi-Agent CS — Client State & API Integration */

const state = {
  messages: [],
  orders: [],
  mutatedIds: new Set(),
  busy: false,
};

const els = {
  presetList: document.getElementById("preset-list"),
  toggleRag: document.getElementById("toggle-rag"),
  toggleGuard: document.getElementById("toggle-guard"),
  chatMessages: document.getElementById("chat-messages"),
  chatEmpty: document.getElementById("chat-empty"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  btnSend: document.getElementById("btn-send"),
  btnReset: document.getElementById("btn-reset"),
  btnToggleOrders: document.getElementById("btn-toggle-orders"),
  btnCloseOrders: document.getElementById("btn-close-orders"),
  ordersDrawer: document.getElementById("orders-drawer"),
  ordersTbody: document.getElementById("orders-tbody"),
  ordersCount: document.getElementById("orders-count"),
  ordersMutatedDot: document.getElementById("orders-mutated-dot"),
  turnCounter: document.getElementById("turn-counter"),
  traceMeta: document.getElementById("trace-meta"),
  traceEmpty: document.getElementById("trace-empty"),
  traceSkeleton: document.getElementById("trace-skeleton"),
  traceBody: document.getElementById("trace-body"),
  stepper: document.getElementById("pipeline-stepper"),
  mIntent: document.getElementById("m-intent"),
  mSource: document.getElementById("m-source"),
  mConfidence: document.getElementById("m-confidence"),
  mConfidenceNote: document.getElementById("m-confidence-note"),
  mLatency: document.getElementById("m-latency"),
  mRevised: document.getElementById("m-revised"),
  guardCard: document.getElementById("guard-card"),
  guardIcon: document.getElementById("guard-icon"),
  guardBadge: document.getElementById("guard-badge"),
  guardReason: document.getElementById("guard-reason"),
  guardSource: document.getElementById("guard-source"),
  sopCount: document.getElementById("sop-count"),
  sopList: document.getElementById("sop-list"),
  toolsCount: document.getElementById("tools-count"),
  cotText: document.getElementById("cot-text"),
  toolList: document.getElementById("tool-list"),
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Lightweight markdown formatter for safe assistant replies
function formatMarkdown(text) {
  const escaped = escapeHtml(text);
  const lines = escaped.split(/\r?\n/);
  const html = [];
  let inList = false;

  for (const raw of lines) {
    const line = raw.trim();
    const isBullet = /^[-*]\s+/.test(line);
    if (isBullet) {
      if (!inList) {
        html.push("<ul>");
        inList = true;
      }
      html.push(`<li>${inlineFormat(line.replace(/^[-*]\s+/, ""))}</li>`);
    } else {
      if (inList) {
        html.push("</ul>");
        inList = false;
      }
      if (line) {
        html.push(`<p>${inlineFormat(line)}</p>`);
      }
    }
  }
  if (inList) html.push("</ul>");
  return html.join("") || `<p>${escaped}</p>`;
}

function inlineFormat(s) {
  return s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function nowTime() {
  return new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit" });
}

function setBusy(isBusy) {
  state.busy = isBusy;
  els.btnSend.disabled = isBusy;
  els.chatInput.disabled = isBusy;
  els.btnReset.disabled = isBusy;
  document.querySelectorAll(".preset-card").forEach((b) => {
    b.disabled = isBusy;
  });
}

function setStepperState(states) {
  for (const [key, cfg] of Object.entries(states)) {
    const el = els.stepper.querySelector(`[data-step="${key}"]`);
    if (!el) continue;
    el.dataset.state = cfg.state;
    const sub = document.getElementById(`step-${key}-sub`);
    if (sub) sub.textContent = cfg.label;
  }
}

function appendMessage(role, content, isError = false) {
  els.chatEmpty.hidden = true;
  state.messages.push({ role, content });
  els.turnCounter.textContent = `${state.messages.length} pesan`;

  const wrapper = document.createElement("article");
  wrapper.className = `msg ${role}${isError ? " error" : ""}`;

  const sender = role === "user" ? "Pelanggan" : "TokoKita AI Support";
  wrapper.innerHTML = `
    <div class="msg-meta">
      <span>${sender}</span>
      <span class="mono">${nowTime()}</span>
    </div>
    <div class="msg-bubble">${role === "user" ? `<p>${escapeHtml(content)}</p>` : formatMarkdown(content)}</div>
  `;
  els.chatMessages.appendChild(wrapper);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function addChatSkeleton() {
  const sk = document.createElement("div");
  sk.className = "msg-skeleton";
  sk.id = "chat-loading-skeleton";
  sk.innerHTML = `
    <div class="skel-line w-90"></div>
    <div class="skel-line w-75"></div>
    <div class="skel-line w-50"></div>
  `;
  els.chatMessages.appendChild(sk);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
}

function removeChatSkeleton() {
  document.getElementById("chat-loading-skeleton")?.remove();
}

function renderTrace(res) {
  els.traceEmpty.hidden = true;
  els.traceSkeleton.hidden = true;
  els.traceBody.hidden = false;

  const isFallback = String(res.triage_source || "").includes("fallback");
  const isRevised = Boolean(res.revised);
  const gv = res.guard_verdict || { ok: true, reason: "-", source: "-" };
  const tools = res.tool_calls || [];
  const sops = res.sop_chunks || [];

  els.traceMeta.textContent = `${res.api_calls} API · ${res.latency_sec}s`;

  setStepperState({
    triage: { state: "done", label: isFallback ? "Fallback" : "LoRA" },
    policy: { state: "done", label: `${sops.length} SOP` },
    writer: { state: isRevised ? "revised" : "done", label: isRevised ? "Revisi 1×" : `${tools.length} Tool` },
    guard: { state: isRevised ? "revised" : "done", label: gv.ok ? "Lolos" : "Revisi 1×" },
  });

  // Metrics
  els.mIntent.textContent = res.intent || "-";
  els.mSource.textContent = res.triage_source || "-";
  const conf = typeof res.confidence === "number" ? res.confidence : 0;
  els.mConfidence.textContent = `${(conf * 100).toFixed(1)}%`;
  els.mConfidenceNote.textContent = isFallback ? "Gemini fallback aktif" : "Threshold ≥ 85% (lokal)";
  els.mLatency.textContent = `${res.api_calls}x / ${res.latency_sec}s`;
  els.mRevised.textContent = isRevised ? "Guard memicu revisi 1×" : "Tanpa revisi";

  // Guard Card
  els.guardCard.classList.toggle("is-ok", Boolean(gv.ok));
  els.guardCard.classList.toggle("is-revised", !gv.ok);
  els.guardIcon.classList.remove("icon-success", "icon-warning");
  els.guardIcon.classList.add(gv.ok ? "icon-success" : "icon-warning");
  els.guardIcon.querySelector("use").setAttribute(
    "href",
    `/assets/icons/sprite.svg#${gv.ok ? "shield-check" : "shield-alert"}`
  );
  els.guardBadge.className = `status-badge ${gv.ok ? "ok" : "revised"}`;
  els.guardBadge.textContent = gv.ok ? "Lolos SOP" : "Melanggar → Direvisi 1×";
  els.guardReason.textContent = gv.reason || "-";
  els.guardSource.textContent = `Sumber audit: ${gv.source || "-"}`;

  // Policy RAG
  els.sopCount.textContent = `${sops.length} poin`;
  if (!sops.length) {
    els.sopList.innerHTML = `<span class="empty-inline">Tidak ada poin SOP yang diambil.</span>`;
  } else {
    els.sopList.innerHTML = sops
      .map(
        (c) => `
        <div class="sop-item">
          <div class="sop-meta">
            <span class="sop-source mono">${escapeHtml(c.source)}</span>
            <span class="sop-header">${escapeHtml(c.header)}</span>
          </div>
          <span class="sop-score mono">${Number(c.score).toFixed(3)} · ${escapeHtml(c.rag_mode)}</span>
        </div>
      `
      )
      .join("");
  }

  // Writer CoT & Tool Calls
  els.toolsCount.textContent = `${tools.length} tool`;
  els.cotText.textContent = res.analysis || "(Tidak ada ringkasan CoT)";

  if (!tools.length) {
    els.toolList.innerHTML = `<span class="empty-inline">Tidak ada tool database yang dipanggil.</span>`;
  } else {
    els.toolList.innerHTML = tools
      .map((t) => {
        const ok = t.result && t.result.ok !== false;
        const payload = JSON.stringify({ args: t.args, result: t.result }, null, 2);
        return `
          <div class="tool-item">
            <div class="tool-head">
              <span class="tool-name mono">
                <svg class="icon icon-brand" width="14" height="14" aria-hidden="true">
                  <use href="/assets/icons/sprite.svg#tool-wrench"></use>
                </svg>
                ${escapeHtml(t.tool)}()
              </span>
              <span class="tool-status ${ok ? "ok" : "fail"}">${ok ? "Berhasil" : "Ditolak SOP"}</span>
            </div>
            <pre class="tool-json mono">${escapeHtml(payload)}</pre>
          </div>
        `;
      })
      .join("");
  }
}

function renderOrders() {
  els.ordersCount.textContent = String(state.orders.length);
  els.ordersMutatedDot.hidden = state.mutatedIds.size === 0;

  els.ordersTbody.innerHTML = state.orders
    .map((o) => {
      const mutated = state.mutatedIds.has(o.order_id);
      const statusCls = escapeHtml(o.status || "processing");
      return `
        <tr class="${mutated ? "is-mutated" : ""}">
          <td class="mono"><strong>${escapeHtml(o.order_id)}</strong></td>
          <td>${escapeHtml(o.customer_name)}</td>
          <td>${escapeHtml(o.item)}</td>
          <td><span class="order-badge ${statusCls}">${statusCls}</span></td>
          <td>${escapeHtml(o.address)}</td>
          <td class="mono">${o.days_since_delivered ?? "-"}</td>
          <td>${escapeHtml(o.refund_status || "-")}</td>
        </tr>
      `;
    })
    .join("");
}

async function sendTicket(message) {
  const trimmed = message.trim();
  if (!trimmed || state.busy) return;

  appendMessage("user", trimmed);
  els.chatInput.value = "";
  setBusy(true);
  addChatSkeleton();

  els.traceEmpty.hidden = true;
  els.traceBody.hidden = true;
  els.traceSkeleton.hidden = false;
  els.traceMeta.textContent = "Memproses...";
  setStepperState({
    triage: { state: "running", label: "Aktif" },
    policy: { state: "idle", label: "Antre" },
    writer: { state: "idle", label: "Antre" },
    guard: { state: "idle", label: "Antre" },
  });

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: trimmed,
        use_rag: els.toggleRag.checked,
        use_guard: els.toggleGuard.checked,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `HTTP ${resp.status}`);
    }

    removeChatSkeleton();
    appendMessage("assistant", data.result.reply);
    renderTrace(data.result);

    state.orders = data.orders || state.orders;
    (data.mutated_order_ids || []).forEach((id) => state.mutatedIds.add(id));
    renderOrders();
  } catch (err) {
    removeChatSkeleton();
    els.traceSkeleton.hidden = true;
    els.traceEmpty.hidden = false;
    els.traceMeta.textContent = "Gagal";
    setStepperState({
      triage: { state: "idle", label: "Idle" },
      policy: { state: "idle", label: "Idle" },
      writer: { state: "idle", label: "Idle" },
      guard: { state: "idle", label: "Idle" },
    });
    appendMessage("assistant", `Gagal memproses tiket: ${err.message}`, true);
  } finally {
    setBusy(false);
    els.chatInput.focus();
  }
}

async function resetSession() {
  if (state.busy) return;
  setBusy(true);
  try {
    const resp = await fetch("/api/reset", { method: "POST" });
    const data = await resp.json();
    state.messages = [];
    state.mutatedIds.clear();
    state.orders = data.orders || [];

    els.chatMessages.querySelectorAll(".msg, .msg-skeleton").forEach((n) => n.remove());
    els.chatEmpty.hidden = false;
    els.turnCounter.textContent = "0 pesan";

    els.traceBody.hidden = true;
    els.traceSkeleton.hidden = true;
    els.traceEmpty.hidden = false;
    els.traceMeta.textContent = "Menunggu tiket";
    setStepperState({
      triage: { state: "idle", label: "Idle" },
      policy: { state: "idle", label: "Idle" },
      writer: { state: "idle", label: "Idle" },
      guard: { state: "idle", label: "Idle" },
    });

    renderOrders();
  } finally {
    setBusy(false);
  }
}

function toggleOrdersDrawer(forceOpen) {
  const shouldOpen = typeof forceOpen === "boolean" ? forceOpen : els.ordersDrawer.hidden;
  els.ordersDrawer.hidden = !shouldOpen;
  els.btnToggleOrders.setAttribute("aria-expanded", String(shouldOpen));
}

async function bootstrap() {
  try {
    const [presetsRes, ordersRes] = await Promise.all([
      fetch("/api/presets").then((r) => r.json()),
      fetch("/api/orders").then((r) => r.json()),
    ]);

    els.presetList.innerHTML = (presetsRes.presets || [])
      .map(
        (p) => `
        <button type="button" class="preset-card ${p.type === "trap" ? "is-trap" : ""}" data-prompt="${escapeHtml(p.prompt)}">
          <div class="preset-top">
            <span class="preset-badge ${escapeHtml(p.type)}">${escapeHtml(p.badge)}</span>
            <span class="preset-order mono">${escapeHtml(p.order_id)}</span>
          </div>
          <span class="preset-title">${escapeHtml(p.title)}</span>
          <span class="preset-sub">${escapeHtml(p.subtitle)}</span>
        </button>
      `
      )
      .join("");

    els.presetList.querySelectorAll(".preset-card").forEach((btn) => {
      btn.addEventListener("click", () => sendTicket(btn.dataset.prompt));
    });

    state.orders = ordersRes.orders || [];
    renderOrders();
  } catch (err) {
    appendMessage("assistant", `Tidak dapat memuat data awal dari API: ${err.message}`, true);
  }
}

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendTicket(els.chatInput.value);
});

els.btnReset.addEventListener("click", resetSession);
els.btnToggleOrders.addEventListener("click", () => toggleOrdersDrawer());
els.btnCloseOrders.addEventListener("click", () => toggleOrdersDrawer(false));

bootstrap();
