// All document and model text reaches the page through text nodes, never innerHTML.
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error(LOCAL
      ? "Can't reach the server. Check that scripts/serve.py is still running."
      : "Can't reach the server. It may still be starting, so try again in a minute.");
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => ({}));
  throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
}
const api = async (path, options) => (await request(path, options)).json();

const json = (body) =>
  ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const post = (path, body) => api(path, json(body));

// Yields each answer the server sends: the unchecked draft first, then the checked one.
async function* askInSteps(body) {
  const reader = (await request("/v1/ask/stream", json(body))).body.getReader();
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (rest + decoder.decode(value, { stream: true })).split("\n");
    rest = lines.pop();
    for (const line of lines) yield JSON.parse(line);
  }
}

function say(id, text, tone = "") {
  $(id).textContent = text;
  $(id).className = `message ${tone}`;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}
const panelHead = (tone, name, title) =>
  el("div", { className: "ph" }, el("span", { className: `pic ${tone}` }, icon(name)), el("h2", {}, title));

// --- small markdown renderer: headings, lists, tables, code, bold, [n] citations ---

function inline(text, cite) {
  const out = [];
  let last = 0;
  for (const m of text.matchAll(/`([^`]+)`|\*\*(.+?)\*\*|\[(\d+)\]/g)) {
    out.push(text.slice(last, m.index));
    if (m[1]) out.push(el("code", {}, m[1]));
    else if (m[2]) out.push(el("strong", {}, ...inline(m[2], cite)));
    else out.push(cite ? cite(Number(m[3])) : m[0]);
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

const LIST = /^\s*(?:[-*]|(\d+)[.)])\s+/;
const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

function markdown(text, cite) {
  const lines = text.replace(/\r/g, "").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (/^\s*```/.test(line)) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      out.push(el("pre", {}, el("code", {}, code.join("\n"))));
    } else if (/^#{1,6}\s/.test(line)) {
      out.push(el(/^#{1,2}\s/.test(line) ? "h2" : "h3", {}, ...inline(line.replace(/^#+\s+/, ""), cite)));
      i++;
    } else if (line.trim().startsWith("|") && /^[\s|:-]+$/.test(lines[i + 1] ?? "")) {
      const head = el("tr", {}, ...cells(line).map((c) => el("th", { scope: "col" }, ...inline(c, cite))));
      const body = el("tbody");
      for (i += 2; i < lines.length && lines[i].trim().startsWith("|"); i++) {
        body.append(el("tr", {}, ...cells(lines[i]).map((c) => el("td", {}, ...inline(c, cite)))));
      }
      out.push(el("table", {}, el("thead", {}, head), body));
    } else if (LIST.test(line)) {
      const start = line.match(LIST)[1];
      const list = el(start ? "ol" : "ul", start ? { start: Number(start) } : {});
      for (; i < lines.length && LIST.test(lines[i]); i++) {
        list.append(el("li", {}, ...inline(lines[i].replace(LIST, ""), cite)));
      }
      out.push(list);
    } else {
      const para = [line];
      for (i++; i < lines.length && lines[i].trim() && !/^\s*```|^#{1,6}\s|^\s*\|/.test(lines[i]) && !LIST.test(lines[i]); i++) {
        para.push(lines[i]);
      }
      out.push(el("p", {}, ...inline(para.join(" "), cite)));
    }
  }
  return out;
}

// --- Ask ---

let status = null;
const VERDICT = {
  true: ["ok", "✓", "supported by the passage"],
  false: ["bad", "✗", "not supported by the passage"],
  null: ["warn", "?", "not checked"],
};
// Docs headings carry markup such as "`Response` { #response }"; show just the words.
const plain = (heading) => heading.replace(/\s*\{\s*#[^}]*\}/g, "").replace(/`/g, "");
const place = (item) => (item.heading_path ?? []).map(plain).join(" › ") || shortSource(item.source);
const shortSource = (source) => source.replace(/\\/g, "/").replace(/^.*?data\/corpus\//, "");
const percent = (x) => `${Math.round(x * 100)}%`;

function goToPassage(n) {
  const target = $(`passage-${n}`);
  if (!target) return;
  document.querySelectorAll(".passage.on").forEach((p) => p.classList.remove("on"));
  target.classList.add("on");
  target.scrollIntoView({ block: "nearest" });
  target.focus({ preventScroll: true });
}

const CHECKING = ["wait", "…", "being checked"];

function citeButton(citations, checking) {
  return (n) => {
    const mine = citations.filter((c) => c.n === n);
    // Show the worst verdict when one passage is cited for several claims.
    const verdict = mine.some((c) => c.supported === false) ? false
      : mine.length && mine.every((c) => c.supported === true) ? true : null;
    const [tone, mark, words] = checking && verdict === null ? CHECKING : VERDICT[verdict];
    const button = el("button", { type: "button", className: `cite ${tone}`, title: words }, `${n} ${mark}`);
    button.setAttribute("aria-label", `Source ${n}, ${words}`);
    button.onclick = () => goToPassage(n);
    return button;
  };
}

function confidence(c) {
  const parts = [
    ["Search agreement", c.retrieval, status.weights.retrieval],
    ["Citations supported", c.citation_coverage, status.weights.citation_coverage],
    ["Question fully answered", c.completeness, status.weights.completeness],
  ];
  const bar = el("div", { className: "bar" });
  bar.setAttribute("aria-hidden", "true");
  const list = el("ul", { className: "parts" });
  parts.forEach(([name, value, weight], i) => {
    const segment = el("span", { className: `p${i + 1}` });
    segment.style.width = `${value * weight * 100}%`;
    bar.append(segment);
    list.append(el("li", {}, el("span", { className: `key p${i + 1}` }), el("span", {}, name),
      el("span", {}, `${percent(value)}, worth up to ${Math.round(weight * 100)} points`)));
  });
  const threshold = el("i", {}, el("b", {}, `Needs ${percent(status.threshold)}`));
  threshold.style.left = `${status.threshold * 100}%`;
  bar.append(threshold);
  const enough = c.composite >= status.threshold;
  $("confidence").replaceChildren(
    panelHead(enough ? "green" : "amber", "shield", `Confidence ${percent(c.composite)}`), bar, list);
}

// The strip stays in place from draft to checked answer, so the text below does not jump.
function verdict(a, missing) {
  if (a.pending) return ["wait", "Checking the citations", "You can start reading, but don't rely on this answer yet."];
  if (missing) return ["warn", "No answer from your documents", ""];
  const good = a.citations.filter((c) => c.supported === true).length;
  const counted = a.citations.length
    ? `${good} of ${a.citations.length} citation${a.citations.length === 1 ? "" : "s"} supported by the passages.`
    : "It cites no passages.";
  if (a.unfinished) return ["warn", "The citations could not be checked", "Don't rely on this answer. Ask again to retry the check."];
  if (a.refusal) return ["warn", "Low confidence, so don't rely on this answer", `${counted} Check it against the passages.`];
  return [good === a.citations.length ? "ok" : "warn", "Citations checked", counted];
}

function showAnswer(a) {
  const missing = /^\s*NOT IN CORPUS/i.test(a.text);
  const text = a.text.replace(/^\s*NOT IN CORPUS[.:]?\s*/i, "");
  const box = $("answer");
  const hadFocus = box.contains(document.activeElement);
  const [tone, title, detail] = verdict(a, missing);
  box.replaceChildren(
    el("div", { className: `verdict ${tone}` }, el("h2", {}, title), detail ? el("p", {}, detail) : null),
    el("div", { className: "prose" }, ...markdown(text, citeButton(a.citations, a.pending))));
  if (hadFocus) box.focus({ preventScroll: true });
  const scored = !missing && !a.pending && !a.unfinished;
  $("confidence").hidden = !scored;
  if (scored) confidence(a.confidence);
  $("checks").hidden = !scored || !a.citations.length;
  $("checks").replaceChildren(panelHead("blue", "check", "Citation checks"),
    el("ul", { className: "checks" }, ...a.citations.map((c) => {
      const [tone, mark, words] = VERDICT[c.supported];
      return el("li", {}, el("span", { className: `pill ${tone}` }, `${mark} Source ${c.n} ${words}`),
        c.note ? el("div", {}, ...inline(c.note)) : null);
    })));
  const models = [a.generator && `Written by ${a.generator}`, a.judge && `checked by ${a.judge}`].filter(Boolean).join(", ");
  const time = a.pending || a.unfinished ? "Written in" : "Took";
  box.append(el("p", { className: "meta" }, `${models ? `${models}. ` : ""}${time} ${a.elapsed_s.toFixed(1)} s.`));
}

function passage(hit, n, linked) {
  const ranks = [
    ["Meaning", hit.dense_rank && `#${hit.dense_rank}`],
    ["Keywords", hit.sparse_rank && `#${hit.sparse_rank}`],
    ["Combined score", hit.rrf_score?.toFixed(4)],
    ["Reranker score", hit.rerank_score?.toFixed(2)],
  ].filter(([, value]) => value);
  const text = el("pre", {}, hit.text.replace(/[ \t]*\{\s*#[^}\n]*\}/g, ""));
  let more = null;
  if (hit.text.length > 300 || hit.text.split("\n").length > 5) {
    text.className = "short";
    more = el("button", { type: "button", className: "plink" }, "Show full passage");
    more.setAttribute("aria-expanded", "false");
    more.onclick = () => {
      const short = text.classList.toggle("short");
      more.textContent = short ? "Show full passage" : "Show less";
      more.setAttribute("aria-expanded", String(!short));
    };
  }
  const item = el("li", { className: "passage", tabIndex: -1 },
    el("h3", {}, `${n}. ${place(hit)}`),
    el("p", { className: "source" }, shortSource(hit.source) + (hit.page ? `, page ${hit.page}` : "")),
    el("dl", { className: "ranks" }, ...ranks.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v)))),
    text, more);
  if (linked) item.id = `passage-${n}`;
  return item;
}

const passages = (title, hits, linked) => el("section", { className: "panel" }, panelHead("amber", "layers", title),
  hits.length ? el("ol", { className: "passages" }, ...hits.map((h, i) => passage(h, i + 1, linked)))
    : el("p", {}, "No passages matched."));

$("ask-form").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const mode = new FormData(event.target).get("mode");
  $("ask-button").disabled = true;
  $("home").hidden = true;
  $("result").hidden = true;
  remember(question);
  say("ask-message", status?.ready === false
    ? "Loading the search models. The first question takes longer."
    : "Finding passages and writing an answer.", "busy");
  let answer = null;
  try {
    status = await api("/v1/status");
    const main = mode === "compare" ? "Sources by meaning and keywords" : mode === "dense" ? "Sources by meaning" : "Source passages";
    for await (const next of askInSteps({ question, mode: mode === "dense" ? "dense" : "hybrid" })) {
      const first = !answer;
      answer = next;
      showAnswer(answer);
      if (!first) continue; // the passages are the same, and may be open or scrolled
      $("evidence").replaceChildren(passages(main, answer.hits, true));
      $("result").hidden = false;
      say("ask-message", "");
      $("answer").focus({ preventScroll: true });
    }
    if (!answer || answer.pending) throw new Error("The server stopped before the answer was finished. Ask again.");
    if (mode === "compare") {
      $("evidence").append(passages("Sources by meaning only", await post("/v1/search", { query: question, mode: "dense" }), false));
    }
  } catch (error) {
    if (answer?.pending) showAnswer({ ...answer, pending: false, unfinished: true });
    say("ask-message", error.message, "error");
  } finally {
    $("ask-button").disabled = false;
    refreshStatus();
  }
};

$("question").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("ask-button").disabled) $("ask-form").requestSubmit();
  }
};
function askFrom(event) {
  if (event.target.tagName !== "BUTTON" || $("ask-button").disabled) return;
  $("question").value = event.target.textContent;
  $("ask-form").requestSubmit();
}
$("examples").onclick = askFrom;
$("recent").onclick = askFrom;

// Recent questions stay in this browser only.
function recentQuestions() {
  try {
    const saved = JSON.parse(localStorage.getItem("recent-questions"));
    return Array.isArray(saved) ? saved.filter((q) => typeof q === "string") : [];
  } catch {
    return [];
  }
}
function drawRecent() {
  const saved = recentQuestions();
  $("clear-recent").hidden = !saved.length;
  $("recent").replaceChildren(...(saved.length
    ? saved.map((q) => el("button", { type: "button" }, q))
    : [el("p", {}, "Questions you ask will be listed here, in this browser only.")]));
}
function remember(question) {
  const saved = [question, ...recentQuestions().filter((q) => q !== question)].slice(0, 4);
  try { localStorage.setItem("recent-questions", JSON.stringify(saved)); } catch { /* storage is off */ }
  drawRecent();
}
$("clear-recent").onclick = () => { localStorage.removeItem("recent-questions"); drawRecent(); };

function showHome() {
  if ($("ask-button").disabled) return;
  $("result").hidden = true;
  $("home").hidden = false;
  $("question").value = "";
  say("ask-message", "");
}

// --- Documents ---

let documents = [];
function drawDocuments() {
  const wanted = $("filter").value.toLowerCase();
  const rows = documents.filter((d) => `${d.title} ${d.source}`.toLowerCase().includes(wanted));
  if (!rows.length) {
    $("documents").replaceChildren(el("p", {}, documents.length ? "No documents match that filter." : "No documents yet. Add one above."));
    return;
  }
  const head = el("tr", {}, ...["Title", "File", "Format"].map((h) => el("th", { scope: "col" }, h)),
    el("th", { scope: "col", className: "num" }, "Passages"), el("th", { scope: "col" }, "Added"));
  $("documents").replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows.map((d) =>
    el("tr", {}, el("td", {}, plain(d.title)), el("td", {}, shortSource(d.source)), el("td", {}, d.format),
      el("td", { className: "num" }, String(d.chunks)), el("td", {}, new Date(d.ingested_at).toLocaleString()))))));
}
async function loadDocuments() {
  documents = await api("/v1/documents");
  drawDocuments();
}
$("filter").oninput = drawDocuments;

$("upload-form").onsubmit = async (event) => {
  event.preventDefault();
  const file = $("file").files[0];
  if (!file) return;
  $("upload-button").disabled = true;
  say("upload-message", `Adding ${file.name}.`, "busy");
  try {
    const r = await api(`/v1/ingest?filename=${encodeURIComponent(file.name)}`,
      { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file });
    say("upload-message", `Added ${file.name}: ${r.chunks_added} passages, ${r.duplicates_skipped} near-duplicates skipped.`);
    event.target.reset();
    await loadDocuments();
  } catch (error) {
    say("upload-message", error.message, "error");
  } finally {
    $("upload-button").disabled = false;
    refreshStatus();
  }
};

const drop = $("upload-form");
for (const type of ["dragenter", "dragover"]) {
  drop.addEventListener(type, (event) => { event.preventDefault(); drop.classList.add("over"); });
}
drop.addEventListener("dragleave", (event) => {
  if (!drop.contains(event.relatedTarget)) drop.classList.remove("over");
});
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  if (event.dataTransfer.files.length) $("file").files = event.dataTransfer.files;
});

// --- Home cards, evals, status, navigation ---

const SCORES = {
  success_rate_answerable: "Questions answered well",
  citation_accuracy: "Citations correct",
  retrieval_recall: "Right passages found",
  faithfulness_rate: "Faithful to sources",
  refusal_honesty: "Honest when unsure",
};
let evals = null;

function card(tone, name, label, value, note) {
  return el("section", { className: `kpi ${tone}` },
    el("div", {}, el("span", { className: "kic" }, icon(name)), el("div", {}, el("h2", {}, label), el("strong", {}, value))),
    el("p", {}, note));
}
function drawCards() {
  if (!status) return;
  const cards = [
    card("blue", "doc", "Documents", status.documents.toLocaleString(), "Ready to search"),
    card("purple", "layers", "Passages", status.chunks.toLocaleString(), "Indexed from your documents"),
  ];
  const looks = { success_rate_answerable: ["amber", "chat"], citation_accuracy: ["green", "check"], retrieval_recall: ["red", "target"] };
  for (const [key, [tone, name]] of Object.entries(looks)) {
    const value = evals?.metrics?.[key];
    if (typeof value === "number") {
      cards.push(card(tone, name, SCORES[key], percent(value), `Last test run, target ${percent(evals.targets[key])}`));
    }
  }
  $("kpis").replaceChildren(...cards);
}

async function loadEvals() {
  evals ??= await api("/v1/evals/latest");
  drawCards();
  const rows = Object.entries(SCORES).filter(([key]) => typeof evals.metrics?.[key] === "number").map(([key, name]) => {
    const value = evals.metrics[key];
    const target = evals.targets[key];
    const fill = el("span");
    const mark = el("i");
    fill.style.width = `${value * 100}%`;
    mark.style.left = `${target * 100}%`;
    return el("div", { className: "score" }, el("span", {}, name),
      el("div", { className: `track ${value >= target ? "" : "missed"}` }, fill, mark),
      el("strong", {}, `${(value * 100).toFixed(1)}%`),
      el("small", {}, el("span", { className: `pill ${value >= target ? "ok" : "warn"}` },
        `${value >= target ? "Met" : "Missed"} target ${percent(target)}`)));
  });
  $("scores").replaceChildren(...(rows.length ? rows : [el("p", {}, "No scores yet. Run the evals to create them.")]));
  $("report").replaceChildren(...(evals.markdown ? markdown(evals.markdown) : [el("p", {}, "No report yet.")]));
}

async function refreshStatus() {
  // The free host sleeps when idle, and the first request waits while it starts.
  const waking = LOCAL || status ? 0 : setTimeout(() => {
    $("status").textContent = "Waking the server";
    $("status-detail").textContent = "Can take a minute";
  }, 3000);
  try {
    status = await api("/v1/status");
    $("status").textContent = status.ready ? "Ready" : "Loading search models";
    $("status-detail").textContent = status.reranker === null ? "" : `Reranker ${status.reranker ? "on" : "off"}`;
    $("status-dot").className = status.ready ? "up" : "";
    $("nav-count").textContent = status.documents;
    $("nav-count").hidden = false;
    $("upload-form").hidden = status.read_only;
    $("read-only").hidden = !status.read_only;
    $("add-link").hidden = status.read_only || !$("page-documents").hidden;
    drawCards();
    if (!status.ready) setTimeout(refreshStatus, 4000);
  } catch {
    $("status").textContent = "Server offline";
    $("status-detail").textContent = "";
    $("status-dot").className = "down";
    if (!LOCAL) setTimeout(refreshStatus, 10000);
  } finally {
    clearTimeout(waking);
  }
}

const PAGES = {
  ask: ["Ask", "Answers from your documents, with every citation checked"],
  documents: ["Documents", "Everything Librarian can search"],
  evals: ["Evals", "How well it answers a fixed set of test questions"],
};
function navigate() {
  const page = location.hash.slice(1) in PAGES ? location.hash.slice(1) : "ask";
  for (const name of Object.keys(PAGES)) $(`page-${name}`).hidden = name !== page;
  [$("title").textContent, $("subtitle").textContent] = PAGES[page];
  document.querySelectorAll(".nav").forEach((a) => {
    if (a.hash === `#${page}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  $("add-link").hidden = page === "documents" || Boolean(status?.read_only);
  document.querySelector(".main").scrollTop = 0;
  const target = { documents: [loadDocuments, "documents"], evals: [loadEvals, "scores"] }[page];
  if (target) target[0]().catch((e) => $(target[1]).replaceChildren(el("p", { className: "message error" }, e.message)));
}
addEventListener("hashchange", navigate);
// Choosing Ask while already there goes back to the start page.
document.querySelectorAll('.sidebar a[href="#ask"]').forEach((a) => {
  a.addEventListener("click", () => { if (!$("page-ask").hidden) showHome(); });
});
navigate();
drawRecent();
refreshStatus();
loadEvals().catch(() => {}); // the cards simply show fewer numbers; the Evals page reports errors
