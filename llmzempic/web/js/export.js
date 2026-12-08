import { api } from "./api.js";
import { $, button, callout, emptyState, field, h, mount } from "./dom.js";
import { toast, toastError } from "./feedback.js";
import { bytes } from "./format.js";
import { jsonBlock } from "./json-view.js";
import { loadRuns, selectRun } from "./project.js";
import { monitorCard } from "./monitor.js";
import { runSelect, statePill } from "./run-view.js";
import { fromSchema, sample } from "./schema-model.js";
import { S, activeJob, app, hardware } from "./state.js";

const GGUF = {
	q8_0: ["Q8_0", "Near-lossless, about 1 byte per parameter. Recommended."],
	q5_k_m: ["Q5_K_M", "Smaller, very close to Q8 quality."],
	q4_k_m: ["Q4_K_M", "Smallest and fastest on CPU. A few answers can differ from the app's own."],
	f16: ["F16", "Full precision, largest file."],
	bf16: ["BF16", "Full precision, largest file."],
	none: ["No GGUF", "Adapter and client files only."],
};

const SNIPPETS = [["php", "PHP"], ["csharp", "C#"], ["python", "Python"], ["llama_server", "HTTP"], ["ollama", "Ollama"], ["curl", "Decisions API (optional)"]];

async function startExport(opts, btn) {
	btn.disabled = true;
	try {
		await api(`/projects/${S.pid}/runs/${S.runId}/export`, { method: "POST", body: opts });
		await app.refreshSystem();
		await selectRun(S.runId);
		await loadRuns();
		renderExport();
		app.schedulePoll(500);
	} catch (e) {
		toastError(e);
		btn.disabled = false;
	}
}

function optionsCard(run) {
	const job = activeJob();
	const hw = hardware();
	const formats = S.catalog.gguf_types;
	let gguf = "q8_0";
	const formatList = h("div", { class: "format-list", role: "radiogroup", "aria-label": "Model file format" });
	const drawFormats = () => mount(formatList, formats.map((t) => {
		const [name, text] = GGUF[t] || [t, ""];
		return h("button", { type: "button", role: "radio", class: "format-option", "aria-checked": String(t === gguf), onclick: () => { gguf = t; drawFormats(); } },
			h("span", { class: "radio-dot" }), h("span", {}, h("b", {}, name), h("span", { class: "muted small" }, text)));
	}));
	drawFormats();
	const name = h("input", { type: "text", class: "code", value: run.model_name, spellcheck: "false" });
	const keep = h("input", { type: "checkbox" });
	const canOllama = Boolean(hw && hw.ollama);
	// The generated decision clients read llama-server, so registering with Ollama is opt-in for those runs.
	const ollama = h("input", { type: "checkbox", checked: canOllama && run.answer_mode !== "decisions", disabled: !canOllama });
	const go = button("Export", { icon: "box", kind: "primary", size: "lg", disabled: Boolean(job) });
	go.addEventListener("click", () => startExport({ gguf, ollama_name: name.value.trim(), keep_merged: keep.checked, ollama: ollama.checked }, go));
	return h("section", { class: "card card-pad stack-lg" },
		h("h2", { class: "section-title" }, "Export options"),
		h("div", { class: "field" }, h("span", { class: "field-label" }, "Model file"), formatList),
		field("Model name", name, { help: "Used for the Ollama tag and file names. Lowercase letters, digits and . _ : / -" }),
		h("div", { class: "stack" },
			h("label", { class: "check" }, ollama, canOllama ? "Register with Ollama when done" : "Register with Ollama (Ollama isn't installed here)"),
			h("label", { class: "check" }, keep, "Also keep the merged Hugging Face model (for transformers or vLLM)"),
		),
		h("div", { class: "row" }, go, job ? h("span", { class: "faint" }, `Waiting for the ${job.kind} job to finish`) : null),
	);
}

function statusCard(run) {
	const exp = run.export;
	if (!exp) return null;
	const exporting = exp.state === "running" || exp.state === "queued";
	const log = h("pre", { class: "code-block log nowrap" }, run.export_log || "(empty)");
	return h("section", { class: "card card-pad stack" },
		h("div", { class: "spread" },
			h("div", { class: "row" }, h("h2", { class: "section-title" }, "Export"), statePill(exp), exporting && exp.stage ? h("span", { class: "muted" }, exp.stage) : null),
			exporting ? button("Stop", { icon: "stop", kind: "secondary", onclick: () => app.stopRun(run.id) }) : null,
		),
		exporting ? h("div", { class: "progress indeterminate" }, h("span")) : null,
		exp.error ? callout("bad", "alert-circle", exp.error) : null,
		(exp.notes || []).map((note) => callout("info", "info", note)),
		h("details", { open: exporting }, h("summary", { class: "muted" }, "Export log"), log),
	);
}

function filesCard(run) {
	if (!run.files.length) return null;
	const shown = run.files.filter((f) => !f.path.startsWith("merged/"));
	const merged = run.files.filter((f) => f.path.startsWith("merged/"));
	const rows = shown.map((f) => h("tr", {}, h("td", {}, h("code", {}, f.path)), h("td", { class: "num" }, bytes(f.bytes))));
	if (merged.length) rows.push(h("tr", {}, h("td", {}, h("code", {}, `merged/ (${merged.length} files)`)), h("td", { class: "num" }, bytes(merged.reduce((a, f) => a + f.bytes, 0)))));
	return h("section", { class: "stack" },
		h("div", { class: "spread" },
			h("h2", { class: "section-title" }, "Files"),
			button("Open folder", { icon: "folder", kind: "secondary", size: "sm", onclick: openFolder }),
		),
		h("div", { class: "table-wrap" }, h("table", {}, h("tbody", {}, rows))),
	);
}

async function openFolder() {
	try {
		const { path } = await api(`/projects/${S.pid}/runs/${S.runId}/open`, { method: "POST" });
		toast(`Opened ${path}`);
	} catch (e) {
		toastError(e);
	}
}

function copyButton(text) {
	return button("Copy", { icon: "copy", kind: "ghost", size: "sm", onclick: async () => {
		try {
			await navigator.clipboard.writeText(text);
			toast("Copied");
		} catch (e) {
			toastError(e);
		}
	} });
}

async function renderGuide(box, run) {
	if (!S.guide) {
		try {
			S.guide = await api(`/projects/${S.pid}/runs/${S.runId}/snippets`);
		} catch (e) {
			mount(box, callout("bad", "alert-circle", e.message));
			return;
		}
	}
	const guide = S.guide;
	const tabs = SNIPPETS.filter(([k]) => k in guide.snippets);
	if (!(S.snippetTab in guide.snippets)) S.snippetTab = tabs[0][0];
	const code = guide.snippets[S.snippetTab] || "";
	const answer = fromSchema(guide.schema);
	const sets = Object.values(run.datasets || {}).map((d) => d.name);
	const exported = run.export && run.export.state === "completed";
	mount(box,
		h("p", { class: "muted" }, "Nothing from Llmzempic has to run beside the model. Start llama.cpp's server from the export folder",
			run.input_kind === "image" ? " with the image encoder" : "", ", then call a client."),
		exported ? null : callout("info", "info", "Export this run to get the model file the command names."),
		guide.note ? callout("warn", "alert", guide.note) : null,
		h("div", { class: "stack" },
			h("div", { class: "spread" }, h("h3", { class: "field-label" }, "Start the server"), copyButton(guide.serve)),
			h("pre", { class: "code-block" }, guide.serve),
		),
		h("div", { class: "stack" },
			h("h3", { class: "field-label" }, "What your app receives"),
			answer.ok ? jsonBlock(sample(answer.root, Object.fromEntries(S.datasets.map((d) => [d.id, d.name])))) : null,
			h("p", { class: "muted small" },
				guide.confidence ? "Plus a confidence from 0 to 1 for each answer. " : "Every answer has this shape. ",
				sets.length ? `Data set fields only answer with values from ${sets.join(" and ")}. ` : "",
				"If the server can't answer, the client raises ", h("code", {}, guide.errors[S.snippetTab] || guide.errors.python), "."),
		),
		h("div", { class: "spread" },
			h("div", { class: "tabs", role: "tablist" }, tabs.map(([k, label]) => h("button", {
				type: "button", role: "tab", "aria-selected": String(k === S.snippetTab), onclick: () => { S.snippetTab = k; renderGuide(box, run); },
			}, label))),
			copyButton(code),
		),
		h("pre", { class: "code-block nowrap snippet" }, code),
	);
}

export function renderExport() {
	const pane = $("#tab-export");
	const completed = S.runs.filter((r) => r.status.state === "completed");
	if (!completed.length) {
		mount(pane, emptyState("box", "Nothing to export yet", "Train a model first. Completed runs can be exported here.",
			button("Go to training", { kind: "secondary", onclick: () => app.showTab("train") })));
		return;
	}
	if (!S.run || !completed.some((r) => r.id === S.runId)) {
		selectRun(completed[0].id).then(renderExport, toastError);
		return;
	}
	const run = S.run;
	const guideBox = h("div", { class: "stack" });
	mount(pane, h("div", { class: "export-grid" },
		h("div", { class: "stack-lg" },
			completed.length > 1 ? field("Run", runSelect(renderExport)) : null,
			optionsCard(run),
			statusCard(run),
		),
		h("div", { class: "stack-lg" },
			filesCard(run),
			h("section", { class: "stack" },
				h("h2", { class: "section-title" }, "Use it from your code"),
				guideBox,
			),
			run.monitored ? monitorCard(run) : null,
		),
	));
	renderGuide(guideBox, run);
}
