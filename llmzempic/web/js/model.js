import { button, callout, field, h, icon, mount, pill, seg } from "./dom.js";
import { modal } from "./dialogs.js";
import { scheduleConfigSave } from "./project.js";
import { shortModel } from "./format.js";
import { S, app, catalogModel, hardware, isImageProject, modelsForKind } from "./state.js";

const FIT = {
	good: ["good", "Fits"],
	tight: ["warn", "Tight fit"],
	slow: ["warn", "Slow here"],
	"too-big": ["bad", "Too big"],
};

const PRESETS = {
	quick: ["Quick", "A first look in minutes. Good while you're still collecting examples."],
	balanced: ["Balanced", "The usual choice once your examples are in good shape."],
	thorough: ["Thorough", "Learns the most from every example. Slowest."],
};

const TRAINING_FIELDS = [
	{ key: "epochs", label: "Epochs", step: 1, min: 1, help: "Passes over the examples." },
	{ key: "learning_rate", label: "Learning rate", step: 0.00001, min: 0 },
	{ key: "lora_r", label: "LoRA rank", step: 1, min: 1, help: "Higher learns more and uses more memory." },
	{ key: "lora_alpha", label: "LoRA alpha", step: 1, min: 1 },
	{ key: "lora_dropout", label: "LoRA dropout", step: 0.01, min: 0 },
	{ key: "batch_size", label: "Batch size", step: 1, min: 1, help: "Lower it if training runs out of memory." },
	{ key: "grad_accum", label: "Gradient accumulation", step: 1, min: 1 },
	{ key: "max_seq_length", label: "Max tokens per example", step: 64, min: 0, help: "0 fits the longest example." },
	{ key: "eval_fraction", label: "Held-out share", step: 0.05, min: 0, help: "Kept aside for scoring (needs 10+ examples)." },
	{ key: "eval_max", label: "Held-out examples to score", step: 50, min: 1, max: 2000, help: "Caps the held-out set; scoring each one takes a moment." },
	{ key: "max_examples", label: "Use at most N examples (0 = all)", step: 1000, min: 0, help: "Trains on a sample. Values with few examples are always kept." },
	{ key: "quantization", label: "Quantization", options: [["auto", "Auto"], ["4bit", "4-bit QLoRA"], ["none", "None (16-bit)"]] },
	{ key: "accelerator", label: "Accelerator", options: [["auto", "Auto (Unsloth if installed)"], ["unsloth", "Unsloth"], ["off", "Standard PEFT"]], help: "Unsloth is used for text models only." },
	{ key: "seed", label: "Random seed", step: 1, min: 0 },
	{ key: "kl_weight", label: "KL anchor weight", step: 0.05, min: 0, decisions: true, help: "Keeps the model's general language close to the base model while it learns to decide. 0 turns it off." },
	{ key: "compare_generation", label: "Compare with generated JSON", decisions: true, options: [[false, "No"], [true, "Yes (slower scoring)"]], help: "Also scores the base model writing JSON answers, the usual approach, on the held-out examples." },
	{ key: "decision_loss", label: "Decision loss", decisions: true, options: [["listwise", "Listwise over the options"], ["token", "Answer tokens only"]], help: "Listwise also trains the probabilities across each question's options." },
];

function hardwareNote() {
	const hw = hardware();
	if (!hw) return null;
	if (hw.device !== "cuda") {
		return callout("warn", "cpu", h("b", {}, "No NVIDIA GPU found. "), "Training runs on the CPU: fine for the smallest models, very slow above 1B parameters. Exported models still run well on CPUs.");
	}
	const parts = [`${hw.gpus[0].name} with ${hw.vram_gb} GB of video memory.`];
	parts.push(hw.can_4bit ? "Models that don't fit at 16-bit train in 4-bit automatically." : "Install bitsandbytes to train bigger models in 4-bit.");
	if (!isImageProject()) parts.push(hw.can_unsloth ? "Unsloth makes training faster." : "");
	return h("p", { class: "muted" }, parts.join(" "));
}

function modelCard(m, pick) {
	const selected = m.id === S.config.base_model;
	const [tone, fitText] = FIT[m.fit] || ["", m.fit];
	return h("button", { type: "button", class: "model-card", role: "radio", "aria-checked": String(selected), onclick: () => pick(m.id) },
		h("div", { class: "spread" },
			h("span", { class: "faint small" }, m.tier),
			selected ? icon("check-circle", "model-check") : m.recommended ? pill("Recommended", "info") : null,
		),
		h("span", { class: "model-name" }, m.name),
		h("code", { class: "model-id ellipsis" }, m.id),
		h("div", { class: "model-facts" },
			h("span", { class: "model-size num" }, `${m.params_b < 1 ? Math.round(m.params_b * 1000) + "M" : m.params_b + "B"}`),
			h("span", { class: "faint" }, m.license),
			m.gated ? pill("Gated", "warn", { iconName: "alert" }) : null,
		),
		h("div", { class: "model-fit" }, pill(fitText, tone, { dot: true }), h("span", { class: "faint small" }, m.fit_detail)),
		h("p", { class: "muted small" }, m.notes),
	);
}

// The model cards under a slider that hides models needing more memory to train than it allows. It starts
// at this machine's video memory; the chosen model always stays in view.
function modelGrid(models, pick) {
	const grid = h("div", { class: "model-grid", role: "radiogroup", "aria-label": "Base model" });
	const needs = models.map((m) => m.memory_gb).filter((n) => typeof n === "number");
	if (needs.length < 2) return mount(grid, models.map((m) => modelCard(m, pick)));
	const hw = hardware();
	const onGpu = Boolean(hw && hw.device === "cuda");
	const [min, max] = [Math.ceil(Math.min(...needs)), Math.ceil(Math.max(...needs))];
	if (S.modelMemory === null) S.modelMemory = onGpu ? Math.floor(hw.vram_gb) : max;
	const slider = h("input", {
		type: "range", min, max, step: 1, value: Math.min(max, Math.max(min, S.modelMemory)),
		"aria-label": `Most ${onGpu ? "video memory" : "memory"} a model may need to train, in GB`,
	});
	const label = h("span", { class: "field-label" });
	const count = h("span", { class: "faint small num" });
	const draw = () => {
		const limit = Number(slider.value);
		const shown = models.filter((m) => !(m.memory_gb > limit) || m.id === S.config.base_model);
		label.textContent = `Trains in up to ${limit} GB of ${onGpu ? "video memory" : "memory"}`;
		count.textContent = `${shown.length} of ${models.length} models`;
		mount(grid, shown.map((m) => modelCard(m, pick)));
	};
	slider.addEventListener("input", () => {
		S.modelMemory = Number(slider.value);
		draw();
	});
	draw();
	return h("div", { class: "stack" }, h("div", { class: "field" }, h("div", { class: "spread" }, label, count), slider), grid);
}

function modelChoices(pick) {
	const kind = isImageProject() ? "image" : "text";
	const models = modelsForKind(kind);
	const current = catalogModel(S.config.base_model);
	const custom = h("input", { type: "text", class: "code", value: current ? "" : S.config.base_model || "", placeholder: kind === "image" ? "e.g. Qwen/Qwen3-VL-8B-Instruct" : "e.g. Qwen/Qwen2.5-7B-Instruct", spellcheck: "false" });
	custom.addEventListener("change", () => { if (custom.value.trim()) pick(custom.value.trim()); });
	const mismatch = current && Boolean(current.vision) !== (kind === "image");
	return [
		hardwareNote(),
		mismatch ? callout("bad", "alert-circle", h("b", {}, `${current.name} ${kind === "image" ? "can't read images." : "is a vision model."} `), `Pick one of the ${kind === "image" ? "vision" : "text"} models below.`) : null,
		models.length ? modelGrid(models, pick) : callout("info", "info", "No catalog models for this input type yet. Enter a model id below."),
		field("Another model", custom, { hint: "any Hugging Face id or local folder", help: current ? null : S.config.base_model ? `Using ${S.config.base_model}.` : null }),
	];
}

export function modelDialog() {
	const body = h("div", { class: "dialog-body" });
	const pick = (id) => {
		S.config.base_model = id;
		scheduleConfigSave();
		mount(body, modelChoices(pick));
		app.views.train();
		app.renderStepper();
		app.renderSidebar();
	};
	mount(body, modelChoices(pick));
	const dlg = modal((close) => [
		h("div", { class: "dialog-head" }, h("div", {},
			h("h2", {}, "Base model"),
			h("p", {}, isImageProject() ? "Vision models read images. Bigger is smarter, and slower to train and run." : "Bigger is smarter, and slower to train and run."))),
		body,
		h("div", { class: "dialog-foot" }, button("Done", { kind: "primary", onclick: close })),
	]);
	dlg.classList.add("wide");
}

export function advancedDialog() {
	const t = S.config.training;
	const controls = TRAINING_FIELDS.filter((f) => !f.decisions || S.config.answer_mode === "decisions").map((f) => {
		const value = t[f.key];
		const control = f.options
			? h("select", {}, f.options.map(([v, label]) => h("option", { value: v, selected: v === value }, label)))
			: h("input", { type: "number", step: f.step, min: f.min, max: f.max, value });
		control.addEventListener("change", () => {
			t[f.key] = f.options ? f.options.find(([v]) => String(v) === control.value)[0] : Math.min(f.max ?? Infinity, Math.max(f.min ?? -Infinity, Number(control.value)));
			if (!f.options) control.value = t[f.key];
			scheduleConfigSave();
			app.views.train();
		});
		return field(f.label, control, { help: f.help });
	});
	const dlg = modal((close) => [
		h("div", { class: "dialog-head" }, h("div", {}, h("h2", {}, "Advanced settings"), h("p", {}, "The presets set the first four. Everything is saved as you change it."))),
		h("div", { class: "settings-grid" }, controls),
		h("div", { class: "dialog-foot" }, button("Done", { kind: "primary", onclick: close })),
	]);
	dlg.classList.add("wide");
}

// The preset whose values the training settings currently match, or null for custom settings.
function activePreset() {
	const t = S.config.training;
	const match = Object.entries(S.catalog.presets).find(([, values]) => Object.entries(values).every(([k, v]) => Number(t[k]) === v));
	return match ? match[0] : null;
}

// The model and how hard to train, as two rows of the Train step's card.
export function trainingChoices(onChange) {
	const entry = catalogModel(S.config.base_model);
	const [tone, fitText] = (entry && FIT[entry.fit]) || ["", ""];
	const preset = activePreset();
	const pick = (name) => {
		Object.assign(S.config.training, S.catalog.presets[name], { preset: name });
		scheduleConfigSave();
		onChange();
	};
	return h("div", { class: "stack" },
		h("div", { class: "field" },
			h("div", { class: "spread" },
				h("span", { class: "field-label" }, "Model"),
				h("button", { type: "button", class: "link-btn", onclick: modelDialog }, "Change"),
			),
			h("span", { class: "row-tight" },
				h("b", {}, entry ? entry.name : shortModel(S.config.base_model) || "Not chosen"),
				fitText ? pill(fitText, tone, { dot: true }) : null),
		),
		h("div", { class: "field" },
			h("div", { class: "spread" },
				h("span", { class: "field-label" }, "Training"),
				h("button", { type: "button", class: "link-btn", onclick: advancedDialog }, "Advanced…"),
			),
			seg(Object.keys(S.catalog.presets).map((name) => [name, (PRESETS[name] || [name])[0]]), preset, pick, { label: "Training preset" }),
			h("span", { class: "field-help" }, preset ? (PRESETS[preset] || ["", ""])[1] : "Custom settings."),
		),
	);
}
