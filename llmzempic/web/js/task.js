import { api } from "./api.js";
import { $, button, callout, field, h, icon, menu, mount, toggleSwitch } from "./dom.js";
import { DOORS, modal } from "./dialogs.js";
import { confirmAction, saver, toast, toastError } from "./feedback.js";
import { jsonBlock } from "./json-view.js";
import { scheduleConfigSave } from "./project.js";
import { fromSchema, sample } from "./schema-model.js";
import { schemaEditor } from "./schema-editor.js";
import { S, app, catalogModel, recommendedModel } from "./state.js";

const KIND_CARDS = [
	["text", "text", "Text", "Messages, documents, file contents."],
	["image", "image", "Images", "Photos or screenshots, with optional text."],
];

const isDecisions = () => S.config.answer_mode === "decisions";

function pane() { return $("#tab-task"); }

function previewBody() {
	const parsed = fromSchema(S.config.schema);
	if (!parsed.ok) return h("p", { class: "faint" }, "A preview appears for schemas the visual editor understands.");
	if (!parsed.root.fields.length) return h("p", { class: "faint" }, isDecisions() ? "Add a question to see the answer take shape." : "Add output fields to see the answer take shape.");
	return jsonBlock(sample(parsed.root, Object.fromEntries(S.datasets.map((d) => [d.id, d.name]))));
}

function updatePreview() {
	const slot = $("#answer-preview");
	if (slot) mount(slot, previewBody());
}

function updateServerBits() {
	const prompt = $("#system-prompt");
	if (prompt) prompt.textContent = S.view.system_prompt;
	const slot = $("#schema-errors");
	if (slot) mount(slot, (S.view.schema_errors || []).map((e) => callout("bad", "alert-circle", e)));
}

// Switching the input kind also moves the base model to one that can read that kind of input.
async function setInputKind(kind) {
	if (kind === S.config.input_kind) return;
	if (kind === "image" && S.counts.all) {
		const ok = await confirmAction({
			title: "Switch this project to images?",
			text: "Examples without an image will be flagged until you give each one a picture or delete it.",
			action: "Switch to images",
		});
		if (!ok) return;
	}
	S.config.input_kind = kind;
	const entry = catalogModel(S.config.base_model);
	if (entry && Boolean(entry.vision) !== (kind === "image")) {
		const next = recommendedModel(kind);
		if (next) {
			S.config.base_model = next;
			toast(`Base model switched to ${catalogModel(next).name}, which can ${kind === "image" ? "read images" : "work with text"}.`);
		}
	}
	scheduleConfigSave();
	app.renderProjectHead();
	renderTask();
}

function setAnswerMode(mode) {
	if (mode === (S.config.answer_mode || "json")) return;
	S.config.answer_mode = mode;
	scheduleConfigSave();
	app.renderProjectHead();
	renderTask();
}

// Both are chosen when the project is made; this is where they change afterwards.
export function changeTypeDialog() {
	const body = h("div", { class: "dialog-body" });
	const cards = (label, options, current, onPick) => h("div", { class: "field" },
		h("span", { class: "field-label" }, label),
		h("div", { class: "choice-cards", role: "radiogroup", "aria-label": label }, options.map(([value, iconName, title, text]) => h("button", {
			type: "button", role: "radio", class: "choice-card", "aria-checked": String(current === value),
			onclick: async () => { await onPick(value); draw(); },
		}, h("span", { class: "choice-icon" }, icon(iconName)), h("span", {}, h("b", {}, title), h("span", { class: "muted small" }, text)),
			current === value ? icon("check-circle", "choice-check") : null))));
	const draw = () => mount(body,
		cards("Input", KIND_CARDS, S.config.input_kind || "text", setInputKind),
		cards("What the model does", DOORS, S.config.answer_mode || "json", setAnswerMode));
	draw();
	const dlg = modal((close) => [
		h("div", { class: "dialog-head" }, h("div", {}, h("h2", {}, "Input and answer type"), h("p", {}, "Your examples stay; they are checked again against the new type."))),
		body,
		h("div", { class: "dialog-foot" }, button("Done", { kind: "primary", onclick: close })),
	]);
	dlg.classList.add("wide");
}

async function applyTemplate(t) {
	const ok = await confirmAction({
		title: `Use the "${t.name}" starting point?`,
		text: `It replaces the instructions, the ${isDecisions() ? "questions" : "output structure"} and the input type.`,
		action: "Use it",
	});
	if (!ok) return;
	S.config.instructions = t.instructions;
	S.config.schema = structuredClone(t.schema);
	S.schemaMode = "visual";
	const kind = t.input_kind || "text";
	if (kind !== S.config.input_kind) await setInputKind(kind);
	scheduleConfigSave();
	renderTask();
}

async function inferSchema() {
	try {
		await saver.flush();
		const { schema } = await api(`/projects/${S.pid}/infer-schema`, { method: "POST" });
		S.config.schema = schema;
		scheduleConfigSave();
		renderTask();
		toast("Built from your examples' answers. Check the option lists and required fields.");
	} catch (e) {
		toastError(e);
	}
}

function jsonEditor() {
	const status = h("div", { class: "json-status" });
	const area = h("textarea", { class: "code schema-json", spellcheck: "false", rows: 18, value: JSON.stringify(S.config.schema, null, 2), "aria-label": "Output JSON Schema" });
	area.addEventListener("input", () => {
		try {
			const schema = JSON.parse(area.value);
			if (!schema || typeof schema !== "object" || Array.isArray(schema)) throw new Error("The schema must be a JSON object.");
			S.config.schema = schema;
			area.classList.remove("invalid");
			mount(status);
			scheduleConfigSave();
			updatePreview();
		} catch (err) {
			area.classList.add("invalid");
			mount(status, callout("warn", "alert", `Not valid JSON yet: ${err.message}`));
		}
	});
	return h("div", { class: "stack" }, area, status);
}

// The questions a decision model answers, or the fields an extraction model fills in: one editor, two faces.
function answerCard() {
	const decide = isDecisions();
	const parsed = fromSchema(S.config.schema);
	const mode = parsed.ok ? S.schemaMode : "json";
	const body = mode === "visual"
		? schemaEditor(parsed.root, (schema) => { S.config.schema = schema; scheduleConfigSave(); updatePreview(); }, { decide })
		: jsonEditor();
	// Starting points of the other kind would change what the project is; that lives in the project menu.
	const points = S.catalog.templates.filter((t) => t.answer_mode === (S.config.answer_mode || "json"));
	return h("section", { class: "card" },
		h("div", { class: "card-head" },
			h("div", {},
				h("h2", { class: "section-title" }, decide ? "Questions" : "Output"),
				h("p", { class: "muted small" }, decide
					? "What the model decides. Each question is answered on its own, from your options or with yes or no, with a confidence."
					: "The fields the model fills in. Every example is checked against them."),
			),
			h("div", { class: "row" },
				menu(button("Start from…", { icon: "layers", kind: "secondary", size: "sm" }), [
					...points.map((t) => ({ label: t.name, icon: t.input_kind === "image" ? "image" : "text", onclick: () => applyTemplate(t) })),
					"-",
					{ label: "Infer from example answers", icon: "braces", disabled: !S.counts.all, onclick: inferSchema },
				]),
				menu(button(null, { icon: "more", kind: "ghost", size: "sm", title: "More" }), [
					mode === "visual"
						? { label: "Edit as JSON Schema", icon: "braces", onclick: () => { S.schemaMode = "json"; renderTask(); } }
						: { label: "Edit visually", icon: "list", disabled: !parsed.ok, onclick: () => { S.schemaMode = "visual"; renderTask(); } },
				]),
			),
		),
		h("div", { class: "card-body stack" },
			parsed.ok ? null : callout("info", "info", h("b", {}, "Edit as JSON. "), `${parsed.reason} The visual editor covers text, numbers, yes/no, option lists, lists and nested groups.`),
			body,
			h("div", { id: "schema-errors", class: "stack" }),
		),
	);
}

function basicsCard() {
	const name = h("input", { type: "text", value: S.config.name || "", "aria-label": "Project name" });
	name.addEventListener("input", () => {
		S.config.name = name.value;
		$("#project-title").textContent = name.value || S.pid;
		scheduleConfigSave();
	});
	const instructions = h("textarea", { rows: 4, value: S.config.instructions || "", placeholder: "Decide whether the image shows or contains a hot dog." });
	instructions.addEventListener("input", () => {
		S.config.instructions = instructions.value;
		scheduleConfigSave();
	});
	return h("section", { class: "card card-pad stack-lg" },
		field("Name", name),
		field("Instructions", instructions, { help: "Tell the model what it is looking at and what matters. Be specific about edge cases." }),
	);
}

function asideCard() {
	const copy = button(null, { icon: "copy", kind: "ghost", size: "sm", title: "Copy system prompt", onclick: async (e) => {
		e.preventDefault(); // inside <summary>: copy without toggling
		try {
			await navigator.clipboard.writeText(S.view.system_prompt);
			toast("System prompt copied");
		} catch (err) {
			toastError(err);
		}
	} });
	return h("aside", { class: "task-aside" },
		h("section", { class: "card preview-card" },
			h("div", { class: "card-head" }, h("h2", { class: "section-title" }, "What your app receives")),
			h("div", { class: "card-body" },
				h("div", { id: "answer-preview" }, previewBody()),
				h("p", { class: "faint small" }, isDecisions() ? "Placeholder values. Each answer also comes with a confidence." : "Placeholder values in the shape your model will return."),
			),
		),
		h("details", { class: "card prompt-card" },
			h("summary", { class: "card-head" }, h("span", { class: "section-title" }, "System prompt"), copy),
			h("div", { class: "card-body stack" },
				h("pre", { id: "system-prompt", class: "code-block scroll small" }, S.view.system_prompt),
				isDecisions() ? null : toggleSwitch("Include the schema in the prompt (recommended)", S.config.include_schema_in_prompt !== false, (v) => {
					S.config.include_schema_in_prompt = v;
					scheduleConfigSave();
				}),
			),
		),
	);
}

export function renderTask() {
	mount(pane(), h("div", { class: "task-grid" },
		h("div", { class: "stack-lg" }, basicsCard(), answerCard()),
		asideCard(),
	));
	updateServerBits();
}

app.configSaved = () => { if (S.tab === "task") updateServerBits(); };
