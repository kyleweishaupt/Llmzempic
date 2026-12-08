import { api } from "./api.js";
import { button, field, h, icon, mount } from "./dom.js";
import { toast, toastError } from "./feedback.js";
import { loadProjects } from "./project.js";
import { S, app } from "./state.js";

export function modal(build) {
	const dlg = h("dialog", {});
	const close = () => { dlg.close(); };
	dlg.addEventListener("close", () => dlg.remove());
	mount(dlg, build(close));
	document.body.append(dlg);
	dlg.showModal();
	return dlg;
}

// The two kinds of model. Each starting point belongs to one (its answer_mode).
export const DOORS = [
	["decisions", "sliders", "Decide", "Choose from options you list, or answer yes or no. Each answer comes with a confidence."],
	["json", "braces", "Extract", "Fill in fields you design: text, numbers, lists. For answers that are more than a choice, like a category plus a reason."],
];

export function newProjectDialog() {
	let door = null;
	let template = null;
	const name = h("input", { type: "text", required: true, placeholder: "Is it a hot dog?", "aria-label": "Project name" });
	const doors = h("div", { class: "choice-cards", role: "radiogroup", "aria-label": "What the model does" });
	const grid = h("div", { class: "template-grid", role: "radiogroup", "aria-label": "Starting point" });
	const rest = h("div", { class: "stack", hidden: true }, h("div", { class: "field" }, h("span", { class: "field-label" }, "Start from"), grid), field("Name", name));
	const create = button("Create project", { kind: "primary", type: "submit", disabled: true });
	const draw = () => {
		const points = S.catalog.templates.filter((t) => t.answer_mode === door);
		if (!points.some((t) => t.id === template)) template = points.length ? points[0].id : null;
		mount(doors, DOORS.map(([value, iconName, title, text]) => h("button", {
			type: "button", role: "radio", class: "choice-card", "aria-checked": String(door === value),
			onclick: () => { door = value; draw(); name.focus(); },
		}, h("span", { class: "choice-icon" }, icon(iconName)), h("span", {}, h("b", {}, title), h("span", { class: "muted small" }, text)),
			door === value ? icon("check-circle", "choice-check") : null)));
		mount(grid, points.map((t) => h("button", {
			type: "button", role: "radio", class: "template-card", "aria-checked": String(t.id === template),
			onclick: () => { template = t.id; draw(); },
		},
			h("span", { class: "choice-icon" }, icon(t.input_kind === "image" ? "image" : "text")),
			h("span", {}, h("b", {}, t.name), h("span", { class: "muted small" }, t.description || "")),
		)));
		rest.hidden = !door;
		create.disabled = !door;
	};
	draw();
	const dlg = modal((close) => h("form", { method: "dialog", onsubmit: async (e) => {
		e.preventDefault();
		if (!name.value.trim()) { name.focus(); return; }
		const submit = create;
		submit.disabled = true;
		try {
			const view = await api("/projects", { method: "POST", body: { name: name.value.trim(), template } });
			close();
			await loadProjects();
			app.renderSidebar();
			await app.openProject(view.id, "task");
		} catch (err) {
			toastError(err);
			submit.disabled = false;
		}
	} },
		h("div", { class: "dialog-head" }, h("div", {}, h("h2", {}, "New project"), h("p", {}, "You can change everything later."))),
		h("div", { class: "dialog-body" },
			h("div", { class: "field" }, h("span", { class: "field-label" }, "What should the model do?"), doors),
			rest,
		),
		h("div", { class: "dialog-foot" },
			button("Cancel", { kind: "ghost", onclick: close }),
			create,
		),
	));
	dlg.classList.add("wide");
}

export async function settingsDialog() {
	let data;
	try {
		data = await api("/settings");
	} catch (e) {
		toastError(e);
		return;
	}
	const token = h("input", { type: "password", autocomplete: "off", placeholder: data.hf_token_set ? "Saved. Type to replace it." : "hf_…" });
	const llama = h("input", { type: "text", class: "code", spellcheck: "false", value: data.llama_cpp_dir || "" });
	const genUrl = h("input", { type: "text", class: "code", spellcheck: "false", value: data.generator_url || "" });
	const genModel = h("input", { type: "text", class: "code", spellcheck: "false", value: data.generator_model || "", placeholder: "e.g. qwen2.5:14b" });
	const genKey = h("input", { type: "password", autocomplete: "off", placeholder: data.generator_key_set ? "Saved. Type to replace it." : "Only if the endpoint needs one" });
	modal((close) => h("form", { method: "dialog", onsubmit: async (e) => {
		e.preventDefault();
		const body = { llama_cpp_dir: llama.value.trim(), generator_url: genUrl.value.trim(), generator_model: genModel.value.trim() };
		if (token.value.trim()) body.hf_token = token.value.trim();
		if (genKey.value.trim()) body.generator_key = genKey.value.trim();
		try {
			await api("/settings", { method: "PUT", body });
			close();
			toast("Settings saved");
		} catch (err) {
			toastError(err);
		}
	} },
		h("div", { class: "dialog-head" }, h("div", {}, h("h2", {}, "Settings"))),
		h("div", { class: "dialog-body" },
			field("Hugging Face token", token, { help: "Needed for gated models such as Llama and Gemma. Stored in your workspace, never shown again." }),
			field("llama.cpp folder", llama, { hint: "optional", help: "Downloaded automatically on first export when empty." }),
			field("Example generator URL", genUrl, { hint: "optional", help: "An OpenAI-compatible endpoint (Ollama, llama-server, vLLM, OpenAI) that writes synthetic examples." }),
			field("Generator model", genModel),
			field("Generator API key", genKey, { hint: "optional" }),
			h("p", { class: "faint small" }, "Workspace: ", h("code", {}, S.system ? S.system.workspace : "")),
		),
		h("div", { class: "dialog-foot" },
			button("Cancel", { kind: "ghost", onclick: close }),
			button("Save", { kind: "primary", type: "submit" }),
		),
	));
}
