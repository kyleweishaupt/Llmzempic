import { uploadFile, uploadImage } from "./api.js";
import { answered, matchRows, sheetAnswer } from "./answer-sheet.js";
import { $, button, callout, h, icon, mount, seg } from "./dom.js";
import { toast } from "./feedback.js";
import { labelText, plural } from "./format.js";
import { jsonBlock } from "./json-view.js";
import { outputForm } from "./output-form.js";
import { addExamples } from "./example-ops.js";
import { blankOutput, labelFields, labelValues } from "./schema-model.js";
import { S, isImageProject, schemaTree } from "./state.js";

const MAX_SIDE = 1280;
const KEEP_TYPES = ["image/jpeg", "image/png", "image/webp"];
const PARALLEL = 3;
const PAGE = 60;
const SHEET_TYPES = ".csv,.tsv,.xlsx";
const SIZE_KEY = "llmz-intake-size";
const SIZES = [["s", "Small"], ["m", "Medium"], ["l", "Large"]];
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const typing = (el) => el && (el.matches("textarea, select") || (el.matches("input") && !["checkbox", "radio"].includes(el.type)));

function savedSize() {
	try {
		const size = localStorage.getItem(SIZE_KEY);
		return SIZES.some(([key]) => key === size) ? size : "m";
	} catch {
		return "m";
	}
}

// Orient (EXIF) and shrink big photos in the browser: uploads stay small and training sees what
// the user sees. Images that are already small and web-friendly are sent untouched.
export async function prepareImage(file) {
	let bitmap;
	try {
		bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
	} catch {
		throw new Error("isn't an image this browser can read");
	}
	const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
	if (scale === 1 && KEEP_TYPES.includes(file.type) && file.size <= 4 * 1024 * 1024) {
		bitmap.close();
		return file;
	}
	const canvas = document.createElement("canvas");
	canvas.width = Math.max(1, Math.round(bitmap.width * scale));
	canvas.height = Math.max(1, Math.round(bitmap.height * scale));
	const ctx = canvas.getContext("2d");
	ctx.fillStyle = "#fff"; // transparent PNGs become white, not black, as JPEG
	ctx.fillRect(0, 0, canvas.width, canvas.height);
	ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
	bitmap.close();
	return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("couldn't be converted"))), "image/jpeg", 0.9));
}

export const sheetFiles = (list) => [...(list || [])].filter((f) => /\.(csv|tsv|xlsx)$/i.test(f.name));
export const imageFiles = (list) => [...(list || [])].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|bmp|avif)$/i.test(f.name));

export async function uploadPrepared(file) {
	return uploadImage(S.pid, await prepareImage(file));
}

// Upload files with a few in flight; onDone(file, name, index) / onFail(file, error) fire per file.
async function uploadAll(files, { onDone, onFail, stopped }) {
	let next = 0;
	const worker = async () => {
		while (next < files.length && !stopped()) {
			const i = next++;
			try {
				onDone(files[i], await uploadPrepared(files[i]), i);
			} catch (e) {
				onFail(files[i], e);
			}
		}
	};
	await Promise.all(Array.from({ length: PARALLEL }, worker));
}

// Every image gets the shared answer unless it has its own: picked on its card, or read from a
// spreadsheet that lists file names with their answers.
export function openIntake(list) {
	const files = imageFiles(list);
	const sheets = sheetFiles(list);
	if (!files.length) {
		toast(sheets.length ? "Choose the images together with the spreadsheet: it gives each of them its answer." : "Those files aren't images.", true);
		return;
	}
	const parsed = schemaTree();
	const labels = parsed.ok ? labelFields(parsed.root) : [];
	// Unlabeled imports would all need fixing one by one, so wait until each required label is set.
	const required = labels.filter((f) => f.required);
	const shared = structuredClone(S.lastLabel) || blankOutput(S.config.schema);
	const own = files.map(() => null); // an image's own answer; null uses the shared one
	const texts = files.map(() => null); // an image's own text, from a spreadsheet
	const answerOf = (i) => own[i] ?? shared;
	const missing = () => files.reduce((n, _, i) => n + (answered(answerOf(i), required) ? 0 : 1), 0);
	let text = "";
	let stop = false;
	let running = false;
	let reading = false; // a spreadsheet is being read; its answers mustn't land mid-upload
	let sheetRows = null; // the images matched by spreadsheets, once one is loaded
	let filter = "all";
	let listed = []; // the images the filter showed when the grid was drawn
	let shown = 0;
	let size = savedSize();

	const dlg = h("dialog", { class: "wide intake" });
	const urls = new Map();
	const urlOf = (i) => urls.get(i) || urls.set(i, URL.createObjectURL(files[i])).get(i);
	const close = () => {
		if (running) return;
		urls.forEach((u) => URL.revokeObjectURL(u));
		dlg.close();
		dlg.remove();
	};
	const textArea = h("textarea", { rows: 2, placeholder: "Usually empty. Use it when the instructions need extra context per image." });
	textArea.addEventListener("input", () => (text = textArea.value));
	const progressSlot = h("div", { class: "intake-progress", hidden: true });
	const sheetSlot = h("div", {});
	const filterSlot = h("div", {});
	const sizeSlot = h("div", {});
	const status = h("span", { class: "muted small grow", role: "status" });
	const grid = h("div", { class: `gallery intake-grid size-${size}` });
	const moreSlot = h("div", {});
	const cards = new Map(); // file index → card, for the cards on screen
	const addBtn = button(`Add ${plural(files.length, "example")}`, { kind: "primary", icon: "plus" });
	const cancelBtn = button("Cancel", { kind: "ghost", onclick: () => { if (running) stop = true; else close(); } });
	const sheetBtn = button("Answers from a spreadsheet…", { icon: "upload", kind: "secondary", size: "sm", title: "A CSV or Excel file with a file name column and one column per answer field", onclick: pickSheet });

	function cardAnswer(i) {
		const value = own[i] ?? structuredClone(shared);
		if (!parsed.ok || !isObj(value)) return own[i] == null ? null : jsonBlock(own[i], "tiny");
		// Picking an answer on a card that uses the shared one makes this copy its own.
		return outputForm(parsed.root, value, () => { own[i] = value; markCard(i); sync(); },
			{ labelsOnly: labels.length > 0, keyPrefix: `intake-${i}` });
	}

	function markCard(i) {
		const el = cards.get(i);
		if (!el) return;
		el.classList.toggle("own", own[i] != null);
		// Cards that use the shared answer aren't flagged: it's answered once, above them.
		el.classList.toggle("bad", own[i] != null && !answered(own[i], required));
		$(".icard-reset", el).hidden = own[i] == null;
	}

	function redrawAnswer(i) {
		const el = cards.get(i);
		if (el) mount($(".icard-answer", el), cardAnswer(i));
		markCard(i);
	}

	function card(i) {
		const el = h("article", { class: "gcard" },
			h("div", { class: "gthumb" },
				h("button", { type: "button", class: "gthumb-open", title: "Enlarge", onclick: () => preview(i) },
					h("img", { src: urlOf(i), alt: files[i].name, loading: "lazy", decoding: "async" }))),
			h("div", { class: "gbody" },
				h("div", { class: "icard-name" },
					h("span", { class: "faint small ellipsis grow", title: files[i].name }, files[i].name),
					button(null, { icon: "x", kind: "ghost", size: "sm", cls: "icard-reset", title: "Use the answer for all images",
						onclick: () => { own[i] = null; redrawAnswer(i); sync(); } })),
				h("div", { class: "icard-answer" }, cardAnswer(i)),
				texts[i] ? h("p", { class: "gtext faint small ellipsis", title: texts[i] }, texts[i]) : null,
			),
		);
		cards.set(i, el);
		markCard(i);
		return el;
	}

	// Cards come in pages: hundreds of full-size photos at once would be slow to decode.
	const FILTERS = {
		all: () => true,
		missing: (i) => !answered(answerOf(i), required),
		unmatched: (i) => sheetRows && !sheetRows.has(i),
	};
	const count = (key) => files.reduce((n, _, i) => n + (FILTERS[key](i) ? 1 : 0), 0);
	function showMore() {
		grid.append(...listed.slice(shown, shown + PAGE).map(card));
		shown = Math.min(listed.length, shown + PAGE);
		const left = listed.length - shown;
		mount(moreSlot, left > 0 ? button(`Show ${Math.min(left, PAGE)} more (${left.toLocaleString()} not shown)`, { kind: "secondary", size: "sm", onclick: showMore }) : null);
	}
	function renderGrid() {
		cards.clear();
		listed = files.map((_, i) => i).filter(FILTERS[filter]);
		shown = 0;
		mount(grid);
		showMore();
	}

	// Thumbnail size, kept for the next time images are added.
	function drawSize() {
		mount(sizeSlot, seg(SIZES, size, (v) => {
			size = v;
			try { localStorage.setItem(SIZE_KEY, v); } catch { /* storage blocked: just this time */ }
			grid.className = `gallery intake-grid size-${size}`;
			drawSize();
		}, { label: "Preview size" }));
	}

	// The whole image, big, beside its answer. ←/→ step through the images the grid lists, and
	// number keys pick the first label and move on, as in the examples' review view.
	function preview(start) {
		let pos = Math.max(0, listed.indexOf(start));
		const touched = new Set(); // images whose answer changed here, redrawn on close
		const quick = labels[0] || null;
		const values = quick ? labelValues(quick).slice(0, 9) : [];
		const view = h("dialog", { class: "review intake-preview", "aria-label": "Image preview", tabindex: -1 });
		const answerHead = h("div", { class: "spread" });
		const keepFocus = () => { if (view.open && !view.contains(document.activeElement)) view.focus(); };
		const go = (delta) => {
			const next = Math.min(listed.length - 1, Math.max(0, pos + delta));
			if (next !== pos) { pos = next; render(); }
		};

		function drawHead(i) {
			mount(answerHead,
				h("span", { class: "field-label" }, "Answer", h("span", { class: "faint" }, own[i] == null ? "same as all images" : "this image's own")),
				own[i] == null ? null : button("Use the answer for all images", { kind: "ghost", size: "sm",
					onclick: () => { own[i] = null; touched.add(i); sync(); render(); } }));
		}

		function pick(v) {
			const i = listed[pos];
			const value = own[i] ?? structuredClone(shared);
			if (!isObj(value)) return;
			value[quick.name] = v;
			own[i] = value;
			touched.add(i);
			sync();
			if (pos < listed.length - 1) go(1);
			else render();
		}

		function render() {
			const i = listed[pos];
			const value = own[i] ?? structuredClone(shared);
			drawHead(i);
			mount(view,
				h("div", { class: "review-media" },
					h("img", { src: urlOf(i), alt: files[i].name }),
					h("button", { type: "button", class: "review-nav prev", "aria-label": "Previous image", disabled: pos === 0, onclick: () => go(-1) }, icon("chevron-left")),
					h("button", { type: "button", class: "review-nav next", "aria-label": "Next image", disabled: pos >= listed.length - 1, onclick: () => go(1) }, icon("chevron-right")),
				),
				h("div", { class: "review-side" },
					h("div", { class: "spread" },
						h("span", { class: "muted num" }, `${(pos + 1).toLocaleString()} of ${listed.length.toLocaleString()}`),
						button(null, { icon: "x", kind: "ghost", title: "Close", onclick: () => view.close() }),
					),
					h("p", { class: "intake-preview-name ellipsis", title: files[i].name }, files[i].name),
					h("div", { class: "field" }, answerHead,
						parsed.ok && isObj(value)
							? outputForm(parsed.root, value, () => { own[i] = value; touched.add(i); drawHead(i); sync(); queueMicrotask(keepFocus); }, { keyPrefix: `intake-view-${i}` })
							: own[i] == null ? h("p", { class: "faint" }, "Set it after adding the images.") : jsonBlock(own[i])),
					texts[i] ? h("p", { class: "muted small" }, texts[i]) : null,
					h("div", { class: "grow" }),
					h("dl", { class: "review-keys small" },
						values.length ? [
							h("dt", {}, values.map((v, n) => h("kbd", { title: labelText(v) }, String(n + 1)))),
							h("dd", {}, `${values.map(labelText).join(" / ")}, then next`),
						] : null,
						h("dt", {}, h("kbd", {}, "←"), h("kbd", {}, "→")), h("dd", {}, "Previous / next"),
						h("dt", {}, h("kbd", {}, "Esc")), h("dd", {}, "Back to all images"),
					),
				),
			);
			keepFocus();
		}

		// On the document, not the dialog: redrawing drops focus from a clicked button to <body>.
		const onKey = (e) => {
			if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
			const v = /^[1-9]$/.test(e.key) ? values[Number(e.key) - 1] : undefined;
			if (e.key === "ArrowLeft") { e.preventDefault(); go(-1); }
			else if (e.key === "ArrowRight") { e.preventDefault(); go(1); }
			else if (v !== undefined) { e.preventDefault(); pick(v); }
		};
		document.addEventListener("keydown", onKey);
		view.addEventListener("close", () => {
			document.removeEventListener("keydown", onKey);
			view.remove();
			for (const i of touched) redrawAnswer(i);
			sync();
			const el = cards.get(listed[pos]);
			if (el) el.scrollIntoView({ block: "nearest" });
		});
		render();
		document.body.append(view);
		view.showModal();
		view.focus();
	}

	function sync() {
		const n = missing();
		const unmatched = count("unmatched");
		const owned = own.filter((a) => a != null).length;
		addBtn.disabled = running || reading || n > 0;
		status.textContent = [
			owned ? `${owned.toLocaleString()} with their own answer` : "",
			n ? `${plural(n, "image")} still ${n === 1 ? "needs" : "need"} an answer` : "",
		].filter(Boolean).join(" · ");
		const options = [
			["all", `All ${files.length.toLocaleString()}`],
			required.length && (n || filter === "missing") ? ["missing", `Need an answer (${n.toLocaleString()})`] : null,
			unmatched || filter === "unmatched" ? ["unmatched", `Not in the spreadsheet (${unmatched.toLocaleString()})`] : null,
		].filter(Boolean);
		mount(filterSlot, options.length > 1 ? seg(options, filter, (v) => { filter = v; renderGrid(); sync(); }, { label: "Show" }) : null);
	}

	function pickSheet() {
		const input = h("input", { type: "file", accept: SHEET_TYPES });
		input.addEventListener("change", () => { if (input.files[0]) loadSheet(input.files[0]); });
		input.click();
	}

	async function loadSheet(file) {
		sheetBtn.disabled = true;
		reading = true;
		sync();
		mount(sheetSlot, h("p", { class: "row muted small" }, h("span", { class: "spinner" }), `Reading ${file.name}…`));
		try {
			const res = await uploadFile(`/projects/${S.pid}/answer-sheet?${new URLSearchParams({ filename: file.name })}`, file);
			const blank = blankOutput(S.config.schema);
			const { matches, unused } = matchRows(files, res.rows);
			sheetRows ??= new Set();
			for (const [i, row] of matches) {
				own[i] = sheetAnswer(row.output, blank);
				texts[i] = row.input || null;
				sheetRows.add(i);
			}
			mount(sheetSlot, sheetNote(file.name, matches.size, unused, res));
			filter = "all";
			renderGrid();
			sync();
		} catch (e) {
			mount(sheetSlot, callout("bad", "alert-circle", h("b", {}, `${file.name} couldn't be read: `), e.message));
		} finally {
			reading = false;
			sheetBtn.disabled = running;
			sync();
		}
	}

	function sheetNote(name, matched, unused, res) {
		const rest = files.length - matched;
		const clean = !rest && !unused.length && !res.warning_count;
		return callout(clean ? "info" : "warn", clean ? "check-circle" : "alert",
			h("b", {}, !matched ? `None of the rows in ${name} name the images you chose.`
				: rest ? `${name} has answers for ${matched.toLocaleString()} of ${plural(files.length, "image")}.`
				: `${name} has an answer for every image.`),
			matched && rest ? ` The other ${rest.toLocaleString()} use the answer for all images (show them with "Not in the spreadsheet").` : null,
			!matched ? " Its file name column has to match the image file names." : null,
			unused.length ? h("p", { class: "small" }, `${plural(unused.length, "row")} ${unused.length === 1 ? "names a file" : "name files"} you didn't choose: `,
				unused.slice(0, 5).map((r) => r.file).join(", "), unused.length > 5 ? "…" : "") : null,
			res.warning_count ? h("ul", { class: "small" }, res.warnings.slice(0, 6).map((w) => h("li", {}, w))) : null,
			res.warning_count > 6 ? h("p", { class: "small" }, `…and ${(res.warning_count - 6).toLocaleString()} more.`) : null,
		);
	}

	const body = h("div", { class: "dialog-body" },
		h("div", { class: "field" },
			h("div", { class: "spread" }, h("span", { class: "field-label" }, "Answer for all images"), sheetBtn),
			parsed.ok ? outputForm(parsed.root, shared, () => { for (const i of cards.keys()) if (own[i] == null) redrawAnswer(i); sync(); }, { keyPrefix: "intake" })
				: h("p", { class: "faint" }, "Set answers per image after adding them, or load them from a spreadsheet."),
		),
		sheetSlot,
		h("details", { class: "intake-text" }, h("summary", {}, "Same text for every image (optional)"), textArea),
		h("div", { class: "stack" },
			h("div", { class: "spread" },
				h("span", { class: "field-label" }, parsed.ok ? "Images · pick a different answer on any that need one, or open one to see it larger" : "Images"),
				h("div", { class: "row" }, filterSlot, sizeSlot)),
			grid,
			moreSlot,
		),
		progressSlot,
	);

	addBtn.addEventListener("click", async () => {
		running = true;
		addBtn.disabled = true;
		sheetBtn.disabled = true;
		body.inert = true;
		cancelBtn.textContent = "Stop";
		progressSlot.hidden = false;
		S.lastLabel = structuredClone(shared);
		const known = new Set();
		const failures = [];
		let done = 0, added = 0, skipped = 0;
		let pending = [];
		const flush = async () => {
			const rows = pending;
			pending = [];
			if (!rows.length) return;
			try {
				added += (await addExamples(rows)).length;
			} catch (e) {
				failures.push(`${plural(rows.length, "example")} couldn't be saved: ${e.message}`);
			}
		};
		const bar = h("span", { style: { width: "0%" } });
		const label = h("span", { class: "muted small" });
		mount(progressSlot, h("div", { class: "progress" }, bar), label);
		const tick = () => {
			bar.style.width = `${(100 * done) / files.length}%`;
			label.textContent = `Uploaded ${done} of ${files.length}` + (failures.length ? `, ${failures.length} failed` : "");
		};
		tick();
		await uploadAll(files, {
			stopped: () => stop,
			onDone: (file, name, i) => {
				done++;
				if (known.has(name)) skipped++;
				else {
					known.add(name);
					pending.push({ input: texts[i] ?? text, image: name, output: structuredClone(answerOf(i)) });
					if (pending.length >= 50) flush();
				}
				tick();
			},
			onFail: (file, e) => {
				done++;
				failures.push(`${file.name}: ${e.message}`);
				tick();
			},
		});
		await flush();
		running = false;
		S.query = { filter: "all", search: "", label: null, offset: 0 };
		document.dispatchEvent(new CustomEvent("examples-changed"));
		const summary = [`Added ${plural(added, "example")}.`];
		if (skipped) summary.push(`${plural(skipped, "copy", "copies")} of the same image were added once.`);
		if (stop) summary.push("Stopped before the rest were uploaded.");
		if (!failures.length) {
			close();
			toast(summary.join(" "));
			return;
		}
		cancelBtn.textContent = "Close";
		mount(progressSlot, callout("warn", "alert", h("b", {}, summary.join(" ")), ` ${plural(failures.length, "file")} couldn't be added:`,
			h("ul", {}, failures.slice(0, 12).map((f) => h("li", {}, f))), failures.length > 12 ? `…and ${failures.length - 12} more.` : null));
	});

	mount(dlg,
		h("div", { class: "dialog-head" },
			h("div", {}, h("h2", {}, `Add ${plural(files.length, "image")}`),
				h("p", {}, "Each image becomes an example. Set the answer most of them share, pick a different one on any image that differs, or load a spreadsheet of file names and answers. You can change any of them later.")),
			button(null, { icon: "x", kind: "ghost", title: "Close", onclick: () => cancelBtn.click() }),
		),
		body,
		h("div", { class: "dialog-foot" }, status, cancelBtn, addBtn),
	);
	dlg.addEventListener("cancel", (e) => { e.preventDefault(); cancelBtn.click(); });
	renderGrid();
	drawSize();
	sync();
	document.body.append(dlg);
	dlg.showModal();
	if (sheets.length) loadSheet(sheets[0]);
}

// sheets: also accept a spreadsheet of answers chosen along with the images.
export function pickImages(onFiles = openIntake, { sheets = false } = {}) {
	const input = h("input", { type: "file", accept: sheets ? `image/*,${SHEET_TYPES}` : "image/*", multiple: true });
	input.addEventListener("change", () => onFiles([...input.files]));
	input.click();
}

// Drag images anywhere onto the Examples tab, or paste them, to add them.
let overlay = null;
let depth = 0;
const active = () => S.pid && S.tab === "examples" && isImageProject() && !$("dialog[open]");
const hasFiles = (e) => [...(e.dataTransfer ? e.dataTransfer.types : [])].includes("Files");

document.addEventListener("dragenter", (e) => {
	if (!active() || !hasFiles(e)) return;
	depth++;
	if (!overlay) {
		overlay = h("div", { class: "drop-overlay" }, h("div", {}, icon("upload"), "Drop images to add them as examples"));
		document.body.append(overlay);
	}
});
// Files dropped outside a drop zone would otherwise make the browser navigate away to them.
document.addEventListener("dragover", (e) => { if (hasFiles(e)) e.preventDefault(); });
document.addEventListener("dragleave", () => {
	if (!overlay) return;
	if (--depth <= 0) { overlay.remove(); overlay = null; depth = 0; }
});
document.addEventListener("drop", (e) => {
	if (overlay) { overlay.remove(); overlay = null; depth = 0; }
	if (!hasFiles(e)) return;
	e.preventDefault();
	if (active()) openIntake([...e.dataTransfer.files]);
});
document.addEventListener("paste", (e) => {
	if (!active() || e.target.closest("input, textarea")) return;
	const files = imageFiles([...e.clipboardData.files]);
	if (!files.length) return;
	e.preventDefault();
	openIntake(files);
});
