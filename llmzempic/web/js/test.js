import { $, button, emptyState, field, h, mount } from "./dom.js";
import { evaluationView, metricTiles } from "./evaluation.js";
import { toastError } from "./feedback.js";
import { selectRun } from "./project.js";
import { runSelect } from "./run-view.js";
import { S, app } from "./state.js";
import { tryPanel } from "./try.js";

// A completed run's scores on the examples it never saw, and a place to try it on new input.
export function renderTest() {
	const pane = $("#tab-test");
	const completed = S.runs.filter((r) => r.status.state === "completed");
	if (!completed.length) {
		mount(pane, emptyState("flask", "Nothing to test yet", "Train a model first. Its scores and a place to try it appear here.",
			button("Go to training", { kind: "secondary", onclick: () => app.showTab("train") })));
		return;
	}
	if (!S.run || !completed.some((r) => r.id === S.runId)) {
		selectRun(completed[0].id).then(renderTest, toastError);
		return;
	}
	const run = S.run;
	mount(pane, h("div", { class: "stack-lg" },
		completed.length > 1 ? field("Run", runSelect(renderTest)) : null,
		run.evaluation ? evaluationView(run.evaluation) : run.metrics ? metricTiles(run.metrics) : null,
		tryPanel(run),
		h("div", { class: "export-cta" },
			h("div", {}, h("b", {}, "Happy with the results?"), h("p", { class: "muted small" }, "Export the model file and client code for your apps.")),
			button("Export this model", { icon: "box", kind: "primary", onclick: () => app.showTab("export") })),
	));
}
