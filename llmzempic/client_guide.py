"""What the Export page tells a developer about using a run from their code: the command that serves the
model, the clients, the shape of an answer and the error a client raises."""

from . import decisions
from .client_types import pascal
from .decision_clients import server_command, standalone_decision_clients
from .decision_snippets import curl_snippet
from .fileio import read_json
from .refs import export_contract
from .runs import model_name
from .snippets import all_snippets, llama_server_command


def client_guide(run_dir):
	spec = read_json(run_dir / "run.json", {})
	options = read_json(run_dir / "export" / "options.json", {}) or {}
	exported = read_json(run_dir / "export" / "status.json", {}) or {}
	manifest = read_json(run_dir / "export" / "llmzempic.json", {}) or {}
	name = options.get("ollama_name") or model_name(spec)
	is_image = spec.get("input_kind") == "image"
	ctx, image_tokens = manifest.get("context_size", 4096), manifest.get("image_max_tokens")
	guide = {
		"name": name,
		"datasets": {},
		"errors": {"python": "ModelReplyError", "php": "ModelReplyException", "csharp": f"{pascal(name)}Client.ReplyException"},
	}
	if decisions.is_decision_spec(spec):
		schema = decisions.questions_schema(spec["questions"])
		serve = server_command(exported.get("gguf"), ctx, exported.get("mmproj"), image_tokens)
		snippets = standalone_decision_clients(name, schema, serve, is_image)
		snippets["curl"] = curl_snippet(name, spec["questions"], str(run_dir))
		contract = read_json(run_dir / "export" / "decisions.json", None)
		if contract and not (contract.get("prompt_template") and all("tokens" in q for q in contract["questions"])):
			guide["note"] = "This export has no llama-server clients: the model's prompt template couldn't be read. Use the Decisions API tab."
		return {**guide, "snippets": snippets, "serve": serve, "schema": schema, "confidence": True}
	schema, refs = export_contract(spec["schema"], spec.get("datasets"))
	max_tokens = ((read_json(run_dir / "status.json", {}) or {}).get("metrics") or {}).get("max_answer_tokens")
	return {
		**guide,
		"datasets": refs,
		"snippets": all_snippets(name, schema, spec["system_prompt"], exported.get("gguf"), ctx, is_image, exported.get("mmproj"), image_tokens, refs, max_tokens),
		"serve": llama_server_command(exported.get("gguf"), ctx, exported.get("mmproj") if is_image else None, image_tokens, bool(refs)),
		"schema": schema,
		"confidence": False,
	}
