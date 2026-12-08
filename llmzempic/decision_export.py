"""The files a decision run exports besides the model file: decisions.json, the clients and the README."""

import json
import shutil
import time

from . import decisions, vision
from .client_types import pascal, snake
from .decision_clients import VERIFIED_LLAMA_CPP, server_command, standalone_decision_clients
from .decision_contract import decision_contract
from .decision_snippets import all_decision_snippets, request_body, vllm_client
from .fileio import write_json, write_text


def decision_readme(spec, name, gguf_file, metrics, contract, mmproj_file=None, serve=None):
	"""serve: the llama-server command when the export has standalone clients, else None."""
	report = (metrics or {}).get("decisions") or {}
	lines = [
		f"# {name}: decision model",
		"",
		f"Fine-tuned by Llmzempic from `{spec['base_model']}` to answer these questions, each with a confidence:",
		"",
	]
	for q in spec["questions"]:
		options = "yes / no" if q["type"] == "predicate" else ", ".join(q["options"])
		lines.append(f"- `{q['name']}` ({q['type']}): {options}")
	if report:
		lines += ["", f"Held-out accuracy {report['accuracy']:.0%}, expected calibration error {report['after_calibration']['ece']:.3f} "
			f"(temperature {report['temperature']})."]
	sample = json.dumps({q["name"]: decisions.predicted_value(q, [1.0] + [0.0] * (len(q["options"]) - 1)) for q in spec["questions"]}, ensure_ascii=False)
	if serve:
		lines += [
			"",
			"## Use it from your code",
			"",
			"Nothing from Llmzempic needs to run. Start llama.cpp's server from this folder:",
			"",
			"```",
			serve,
			"```",
			"",
			f"Then call a client from `integration/`: `client.php`, `{pascal(name)}Client.cs` or `{snake(name)}_client.py`. They read",
			"`decisions.json`, so keep it with them. Each returns:",
			"",
			f"- the answers as one object, such as `{sample}`;",
			"- a confidence from 0 to 1 for each answer;",
			"- the names of the answers less confident than the level that was 90% right on held-out examples.",
			"",
			f"When the server can't give an answer they raise `ModelReplyError` (PHP: `ModelReplyException`, C#: `{pascal(name)}Client.ReplyException`).",
			"",
			f"Checked with llama.cpp release {VERIFIED_LLAMA_CPP}. A server too old to return token probabilities from `/completion`",
			"makes the clients raise that error.",
			"",
			"### How the clients read the model",
			"",
			f"`{gguf_file}`{f' (with `{mmproj_file}`)' if mmproj_file else ''} answers each question's prompt with the number of the",
			"best option. `decisions.json` has the chat template around the user prompt (and the `answer_prefix` it puts before an",
			"answer), one user prompt per question, the option numbers and their tokens. The clients read the probability of every",
			"number's tokens after the prompt (`n_probs`), divide the log-probabilities by `temperature` and normalize over the options.",
		]
	else:
		lines += [
			"",
			"## Use it from your code",
			"",
			"This model's prompt template couldn't be read, so no llama-server clients were written. Use the Decisions API below."
			if gguf_file else "Export this run with a model file (GGUF) to get clients that need only llama.cpp's server.",
		]
	lines += [
		"",
		"## Decisions API (optional)",
		"",
		"Llmzempic can also serve this folder itself (the LoRA adapter in `adapter/` on the base model), with A/B routes,",
		"refusals below a confidence and a decision log:",
		"",
		"```",
		'llmzempic serve --run "<this folder>"',
		"curl http://localhost:7871/v1/decisions -H \"Content-Type: application/json\" -d @integration/decisions-request.json",
		"```",
		"",
		"Leave `questions` out to ask all of them, or name one and leave out the rest of its definition.",
		'`"min_confidence": "auto"` refuses answers below each question\'s threshold for 90% held-out accuracy',
		f"(`target_accuracy` sets another). Its clients are `integration/decisions.php`, `{pascal(name)}Decisions.cs` and",
		f"`{snake(name)}_decisions.py`.",
	]
	if contract.get("prompt_template") and contract.get("input_kind") != "image":
		lines += [
			"",
			"## vLLM",
			"",
			f"`integration/{snake(name)}_vllm.py` reads the same probabilities from a vLLM server (exact: it scores each option",
			"number as part of the prompt with `echo` and `logprobs`). Serve the merged model (export with \"keep merged\"),",
			"or the base model with this adapter:",
			"",
			"```",
			f"vllm serve {spec['base_model']} --enable-lora --lora-modules {name}=adapter",
			"```",
		]
	return "\n".join(lines) + "\n"


def write_decision_files(export_dir, spec, name, gguf_file, ctx, metrics, mmproj_file=None, image_tokens=None, template=None, curves=None, tokens=None):
	"""decisions.json (the questions, prompts, answer tokens and calibration), the clients and the README."""
	integration = export_dir / "integration"
	integration.mkdir(parents=True, exist_ok=True)
	questions = spec["questions"]
	is_image = vision.is_vision(spec)
	contract = decision_contract(spec, name, metrics, template, curves, tokens)
	write_json(export_dir / "decisions.json", contract)
	serve = None
	if gguf_file and template and tokens:
		serve = server_command(gguf_file, ctx, mmproj_file, image_tokens)
		clients = standalone_decision_clients(name, decisions.questions_schema(questions), serve, is_image)
		write_text(integration / "client.php", clients["php"])
		write_text(integration / f"{snake(name)}_client.py", clients["python"])
		write_text(integration / f"{pascal(name)}Client.cs", clients["csharp"])
	served = all_decision_snippets(name, questions)
	write_text(integration / f"{snake(name)}_decisions.py", served["python"])
	write_text(integration / "decisions.php", served["php"])
	write_text(integration / f"{pascal(name)}Decisions.cs", served["csharp"])
	write_text(integration / "decisions-request.json", json.dumps(request_body(name, questions), indent=2, ensure_ascii=False))
	if template and not is_image:
		write_text(integration / f"{snake(name)}_vllm.py", vllm_client(contract))
	write_text(export_dir / "README.md", decision_readme(spec, name, gguf_file, metrics, contract, mmproj_file, serve))
	write_json(export_dir / "llmzempic.json", {
		"name": name,
		"project": spec["project_name"],
		"base_model": spec["base_model"],
		"input_kind": spec.get("input_kind", "text"),
		"answer_mode": "decisions",
		"gguf": gguf_file,
		"mmproj": mmproj_file,
		"image_max_tokens": image_tokens,
		"context_size": ctx,
		"adapter": "adapter",
		"decisions": "decisions.json",
		"metrics": metrics,
		"exported": time.time(),
	})


def copy_decision_model(run_dir, export_dir):
	"""The LoRA adapter (a few MB) and calibration, for `llmzempic serve` and re-exports elsewhere."""
	shutil.rmtree(export_dir / "adapter", ignore_errors=True)
	shutil.copytree(run_dir / "adapter", export_dir / "adapter")
	if (run_dir / "calibration.json").exists():
		shutil.copyfile(run_dir / "calibration.json", export_dir / "calibration.json")
