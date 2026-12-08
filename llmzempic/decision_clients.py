"""Clients that answer a decision export's questions through llama.cpp's llama-server alone: no part of this
app runs beside the model. They read decisions.json, score every option's answer number from the server's
next-token probabilities (all of the number's tokens), and return the answers as the project's output
object with a confidence for each. Anything else raises one named error."""

from .client_types import snake
from .decision_client_csharp import csharp_decision_client
from .decision_client_php import php_decision_client

# The llama.cpp release the clients were run against; older servers may lack what they read.
VERIFIED_LLAMA_CPP = "b12977 (December 2026)"

PYTHON = '''"""Answers the "__NAME__" questions through llama.cpp's llama-server; nothing else needs to run. Start the
server from the export folder:
	__SERVE__
Keep decisions.json (from the export folder) where CONTRACT points, or pass its path.

Returns {"output": the answers as one object, "confidence": 0 to 1 for each answer, "unsure": the answers
less confident than the level that was 90% right on held-out examples}.
Raises ModelReplyError when the server can't give an answer."""

import base64
import json
import math
import urllib.error
import urllib.request
from pathlib import Path

CONTRACT = Path(__file__).resolve().parent.parent / "decisions.json"
# How many of the likeliest next tokens the server lists; the option numbers are among them.
N_PROBS = 200
_loaded = {}


class ModelReplyError(RuntimeError):
	"""The server didn't return a usable answer."""


def _call(url, body=None):
	data = None if body is None else json.dumps(body).encode("utf-8")
	request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
	try:
		with urllib.request.urlopen(request, timeout=120) as response:
			return json.load(response)
	except urllib.error.HTTPError as e:
		raise ModelReplyError(f"llama-server returned HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}") from e
	except (urllib.error.URLError, OSError, ValueError) as e:
		raise ModelReplyError(f"No usable reply from llama-server at {url}: {e}") from e


def _contract(path):
	key = str(path)
	if key not in _loaded:
		contract = json.loads(Path(path).read_text(encoding="utf-8"))
		if not contract.get("prompt_template") or any("tokens" not in q for q in contract["questions"]):
			raise ModelReplyError(f"{path} has no prompt template or answer tokens: export the run again.")
		_loaded[key] = contract
	return _loaded[key]


def _next(host, prompt):
	"""Log-probability, by token id, of the likeliest tokens after the prompt."""
	# cache_prompt is off: with it, reading the same prompt twice can give slightly different numbers.
	reply = _call(host + "/completion", {"prompt": prompt, "n_predict": 1, "n_probs": N_PROBS, "temperature": -1, "cache_prompt": False})
	try:
		listed = {t["id"]: t["logprob"] for t in reply["completion_probabilities"][0]["top_logprobs"]}
	except (KeyError, IndexError, TypeError) as e:
		raise ModelReplyError("llama-server returned no token probabilities; it needs a 2025 or later release.") from e
	if not listed:
		raise ModelReplyError("llama-server returned no token probabilities; it needs a 2025 or later release.")
	return listed


def _probabilities(question, temperature, read):
	"""The probability of each option: its answer number's tokens, each read after the ones before it."""
	seen, scores, complete = {}, [], []
	for ids, texts in zip(question["tokens"], question["token_texts"]):
		total, known = 0.0, True
		for k, token in enumerate(ids):
			prefix = tuple(ids[:k])
			if prefix not in seen:
				seen[prefix] = read(list(prefix), "".join(texts[:k]))
			if token not in seen[prefix]:
				# Not listed: at most as likely as the least likely token that is.
				total += min(seen[prefix].values())
				known = False
				break
			total += seen[prefix][token]
		scores.append(total / temperature)
		complete.append(known)
	top = max(scores)
	if not complete[scores.index(top)]:
		raise ModelReplyError(f"The model's answer to {question['name']!r} wasn't one of the options.")
	weights = [math.exp(s - top) for s in scores]
	return [w / sum(weights) for w in weights]


def _record(result, question, probs):
	best = probs.index(max(probs))
	name = question["name"]
	result["output"][name] = best == 0 if question["type"] == "predicate" else (question.get("choices") or question["levels"])[best]
	result["confidence"][name] = round(probs[best], 4)
	if probs[best] < question.get("auto_min_confidence", 0):
		result["unsure"].append(name)

__MAIN__

if __name__ == "__main__":
	import sys

	print(json.dumps(__FN__(__ARGS__), indent=2, ensure_ascii=False))
'''

PYTHON_TEXT = '''
def __FN__(text, host="http://localhost:8080", contract=CONTRACT):
	contract, host = _contract(contract), host.rstrip("/")
	template = contract["prompt_template"]
	result = {"output": {}, "confidence": {}, "unsure": []}
	for question in contract["questions"]:
		head, _, tail = question["prompt"].partition("{input}")
		prompt = template["before"] + head + text + tail + template["after"]
		# Sent as token ids, so the server adds nothing of its own at the start.
		ids = _call(host + "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
		_record(result, question, _probabilities(question, contract["temperature"], lambda prefix, _: _next(host, ids + prefix)))
	return result
'''

PYTHON_IMAGE = '''
def __FN__(image_path, text="", host="http://localhost:8080", contract=CONTRACT):
	contract, host = _contract(contract), host.rstrip("/")
	template = contract["prompt_template"]
	image = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
	marker = _call(host + "/props").get("media_marker")
	if not marker:
		raise ModelReplyError("llama-server has no image support loaded: start it with --mmproj.")
	result = {"output": {}, "confidence": {}, "unsure": []}
	for question in contract["questions"]:
		head, _, tail = question["prompt"].partition("{input}")
		body = head + text + tail if text.strip() else question["prompt_without_text"]
		prompt = template["before"].replace("{image}", marker) + body + template["after"]
		read = lambda _, written: _next(host, {"prompt_string": prompt + written, "multimodal_data": [image]})
		_record(result, question, _probabilities(question, contract["temperature"], read))
	return result
'''


def server_command(gguf_file, ctx, mmproj_file=None, image_tokens=None):
	images = ""
	if mmproj_file:
		images = f" --mmproj {mmproj_file}" + (f" --image-max-tokens {image_tokens}" if image_tokens else "")
	return f"llama-server -m {gguf_file or 'model.gguf'}{images} --port 8080 -c {ctx}"


def python_decision_client(name, serve, vision=False):
	return (
		PYTHON.replace("__MAIN__", (PYTHON_IMAGE if vision else PYTHON_TEXT).strip("\n"))
		.replace("__ARGS__", "*sys.argv[1:3]" if vision else '" ".join(sys.argv[1:])')
		.replace("__NAME__", name).replace("__SERVE__", serve).replace("__FN__", snake(name))
	)


def standalone_decision_clients(name, schema, serve, vision=False):
	"""{"python", "php", "csharp"}: the standalone clients of a decision export. schema: the questions as the
	project's output schema, for the C# client's typed result."""
	return {
		"python": python_decision_client(name, serve, vision),
		"php": php_decision_client(name, serve, vision),
		"csharp": csharp_decision_client(name, schema, serve, vision),
	}
