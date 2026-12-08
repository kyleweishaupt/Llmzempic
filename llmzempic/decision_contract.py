"""decisions.json: everything a client needs to ask a decision model's questions and read its answers
without this app: the questions, the exact prompt around the input, the answer numbers and their tokens,
calibration and thresholds."""

from . import decisions, vision

FORMAT = "llmzempic-decisions/1"
# Where the image goes in an image run's prompt: clients put their server's own image placeholder there.
IMAGE_SLOT = "{image}"
_USER, _ANSWER = "␟USER␟", "␟ANSWER␟"


def _shared_length(a, b):
	length = 0
	while length < min(len(a), len(b)) and a[length] == b[length]:
		length += 1
	return length


def _renderers(adapter_dir, spec):
	"""(render(text, answer=None), render_without_image or None, completion, tokenizer) from the tokenizer or
	processor saved with the adapter, so prompts and answer tokens are the ones training saw."""
	from .decision_engine import text_completion, vision_completion

	system = spec["system_prompt"]
	if vision.is_vision(spec):
		processor = vision.load_processor(adapter_dir)

		def plain(text):
			messages = [m for m in vision.build_messages(system, text) if m["role"] != "user"]
			messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
			return vision.render(processor, messages, True)

		render = lambda text, answer=None: vision.render(processor, vision.build_messages(system, text, answer), answer is None)
		return render, plain, vision_completion(processor, system), processor.tokenizer
	from transformers import AutoTokenizer

	from .prompts import FALLBACK_CHAT_TEMPLATE, build_messages, render_chat

	tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
	if not getattr(tokenizer, "chat_template", None):
		tokenizer.chat_template = FALLBACK_CHAT_TEMPLATE
	render = lambda text, answer=None: render_chat(tokenizer, build_messages(system, text, answer), answer is None)
	return render, None, text_completion(tokenizer, system), tokenizer


def client_parts(adapter_dir, spec):
	"""(prompt template, {question name: {"ids", "texts"}}) for clients that send raw prompts. The template
	is the chat template around the user prompt, as text before and after it, plus what it writes between
	the prompt and the answer (a space for Mistral-style templates): training learned the number after it.
	(None, None) when the template can't be split that way."""
	from .decision_engine import answer_paths

	if not (adapter_dir / "tokenizer_config.json").exists():
		return None, None
	render, plain, completion, tokenizer = _renderers(adapter_dir, spec)
	prompt = render(_USER)
	before, _, after = prompt.partition(_USER)
	full = render(_USER, _ANSWER)
	lead = full[len(prompt):full.index(_ANSWER)] if full.startswith(prompt) and _ANSWER in full else ""
	if not (after or before):
		return None, None
	if plain:
		# The image's placeholder is whatever the prompt holds where a text-only prompt has nothing.
		shared = _shared_length(before, plain(_USER))
		if shared == len(before):
			return None, None
		before = before[:shared] + IMAGE_SLOT
	tokens = {}
	for question in spec["questions"]:
		paths = answer_paths(completion, len(question["options"]))
		tokens[question["name"]] = {"ids": paths, "texts": [[tokenizer.decode([t]) for t in path] for path in paths]}
	return {"before": before, "after": after, "answer_prefix": lead}, tokens


def decision_contract(spec, name, metrics, template=None, curves=None, tokens=None):
	report = (metrics or {}).get("decisions") or {}
	curves = curves or {}
	is_image = vision.is_vision(spec)
	questions = []
	for q in spec["questions"]:
		item = decisions.api_question(q)
		item["prompt"] = decisions.user_prompt("{input}", q, image=is_image)
		if is_image:
			item["prompt_without_text"] = decisions.user_prompt("", q, image=True)
		item["numbers"] = decisions.option_ids(len(q["options"]))
		if tokens and q["name"] in tokens:
			# Each number's tokens after the prompt (the answer prefix included), and their text.
			item["tokens"] = tokens[q["name"]]["ids"]
			item["token_texts"] = tokens[q["name"]]["texts"]
		if curves.get(q["name"]):
			item["auto_min_confidence"] = decisions.auto_threshold(curves[q["name"]], decisions.DEFAULT_TARGET)
		questions.append(item)
	return {
		"format": FORMAT,
		"name": name,
		"base_model": spec["base_model"],
		"input_kind": spec.get("input_kind", "text"),
		"instructions": spec.get("instructions", ""),
		"system_prompt": spec["system_prompt"],
		"prompt_template": template,
		"questions": questions,
		"answer": "The number of one option, as listed in the prompt (numbers are zero-padded to one width).",
		"temperature": report.get("temperature", 1.0),
		"curves": curves,
	}
