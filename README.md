# Llmzempic

Turn an open-source LLM into a small, specialized model that answers with **structured JSON your
applications can use for logic**: a PHP site that classifies text, a C# desktop app that analyzes
files and gets a reliable report back, or an image check ("does this photo contain a hot dog?").

You describe the task, design the output in a visual editor (it's a JSON Schema underneath), add
examples (text or images) and train. Llmzempic fine-tunes with LoRA/QLoRA on your GPU, scores the result on held-out examples,
and exports a GGUF model plus ready-to-paste PHP, C# and Python clients that run it without Llmzempic.

Runs on **Windows and Linux** (Python 3.10+). The UI is a local web page; nothing leaves your
machine except model downloads from Hugging Face.

## Quick start

| | Windows | Linux |
|---|---|---|
| Install | `setup.cmd` | `./setup.sh` |
| Run | `start.cmd` | `./start.sh` |

Setup creates `.venv`, installs PyTorch and torchvision (when `nvidia-smi` is found, the newest
CUDA build the GPU and driver can run, otherwise the CPU build) and the training libraries. The UI opens at <http://localhost:7870>. Projects are
stored in `~/Llmzempic` (`%USERPROFILE%\Llmzempic` on Windows); change it with `--workspace` or
the `LLMZEMPIC_HOME` environment variable.

Options for setup: `TORCH_INDEX_URL` picks another PyTorch build (for example ROCm on AMD
GPUs), `WITH_UNSLOTH=1` also installs [Unsloth](https://github.com/unslothai/unsloth) for faster,
leaner training on NVIDIA GPUs. Install by hand with `pip install torch` (from the right index)
then `pip install -e .[train,cuda]`.

## Workflow

A new project starts with one question, what the model should do: **Decide** (choose from options
you list or answer yes or no, each answer with a confidence: a [decision model](#decision-models)) or
**Extract** (fill in fields you design, as JSON). Each has its own starting points, and the project
menu's **Change input or answer type…** switches later.

1. **Task** - write instructions ("Classify the support ticket…") and design the answer: the questions
	of a decision model, or the fields of an extraction model. The visual editor covers text, numbers,
	yes/no, one or several of a list of options, values from a [data set](#data-sets), lists (with
	at least / at most counts) and nested groups, with a live preview of the answer; switch to the raw
	JSON Schema for anything else. Start from a template (classification,
	tagging, field extraction, file analysis, sentiment, image yes/no, image classification) or infer
	the schema from your examples.
2. **Examples** - each answer is edited with a form generated from the schema (or as JSON).
	Text examples are added by hand, loaded from a file, or imported:
	- JSONL: `{"input": "...", "output": {...}}` per line (also `prompt`/`completion`, or OpenAI
		`{"messages": [...]}` records)
	- JSON array of the same objects
	- CSV/TSV or Excel (.xlsx, first sheet): an `input` (or `text`) column plus either an `output`
		JSON column or one column per output field, typed using the schema (`yes`/`no`, `true`/`false`
		or `1`/`0` for yes/no fields). With a single-field answer, an `answer` column fills that field.

	Image projects: drop, paste or choose a batch of images and give the whole batch its answer, then
	pick a different answer on any image in the batch that needs one (set the batch to "no", then click
	"yes" on the hot dogs). Thumbnails come in small, medium or large, and clicking one opens it full
	size beside its answer, where `1`-`9` set the first yes/no or option field and move on and
	`←`/`→` browse. Or give each file its answer with a spreadsheet: **Answers from a
	spreadsheet…** in the same dialog (or drop the sheet along with the images, or choose both with
	**Add images with a spreadsheet of answers…** under Import / export) reads a CSV, TSV or
	.xlsx file with an `image` (or `file`, `filename`) column and one column per answer field, such as
	`file,hot_dog` / `IMG_0412.jpg,yes`. Rows match images by file name, in any case and ignoring
	folders; the dialog says which images the sheet missed and which rows name no chosen image, and
	blank or unrecognized answers are left for you to set. Big photos are rotated per their EXIF data
	and shrunk to 1280 px in the browser before upload; identical images are stored once. The gallery
	has answer buttons on every card, Shift-click range selection to set an answer for or delete many
	at once (with undo), and a full-size review view for fast labeling: `1`-`9` set the first yes/no
	or option field and move on, `←`/`→` browse, `Del` deletes.

	Every output is validated against the schema (and its data sets) in the background; training
	won't start until the check finishes and they all match.
	20 examples is a minimum, 100-500 covering every label and edge case is better. The tab counts
	examples per label (enum, boolean and tag fields) and flags labels with no examples and inputs
	that appear more than once, especially copies with different outputs.
3. **Train** - one button. The card names the base model the project starts with, one that fits this
	machine; **Change** lists them all (text models for text projects, vision models such as SmolVLM and
	Qwen3-VL for image projects) with whether each fits your GPU and a slider that hides models needing
	more memory than you set. Bigger is smarter but slower to train and run; any Hugging Face model id
	or local folder works too. Presets (Quick / Balanced / Thorough) or **Advanced…** set how hard to
	train. Live loss chart and log.
4. **Test** - when training ends the model is scored on held-out examples: valid JSON, matches schema, and
	exact match, with per-example predictions. Held-out examples are picked in proportion for each
	value of the first enum or boolean field, and copies of an input stay on the same side. Enum,
	boolean and tag fields also get a per-label breakdown (how often each value is recognized,
	precision) and the most common mix-ups; data set fields get exact, first value, precision, recall,
	F1 and not-in-the-set rates, plus a per-value table that opens the matching examples. **Try it** runs a finished model on your own input or
	image; "Add as example" turns the answer into a new example to correct, so mistakes feed the next
	run.
5. **Export** - creates a GGUF model (Q8_0 by default), an Ollama `Modelfile`, the schema, the
	exact system prompt, a manifest, and client code. Image models also get their image encoder as
	`mmproj-<name>-f16.gguf`. Optionally registers the model with Ollama.

## Decision models

Many apps don't need generated text, just a fast typed decision: route a ticket, rate its urgency, flag
a policy violation, check a photo. Choose **Decide** when you make the project and every top-level
output field becomes a question, phrased by the field's description:

- an option list is a **choice** (up to 255 options), or an **ordered score** (a rubric of 2-10 levels;
	its score is the expected level, for example 2.7 on a 1-4 scale);
- a yes/no field is a **predicate**: the probability that it's true.

Examples only need answers to the questions. A number field such as a 0-100 score can't be a question,
and isn't needed: every answer comes back with its confidence. The Task tab asks you to remove it before
training, and examples without one aren't flagged.

Each question is asked on its own: the prompt numbers the options and the model answers with one number,
written exactly where the chat template puts the assistant's answer. The probability of every option is
read from the logits, so nothing is generated and a decision costs input tokens only. Numbers scale to
hundreds of options (zero-padded, scored over all of their tokens), where letters run out. Every question's
prompt starts with the system prompt and the input, so that shared prefix is read once and its key/value
cache reused for each question (text models): the input costs one forward pass however many questions
are asked. Text, JSON, chat messages and images (vision models: SmolVLM, Qwen3-VL) all work as input.

- **Training** makes one sequence per example and question, reshuffling choice options each time (and
	sometimes showing only some of them) so the model reads the list instead of memorizing positions. The
	*listwise* loss (default) adds a cross-entropy over each question's options, factorized over the tokens of
	the option numbers, to the usual token loss. A KL anchor (*KL anchor weight*, 0.1 by default, 0 turns it
	off) keeps the model's next-token predictions on the prompt close to the base model's, so learning to
	decide costs little general ability. Unsloth isn't used for decision models.
- **Scoring** reports accuracy per question, calibration (expected calibration error, Brier score), latency
	and the output tokens a generated JSON answer would have cost, next to the base model reading the same
	prompts without fine-tuning (the training-free baseline). *Compare with generated JSON* also scores the
	base model writing JSON answers, the usual approach. With 50 or more held-out answers a temperature is
	fitted to calibrate the probabilities (cross-fitted for the scores shown) and applied whenever the run
	answers. Each question also gets an **auto threshold**: the confidence above which its answers were 90%
	right. Training warns when held-out inputs nearly repeat training inputs (word-pair similarity of 80% or
	more), since those make scores look better than the model is. **Try it** shows every option's probability.
- **From your code**: an exported decision model needs only llama.cpp's `llama-server` and the client in the
	export's `integration/` folder; see [Using the model from your code](#using-the-model-from-your-code).
- **Serving with Llmzempic** (optional): `llmzempic serve --run <run or export folder>` keeps the model loaded and answers
	`POST http://localhost:7871/v1/decisions`; `--model <base model>` serves any base model training-free.
	Every response also carries the answers as one object in `output`.
	Requests can leave `questions` out (all trained questions), name a trained question only, list fewer
	choices, or bring new questions (answered, but not calibrated). `min_confidence` withholds less confident
	answers (`"refused": true`, probabilities still reported): a number, or `"auto"` for each question's
	threshold (`target_accuracy` picks another accuracy than 90%). A refused answer is the cue to hand the
	decision to a bigger model or a person. `samples` (up to 8) also reads choice questions with their options
	in other orders and averages: more compute for steadier answers.

```
{"input": "I was charged twice, refund me!", "min_confidence": "auto",
 "questions": [{"name": "intent", "type": "choice", "instructions": "What does the customer want?",
                "choices": ["billing", "technical_support", "sales", "other"]},
               {"name": "urgency", "type": "score", "instructions": "Rate urgency", "levels": ["low", "medium", "high"]},
               {"name": "is_toxic", "type": "predicate", "instructions": "Is the message toxic or offensive?"}]}

{"answers": [{"name": "intent", "type": "choice", "choice": "billing", "probabilities": {"billing": 0.91, ...}, "confidence": 0.91},
             {"name": "urgency", "type": "score", "score": 2.4, "level": "medium", "probabilities": {...}, "confidence": 0.55},
             {"name": "is_toxic", "type": "predicate", "probability": 0.03, "confidence": 0.97}],
 "usage": {"input_tokens": 412, "output_tokens": 0, "input_tokens_details": {"cached_tokens": 236}}}
```

Images go in chat messages, as OpenAI `image_url` parts with a base64 data URL or Ollama-style `images`.

### In production

- **Several models at once**: repeat `--run`/`--model` (`--run NAME=FOLDER` names one; a request's `model`
	picks it). Runs on the same base model share its weights and switch LoRA adapters per request.
	`--ab live=new:90,old:10` adds an A/B route that splits traffic by weight (by a hash of the request's
	`user`, so a user keeps getting the same model); `--ensemble avg=a,b` averages models' probabilities.
- **Monitoring**: decisions are logged as JSONL in the run's or export's `serve/` folder (`--log-dir` elsewhere,
	`--no-log-inputs` to keep inputs out, `--no-log` for none). `POST /v1/feedback {"id": "dec_…", "answers":
	{"intent": "billing"}}` records the right answers. `GET /v1/stats` and the run's **In production** panel
	show the answer distribution and its drift from the training labels (PSI above 0.2 is flagged), confidence
	and refusal rates by day, and accuracy from feedback; decisions with feedback become training examples
	with one click.
- **Agents**: `llmzempic mcp --run <folder>` runs the model as an MCP tool server over stdio, with one tool,
	`decide`, taking the same input as the API.
- **Benchmarks**: `llmzempic eval <folder> --data test.jsonl` or `--hub mteb/banking77 --split test --label
	intent=label_text` scores a labeled set: accuracy, calibration at the served temperature, per question, the
	base model with `--baseline`, and inputs that nearly repeat training data (`--drop-overlap` leaves them out).

### Exports

Exporting a decision run writes the GGUF model, which answers each question's prompt with an option number,
`decisions.json` (the questions, the chat template around the user prompt, one prompt per question, the
option numbers and their tokens, calibration and thresholds) and Python, PHP and C# clients that read the
model through `llama-server` alone. It also writes the LoRA adapter and calibration with clients for the
Decisions API (so `llmzempic serve --run <export folder>` works on any machine), and a dependency-free Python
client that reads the same probabilities from **vLLM** (each option number scored as part of the prompt with
`echo` and `logprobs`; serve the merged model or the base model with `--enable-lora`).

### Data for decision models

On the Examples tab, **Import from Hugging Face…** pulls a labeled dataset (any parquet-backed dataset, such
as `mteb/banking77`) through the Hub's dataset viewer, and can turn its label columns into the output design.
**Generate examples with an LLM…** has a stronger model (any OpenAI-compatible endpoint set in Settings,
Ollama by default) write inputs for every value of each option list and yes/no field, a third of them hard
cases that look like another value; each answer is checked against the schema, and the ids start with
`syn-`.

## Data sets

Some answers have to come from a fixed list: product codes, category codes, account numbers. Add the
list once on the **Data sets** page (CSV, TSV, TXT with one value per line, or JSON; for CSV pick the
value column and an optional description column) and use it in any project with the "Value from a data
set" field type, alone or as the items of a list (ordered, with at least / at most counts). Lists of a
million values are fine.

- Answers are checked against the set, and example forms pick values with a search box that matches
  values by prefix and descriptions by words.
- The model's prompt names the set ("One value from the data set …") but never lists it.
- A run keeps its own copy of every set it used, so replacing a set later doesn't change old runs.
  A set used by a project can't be deleted, and values can't contain line breaks.

## Large example sets

Examples live in SQLite (`examples.db` in the project folder), so the Examples tab pages, searches and
filters on the server: with 200,000 examples of about 5 KB each a page, a search or a value filter answers
in well under a second. Imports stream files of any size with progress (add, update by id, or replace
all), and checking runs in the background with live progress. "Select all N matching" applies a bulk
answer or delete to everything a search or filter matches, with undo.

Training streams examples from disk too. Examples longer than *Max tokens per example* are skipped
and listed in the run view (`skipped.json` in the run folder). *Use at most N examples* trains on a
sample; values with few examples are never sampled away or held out, so the model sees every value
it has examples for. At most *Held-out examples to score* (300 by default, up to 2,000) are scored.
`python tools/make_scale_fixture.py --examples 200000 --values 70000 --out <folder>` writes a synthetic
project of that size for testing.

## Resuming training

Training saves a checkpoint every tenth of the run (every 50 steps on short runs). If it stops or
fails, **Resume** on the run picks up from the last checkpoint.

## Project packages

The project menu's **Export package…** saves a `.llmz` file with the project's settings, examples,
images and data sets, optionally with the latest trained run. **Import package…** (the + next to
Projects) recreates it on another machine, for example to train a bigger model on a stronger GPU; data
sets already present with the same content are reused. **Duplicate project** makes a copy to try a
different schema or model without touching the original.

## Using the model from your code

An exported model runs without Llmzempic. Start llama.cpp's `llama-server`, a single executable you can
ship next to a desktop app or run beside a web site, with the command in the export's README:

```
llama-server -m <model>.gguf --port 8080 -c 4096
```

Then call one of the clients in the export's `integration/` folder: `client.php`, `<Name>Client.cs`
(with typed result classes generated from the output design) or `<name>_client.py`. Both kinds of model
answer with the object you designed:

- **JSON projects**: the client sends the system prompt the model was trained with and the JSON Schema;
	the server constrains decoding, so every response has the schema's shape. Fine-tuning makes the *content*
	right; constrained decoding guarantees the *shape*.
- **Decision projects**: the client reads `decisions.json` and scores every option of every question from
	the server's token probabilities, so nothing is generated. It returns the answers as one object
	(`{"intent": "billing", "urgent": true}`), a confidence from 0 to 1 for each, and the names of the answers
	less confident than the level that was 90% right on held-out examples.

A client never hands back free text. A reply that was cut off, an input that doesn't fit the context
window and a server that isn't running all raise one error: `ModelReplyError` (Python),
`ModelReplyException` (PHP) or `<Name>Client.ReplyException` (C#). JSON clients cap a reply at the longest
answer seen in training plus half; pass a larger limit to raise it.

For image models the clients take an image path (plus optional text); run llama-server with `--mmproj`
as shown in the export's README. `integration/llama-server-request.json` is the JSON request for any other
language.

**Ollama** also runs JSON models: `ollama create <name> -f Modelfile` in the export folder, with the
clients in `integration/ollama/`. Ollama shortens an input that is longer than the context window without
saying so, where llama-server refuses it, so prefer llama-server when inputs can be long.

Projects with data sets export each set as `datasets/<id>.txt` and a `grammar.gbnf` that spells the
allowed values as a prefix tree. Start llama-server with `--grammar-file grammar.gbnf` (a 2024 or later
build) and every data set field can only answer with values from its list; requests then carry no
`response_format`. The generated clients call llama-server. Ollama can't enforce lists that long; with
it, turn on the clients' value check, which compares every answer with `datasets/` and raises an error
naming any value that isn't on its list.

## Performance

- LoRA trains well under 1% of the weights, and the loss covers only the JSON answer, not the prompt.
- On NVIDIA GPUs: bf16/fp16, fused AdamW, gradient checkpointing, dynamic padding. "Auto"
	quantization switches to 4-bit QLoRA when the model wouldn't fit in VRAM at 16-bit.
- Unsloth is used automatically when installed (text models).
- Images are capped at about 256 tokens each. LoRA trains the language layers; the vision encoder
	stays frozen and isn't quantized in 4-bit mode.
- Training and export run in a separate process, so the UI stays responsive and GPU memory is
	freed when a job ends. One job runs at a time.
- CPU-only machines can train tiny models (SmolLM2, Qwen2.5 0.5B) for testing; use a GPU for
	1B+ models. Exported GGUF models run fine on CPUs.

## Command line

```
llmzempic                         # web UI (same as `llmzempic ui`)
llmzempic ui --port 8000 --no-browser
llmzempic train <project>         # train without the UI
llmzempic try <run folder> "text" # answer an input with a trained run
llmzempic try <run folder> --image photo.jpg   # image runs; repeat --image for more
llmzempic decide --run <folder> "text"          # decision runs or exports: probabilities as JSON
llmzempic decide --run <folder> --image photo.jpg --samples 3 --min-confidence auto
llmzempic decide --model <base model> --questions questions.json "text"   # training-free
llmzempic serve --run <folder> --port 7871       # Decisions API (repeat --run/--model; --ab, --ensemble)
llmzempic eval <folder> --hub mteb/banking77 --label intent=label_text   # benchmark a decision model
llmzempic mcp --run <folder>                     # the model as an MCP tool for agents
llmzempic export <run folder> --gguf q4_k_m --ollama
llmzempic package <project> --include-run      # save a .llmz package
llmzempic import-package <file.llmz>
llmzempic doctor                  # detected GPU, memory and libraries
```

## Notes

- Gated models (Llama, Gemma 3) need their license accepted on Hugging Face and a token in Settings.
- GGUF conversion downloads llama.cpp's Python converter on first export (into
	`<workspace>/tools`, checked for a newer release once a week, since new model architectures need a
	new converter), or uses the llama.cpp folder set in Settings. Q4_K_M/Q5_K_M need
	`llama-quantize` (from a llama.cpp release) on PATH; without it Llmzempic exports F16 and
	Ollama quantizes on import.
- Merging for export happens on the CPU in 16-bit and needs about 2 GB of RAM per billion
	parameters.
- The UI and `llmzempic serve` listen on localhost by default and then only answer requests addressed
	to `localhost`, `127.0.0.1` or `[::1]`, so a web page can't reach them through a domain of its own
	(DNS rebinding). Behind a reverse proxy or tunnel that forwards its own name, add it with
	`--allow-host <name>` (repeatable); with `--host 0.0.0.0` (other machines) any name works.

## Development

```
python -m venv .venv && .venv/bin/python -m pip install -e .[dev]
.venv/bin/python -m pytest
```

Layout: `llmzempic/server.py` plus `*_api.py` routers (API), `web/` (UI: `index.html`, `css/` and
`js/` ES modules, no build step), `trainer.py`, `vision.py` and `exporter.py` (run in the worker
process), `decisions.py` (decision questions, prompts, answers and calibration; no PyTorch),
`decision_engine.py` (option readout, decision training and scoring), `decision_server.py` (Decisions API),
`decision_monitor.py` (decision logs, drift, feedback), `decision_mcp.py` (MCP tool), `hub_import.py`,
`synthetic.py` and `overlap.py` (labeling helpers and leak checks), `runs.py`, `workspace.py`, `example_store.py`, `checks.py` and `images.py` (on-disk
projects), `datasets.py` and `refs.py` (data sets), `grammar.py` and `client_checks.py` (exports),
`server_clients.py` and `decision_clients.py` with `decision_client_php.py` / `decision_client_csharp.py`
(the generated llama-server clients), `decision_contract.py` and `decision_export.py` (what a decision run
exports), `client_guide.py` (the Export page's instructions), `packages.py`, `catalog.json` (base model list).
