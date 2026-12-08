import io
import json
import math
import re
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from llmzempic import decisions
from llmzempic.exporter import write_deploy_files
from test_export_files import load_client

SCHEMA = {
	"type": "object",
	"properties": {
		"intent": {"type": "string", "enum": ["billing", "technical", "sales", "other"], "description": "What is the intent?"},
		"team": {"type": "string", "enum": [f"team_{i}" for i in range(12)], "description": "Which team?"},
		"urgency": {"type": "string", "enum": ["low", "medium", "high"], "x-score": True},
		"is_toxic": {"type": "boolean", "description": "Is the message toxic?"},
	},
	"required": ["intent", "team", "urgency", "is_toxic"],
}
QUESTIONS, _ = decisions.schema_questions(SCHEMA)
SPEC = {
	"project_name": "Triage", "base_model": "org/model", "answer_mode": "decisions", "questions": QUESTIONS,
	"schema": SCHEMA, "system_prompt": decisions.system_prompt("Triage tickets."),
}
TEMPERATURE = 1.7
DIGIT = 100  # the fake tokenizer: digit d is token 100 + d, after a space (token 7) the template puts first
# Log-probability of each option of each question, as the model would give it for the joint answer number.
SCORES = [
	[math.log(p) for p in (0.1, 0.6, 0.25, 0.05)],
	[math.log(p) for p in (0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.5, 0.3, 0.02)],
	[math.log(p) for p in (0.2, 0.3, 0.5)],
	[math.log(p) for p in (0.35, 0.65)],
]


def tokens_for(question):
	paths = [[7] + [DIGIT + int(d) for d in number] for number in decisions.option_ids(len(question["options"]))]
	return {"ids": paths, "texts": [[" "] + list(number) for number in decisions.option_ids(len(question["options"]))]}


def export(tmp_path, curves=None):
	metrics = {"decisions": {"temperature": TEMPERATURE, "accuracy": 0.9, "after_calibration": {"ece": 0.04}}}
	template = {"before": "<|user|>", "after": "<|end|><|assistant|>", "answer_prefix": " "}
	tokens = {q["name"]: tokens_for(q) for q in QUESTIONS}
	write_deploy_files(tmp_path, SPEC, "triage", "triage-q8_0.gguf", 4096, metrics, template=template, curves=curves, tokens=tokens)
	return tmp_path


class FakeServer:
	"""Answers /tokenize and /completion like llama-server, with next-token log-probabilities that make every
	option's answer number as likely as SCORES says. hide: token ids left out of what the server lists."""

	def __init__(self, hide=(), only_noise=False):
		self.hide, self.only_noise, self.requests = set(hide), only_noise, []

	def reply(self, path, body):
		self.requests.append((path, body))
		if path == "/tokenize":
			which = next(i for i, q in enumerate(QUESTIONS) if decisions.question_text(q) in body["content"])
			return {"tokens": [9000 + which]}
		assert body["cache_prompt"] is False and body["n_predict"] == 1
		which, prefix = body["prompt"][0] - 9000, body["prompt"][1:]
		paths = tokens_for(QUESTIONS[which])["ids"]
		probs = [math.exp(s) for s in SCORES[which]]
		ahead = {}
		for path, p in zip(paths, probs):
			if path[:len(prefix)] == prefix:
				ahead[path[len(prefix)]] = ahead.get(path[len(prefix)], 0.0) + p
		given = sum(ahead.values())
		listed = [{"id": 1, "token": "noise", "logprob": -30.0}]
		if not self.only_noise:
			listed += [{"id": t, "token": str(t), "logprob": math.log(p / given)} for t, p in ahead.items() if t not in self.hide]
		return {"completion_probabilities": [{"top_logprobs": listed}]}


def expected(scores=SCORES):
	response = decisions.build_response("triage", QUESTIONS, scores, 1, temperature=TEMPERATURE)
	confidence = {a["name"]: a["confidence"] for a in response["answers"]}
	return response["output"], confidence


def patched(client, monkeypatch, server):
	def urlopen(request, timeout):
		return io.BytesIO(json.dumps(server.reply(request.full_url.removeprefix("http://localhost:8080"), json.loads(request.data))).encode())
	monkeypatch.setattr(client.urllib.request, "urlopen", urlopen)


def test_python_client_reads_the_same_answers_as_the_app(tmp_path, monkeypatch):
	export_dir = export(tmp_path, curves={"intent": [[0.9, 1.0, 0.5], [0.5, 0.8, 1.0]]})
	client = load_client(export_dir / "integration" / "triage_client.py")
	server = FakeServer()
	patched(client, monkeypatch, server)
	result = client.triage("my bill is wrong")
	output, confidence = expected()
	assert result["output"] == output == {"intent": "technical", "team": "team_9", "urgency": "high", "is_toxic": False}
	assert result["confidence"] == pytest.approx(confidence, abs=1e-4)
	assert result["unsure"] == ["intent"]  # 0.6 at temperature 1.7 is below the 0.9 that was 90% right
	prompts = [body["content"] for path, body in server.requests if path == "/tokenize"]
	assert prompts[0] == "<|user|>" + decisions.user_prompt("my bill is wrong", QUESTIONS[0]) + "<|end|><|assistant|>"
	# The 12 options are read in three calls: after the prompt and its space, then after each first digit.
	walks = [body["prompt"][1:] for path, body in server.requests if path == "/completion" and body["prompt"][0] == 9001]
	assert walks == [[], [7], [7, DIGIT + 0], [7, DIGIT + 1]]


def test_python_client_handles_unlisted_options(tmp_path, monkeypatch):
	client = load_client(export(tmp_path) / "integration" / "triage_client.py")
	# An unlikely option the server doesn't list still leaves the answer standing.
	patched(client, monkeypatch, FakeServer(hide=[DIGIT + 4]))
	assert client.triage("x")["output"]["intent"] == "technical"
	patched(client, monkeypatch, FakeServer(only_noise=True))
	with pytest.raises(client.ModelReplyError, match="wasn't one of the options"):
		client.triage("x")


def test_python_client_names_an_old_export(tmp_path):
	export_dir = export(tmp_path)
	contract = json.loads((export_dir / "decisions.json").read_text(encoding="utf-8"))
	for question in contract["questions"]:
		del question["tokens"]
	(export_dir / "decisions.json").write_text(json.dumps(contract), encoding="utf-8")
	client = load_client(export_dir / "integration" / "triage_client.py")
	with pytest.raises(client.ModelReplyError, match="export the run again"):
		client.triage("x")


def test_exports_without_a_model_file_or_tokens_have_no_standalone_clients(tmp_path):
	write_deploy_files(tmp_path, SPEC, "triage", None, 4096, None)
	assert not (tmp_path / "integration" / "triage_client.py").exists()
	assert (tmp_path / "integration" / "triage_decisions.py").exists()
	assert "Export this run with a model file" in (tmp_path / "README.md").read_text(encoding="utf-8")


@pytest.fixture
def http_server():
	server = FakeServer()

	class Handler(BaseHTTPRequestHandler):
		# Keep-alive, like llama-server: an HTTP/1.0 close races a client that pools its connections.
		protocol_version = "HTTP/1.1"

		def do_POST(self):
			body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
			data = json.dumps(server.reply(self.path, body)).encode()
			self.send_response(200)
			self.send_header("Content-Type", "application/json")
			self.send_header("Content-Length", str(len(data)))
			self.end_headers()
			self.wfile.write(data)

		def log_message(self, *args):
			pass

	httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
	threading.Thread(target=httpd.serve_forever, daemon=True).start()
	yield f"http://127.0.0.1:{httpd.server_address[1]}"
	httpd.shutdown()


@pytest.mark.skipif(not shutil.which("php"), reason="php is not installed")
def test_php_client_reads_the_same_answers_as_the_app(tmp_path, http_server):
	export_dir = export(tmp_path)
	client = export_dir / "integration" / "client.php"
	script = tmp_path / "run.php"
	script.write_text(f"<?php require {json.dumps(str(client))};\necho json_encode(triage('my bill is wrong', {json.dumps(http_server)}));\n", encoding="utf-8")
	result = subprocess.run(["php", str(script)], capture_output=True, text=True, timeout=60)
	assert result.returncode == 0, result.stdout + result.stderr
	answer = json.loads(result.stdout)
	output, confidence = expected()
	assert answer["output"] == output and answer["unsure"] == []
	assert answer["confidence"] == pytest.approx(confidence, abs=1e-4)


@pytest.mark.skipif(not shutil.which("dotnet"), reason="dotnet is not installed")
def test_csharp_client_reads_the_same_answers_as_the_app(tmp_path, http_server):
	export_dir = export(tmp_path / "export")
	sdks = subprocess.run(["dotnet", "--list-sdks"], capture_output=True, text=True, timeout=60).stdout.split()
	major = max(int(v.split(".")[0]) for v in sdks if re.match(r"\d+\.\d+\.\d+$", v))
	project = tmp_path / "cs"
	project.mkdir()
	shutil.copy(export_dir / "integration" / "TriageClient.cs", project)
	(project / "Program.cs").write_text(
		"using System;\nusing System.Text.Json;\n"
		"var decision = await new TriageClient(args[0], args[1]).DecideAsync(\"my bill is wrong\");\n"
		"Console.WriteLine(JsonSerializer.Serialize(new { output = decision.Output, confidence = decision.Confidence, unsure = decision.Unsure }));\n",
		encoding="utf-8",
	)
	(project / "Check.csproj").write_text(
		f'<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net{major}.0</TargetFramework>'
		"<Nullable>enable</Nullable><TreatWarningsAsErrors>true</TreatWarningsAsErrors></PropertyGroup></Project>",
		encoding="utf-8",
	)
	result = subprocess.run(
		["dotnet", "run", "--project", str(project), "-v", "q", "--", http_server, str(export_dir / "decisions.json")],
		capture_output=True, text=True, timeout=300,
	)
	assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
	answer = json.loads(result.stdout.strip().splitlines()[-1])
	output, confidence = expected()
	assert answer["output"] == output and answer["unsure"] == []
	assert answer["confidence"] == pytest.approx(confidence, abs=1e-4)
