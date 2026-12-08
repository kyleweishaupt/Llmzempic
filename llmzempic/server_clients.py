"""Extraction clients for llama.cpp's llama-server: nothing else has to run beside the model file. The
server holds every answer to the output schema (sent with each request), or, for data set projects, to
grammar.gbnf loaded at startup, which also keeps data set fields to their lists; an opt-in check re-reads
those answers against datasets/. A reply that was cut off or can't be read raises one named error."""

import json
import pprint

from .client_checks import csharp_checks, php_checks, python_checks
from .client_types import cs_result, pascal, snake
from .schema_tools import compact_json

PROMPT_NOTE = "The exact prompt the model was trained with; llama-server has no Modelfile to hold it."
# For runs trained before the answer length was recorded.
DEFAULT_MAX_TOKENS = 1024
GRAMMAR_NOTE = (
	"With grammar.gbnf every data set field answers from its list. {flag} re-checks answers\n"
	"{mark} against the export's datasets/ folder, e.g. with Ollama or a server started without the grammar."
)


def _notes(refs, flag, mark):
	return "\n" + mark + " " + GRAMMAR_NOTE.format(flag=flag, mark=mark) if refs else ""


def php_server_client(name, schema, system_prompt, vision, refs, serve, max_tokens=None):
	fn = snake(name)
	if vision:
		params = "string $imagePath, string $text = ''"
		read = (
			"\t$image = file_get_contents($imagePath);\n"
			"\tif ($image === false) {\n"
			"\t\tthrow new ModelReplyException(\"Could not read $imagePath\");\n"
			"\t}\n"
			"\t$media = ['png' => 'image/png', 'webp' => 'image/webp', 'gif' => 'image/gif'][strtolower(pathinfo($imagePath, PATHINFO_EXTENSION))] ?? 'image/jpeg';\n"
			"\t$content = [['type' => 'image_url', 'image_url' => ['url' => \"data:$media;base64,\" . base64_encode($image)]]];\n"
			"\tif ($text !== '') {\n"
			"\t\t$content[] = ['type' => 'text', 'text' => $text];\n"
			"\t}\n"
		)
		user, example = "$content", f"{fn}('photo.jpg')"
	else:
		params, read, user, example = "string $input", "", "$input", f"{fn}('Text to analyze')"
	prompt, schema_const = fn.upper() + "_SYSTEM_PROMPT", fn.upper() + "_SCHEMA"
	schema_block = "" if refs else f"""
// The server holds every answer to this schema.
const {schema_const} = <<<'JSON'
{json.dumps(schema, indent=4, ensure_ascii=False)}
JSON;
"""
	constraint = "" if refs else f"\n\t\t'response_format' => ['type' => 'json_schema', 'json_schema' => ['name' => 'output', 'schema' => json_decode({schema_const})]],"
	check_param = ", bool $checkValues = false" if refs else ""
	result = f"$checkValues ? {fn}_check_values($result) : $result" if refs else "$result"
	return f"""<?php
// Calls the fine-tuned "{name}" model through llama.cpp's llama-server; nothing else needs to run.
// Start it from the export folder:
//   {serve}{_notes(refs, "$checkValues = true", "//")}
// Throws ModelReplyException when the server can't give an answer: cut off, input too long, not running.

if (!class_exists('ModelReplyException')) {{
	class ModelReplyException extends RuntimeException
	{{
	}}
}}

// {PROMPT_NOTE}
const {prompt} = <<<'LLMZEMPIC_PROMPT'
{system_prompt}
LLMZEMPIC_PROMPT;
{schema_block}
function {fn}({params}, string $host = 'http://localhost:8080'{check_param}, int $maxTokens = {max_tokens or DEFAULT_MAX_TOKENS}): array
{{
{read}	$payload = [
		'messages' => [
			['role' => 'system', 'content' => {prompt}],
			['role' => 'user', 'content' => {user}],
		],
		'temperature' => 0,
		'max_tokens' => $maxTokens,{constraint}
	];
	$ch = curl_init(rtrim($host, '/') . '/v1/chat/completions');
	curl_setopt_array($ch, [
		CURLOPT_POST => true,
		CURLOPT_HTTPHEADER => ['Content-Type: application/json'],
		CURLOPT_POSTFIELDS => json_encode($payload, JSON_UNESCAPED_UNICODE),
		CURLOPT_RETURNTRANSFER => true,
		CURLOPT_TIMEOUT => 120,
	]);
	$body = curl_exec($ch);
	if ($body === false) {{
		throw new ModelReplyException('No reply from llama-server: ' . curl_error($ch));
	}}
	$status = curl_getinfo($ch, CURLINFO_HTTP_CODE);
	if ($status !== 200) {{
		throw new ModelReplyException("llama-server returned HTTP $status: " . substr($body, 0, 500));
	}}
	$choice = json_decode($body, true)['choices'][0] ?? [];
	if (($choice['finish_reason'] ?? '') === 'length') {{
		throw new ModelReplyException("The answer was cut off at $maxTokens tokens: pass a larger \\$maxTokens.");
	}}
	$result = json_decode($choice['message']['content'] ?? '', true);
	if (!is_array($result)) {{
		throw new ModelReplyException('The reply was not a JSON object: ' . substr($choice['message']['content'] ?? $body, 0, 200));
	}}
	return {result};
}}
{php_checks(fn, refs) if refs else ""}
// Example:
// $result = {example};
// echo json_encode($result);
"""


def csharp_server_client(name, schema, system_prompt, vision, refs, serve, max_tokens=None):
	cls = pascal(name)
	result_type, classes, deserialize = cs_result(schema, cls)
	if vision:
		params = 'string imagePath, string input = "", CancellationToken cancellationToken = default'
		read = (
			"var bytes = await File.ReadAllBytesAsync(imagePath, cancellationToken);\n"
			"\t\tvar media = Path.GetExtension(imagePath).ToLowerInvariant() switch\n"
			"\t\t{\n"
			'\t\t\t".png" => "image/png",\n'
			'\t\t\t".webp" => "image/webp",\n'
			'\t\t\t".gif" => "image/gif",\n'
			'\t\t\t_ => "image/jpeg",\n'
			"\t\t};\n"
			'\t\tvar user = new JsonArray(new JsonObject { ["type"] = "image_url", ["image_url"] = new JsonObject { ["url"] = $"data:{media};base64,{Convert.ToBase64String(bytes)}" } });\n'
			"\t\tif (input.Length > 0)\n"
			"\t\t{\n"
			'\t\t\tuser.Add(new JsonObject { ["type"] = "text", ["text"] = input });\n'
			"\t\t}\n"
			"\t\t"
		)
		user = "user"
	else:
		params = "string input, CancellationToken cancellationToken = default"
		read, user = "", "input"
	schema_field = "" if refs else f'\n\t// The server holds every answer to this schema.\n\tprivate const string Schema = @"{compact_json(schema).replace(chr(34), chr(34) * 2)}";'
	constraint = "" if refs else (
		'\n\t\t\t["response_format"] = new JsonObject\n\t\t\t{\n\t\t\t\t["type"] = "json_schema",\n'
		'\t\t\t\t["json_schema"] = new JsonObject { ["name"] = "output", ["schema"] = JsonNode.Parse(Schema) },\n\t\t\t},'
	)
	check_fields = "\n\tprivate readonly bool _checkValues;\n\tprivate readonly string _exportDir;" if refs else ""
	check_params = ", bool checkValues = false, string? exportDir = null" if refs else ""
	check_init = "\n\t\t_checkValues = checkValues;\n\t\t_exportDir = exportDir ?? AppContext.BaseDirectory;" if refs else ""
	check_call = "\n\t\tif (_checkValues)\n\t\t{\n\t\t\tCheckValues(text);\n\t\t}" if refs else ""
	return f"""// Calls the fine-tuned "{name}" model through llama.cpp's llama-server; nothing else needs to run. Targets .NET 6+.
// Start it from the export folder:
//   {serve}{_notes(refs, "checkValues: true", "//")}
// Throws {cls}Client.ReplyException when the server can't give an answer: cut off, input too long, not running.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

public sealed class {cls}Client
{{
	/// <summary>The server didn't return a usable answer.</summary>
	public sealed class ReplyException : Exception
	{{
		public ReplyException(string message, Exception? inner = null) : base(message, inner)
		{{
		}}
	}}

	// {PROMPT_NOTE}
	private const string SystemPrompt = @"{system_prompt.replace('"', '""')}";{schema_field}
	private static readonly HttpClient SharedHttp = new() {{ Timeout = TimeSpan.FromMinutes(2) }};

	private readonly HttpClient _http;
	private readonly string _baseUrl;
	private readonly int _maxTokens;{check_fields}

	public {cls}Client(string baseUrl = "http://localhost:8080", HttpClient? http = null, int maxTokens = {max_tokens or DEFAULT_MAX_TOKENS}{check_params})
	{{
		_http = http ?? SharedHttp;
		_baseUrl = baseUrl.TrimEnd('/');
		_maxTokens = maxTokens;{check_init}
	}}

	public async Task<{result_type}> RunAsync({params})
	{{
		{read}var payload = new JsonObject
		{{
			["messages"] = new JsonArray(
				new JsonObject {{ ["role"] = "system", ["content"] = SystemPrompt }},
				new JsonObject {{ ["role"] = "user", ["content"] = {user} }}),
			["temperature"] = 0,
			["max_tokens"] = _maxTokens,{constraint}
		}};
		string body;
		try
		{{
			using var content = new StringContent(payload.ToJsonString(), Encoding.UTF8, "application/json");
			using var response = await _http.PostAsync(_baseUrl + "/v1/chat/completions", content, cancellationToken);
			body = await response.Content.ReadAsStringAsync(cancellationToken);
			if (!response.IsSuccessStatusCode)
			{{
				throw new ReplyException($"llama-server returned HTTP {{(int)response.StatusCode}}: {{(body.Length > 500 ? body[..500] : body)}}");
			}}
		}}
		catch (HttpRequestException e)
		{{
			throw new ReplyException($"No reply from llama-server at {{_baseUrl}}: {{e.Message}}", e);
		}}
		catch (TaskCanceledException e) when (!cancellationToken.IsCancellationRequested)
		{{
			throw new ReplyException($"llama-server at {{_baseUrl}} did not answer in time.", e);
		}}
		try
		{{
			using var reply = JsonDocument.Parse(body);
			var choice = reply.RootElement.GetProperty("choices")[0];
			if (choice.TryGetProperty("finish_reason", out var reason) && reason.GetString() == "length")
			{{
				throw new ReplyException($"The answer was cut off at {{_maxTokens}} tokens: pass a larger maxTokens.");
			}}
			var text = choice.GetProperty("message").GetProperty("content").GetString() ?? "null";{check_call}
			{deserialize}
		}}
		catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or IndexOutOfRangeException)
		{{
			throw new ReplyException("The reply was not the expected JSON.", e);
		}}
	}}
{csharp_checks(refs) if refs else ""}}}

{classes}
"""


def python_server_client(name, schema, system_prompt, vision, refs, serve, max_tokens=None):
	fn = snake(name)
	if vision:
		imports = "import base64\nimport json\nimport mimetypes\nimport urllib.error\nimport urllib.request\nfrom pathlib import Path"
		params = 'image_path, text=""'
		read = (
			'\twith open(image_path, "rb") as f:\n'
			'\t\timage = base64.b64encode(f.read()).decode("ascii")\n'
			'\tmedia = mimetypes.guess_type(image_path)[0] or "image/jpeg"\n'
			'\tuser = [{"type": "image_url", "image_url": {"url": f"data:{media};base64,{image}"}}]\n'
			'\tif text:\n'
			'\t\tuser.append({"type": "text", "text": text})\n'
		)
		user, example = "user", f'{fn}("photo.jpg")'
	else:
		imports = "import json\nimport urllib.error\nimport urllib.request" + ("\nfrom pathlib import Path" if refs else "")
		params, read, user, example = "text", "", "text", f'{fn}("Text to analyze")'
	schema_block = "" if refs else f"\n# The server holds every answer to this schema.\nSCHEMA = {pprint.pformat(schema, indent=1, width=100, sort_dicts=False)}\n"
	constraint = "" if refs else '\n\t\t"response_format": {"type": "json_schema", "json_schema": {"name": "output", "schema": SCHEMA}},'
	notes = "\nWith grammar.gbnf every data set field answers from its list. check=True re-checks answers against\ndatasets/, e.g. with Ollama or a server started without the grammar." if refs else ""
	return f'''"""Calls the fine-tuned "{name}" model through llama.cpp's llama-server; nothing else needs to run. Start it
from the export folder:
	{serve}{notes}
Raises ModelReplyError when the server can't give an answer: cut off, input too long, not running."""
{imports}

# {PROMPT_NOTE}
SYSTEM_PROMPT = {system_prompt!r}
{schema_block}

class ModelReplyError(RuntimeError):
	"""The server didn't return a usable answer."""

{python_checks(refs) if refs else ""}
def {fn}({params}, host="http://localhost:8080"{", check=False" if refs else ""}, max_tokens={max_tokens or DEFAULT_MAX_TOKENS}):
{read}	payload = {{
		"messages": [{{"role": "system", "content": SYSTEM_PROMPT}}, {{"role": "user", "content": {user}}}],
		"temperature": 0,
		"max_tokens": max_tokens,{constraint}
	}}
	request = urllib.request.Request(
		host.rstrip("/") + "/v1/chat/completions",
		data=json.dumps(payload).encode("utf-8"),
		headers={{"Content-Type": "application/json"}},
	)
	try:
		with urllib.request.urlopen(request, timeout=120) as response:
			choice = json.load(response)["choices"][0]
	except urllib.error.HTTPError as e:
		raise ModelReplyError(f"llama-server returned HTTP {{e.code}}: {{e.read().decode('utf-8', 'replace')[:500]}}") from e
	except (urllib.error.URLError, OSError, ValueError, LookupError) as e:
		raise ModelReplyError(f"No usable reply from llama-server at {{host}}: {{e}}") from e
	if choice.get("finish_reason") == "length":
		raise ModelReplyError(f"The answer was cut off at {{max_tokens}} tokens: pass a larger max_tokens.")
	try:
		result = json.loads(choice["message"]["content"])
	except ValueError as e:
		raise ModelReplyError(f"The reply was not valid JSON: {{choice['message']['content'][:200]}}") from e
	return {"check_values(result) if check else result" if refs else "result"}


if __name__ == "__main__":
	print({example})
'''
