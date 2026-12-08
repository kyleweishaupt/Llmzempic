"""The C# standalone decision client (see decision_clients.py for what the clients do)."""

from .client_types import cs_result, pascal

CSHARP = r'''// Answers the "__NAME__" questions through llama.cpp's llama-server; nothing else needs to run. Targets .NET 6+.
// Start the server from the export folder:
//   __SERVE__
// Copy decisions.json (from the export folder) next to your app, or pass its path.
// Throws __CLS__Client.ReplyException when the server can't give an answer.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;

public sealed class __CLS__Decision
{
	/// <summary>The answers as one object.</summary>
	public __RESULT__ Output { get; set; } = new();

	/// <summary>0 to 1 for each answer, by question name.</summary>
	public Dictionary<string, double> Confidence { get; } = new();

	/// <summary>The answers less confident than the level that was 90% right on held-out examples.</summary>
	public List<string> Unsure { get; } = new();
}

public sealed class __CLS__Client
{
	/// <summary>The server didn't return a usable answer.</summary>
	public sealed class ReplyException : Exception
	{
		public ReplyException(string message, Exception? inner = null) : base(message, inner)
		{
		}
	}

	// How many of the likeliest next tokens the server lists; the option numbers are among them.
	private const int NProbs = 200;
	private static readonly HttpClient SharedHttp = new() { Timeout = TimeSpan.FromMinutes(2) };

	private readonly HttpClient _http;
	private readonly string _baseUrl;
	private readonly JsonElement _contract;

	public __CLS__Client(string baseUrl = "http://localhost:8080", string? contractPath = null, HttpClient? http = null)
	{
		_http = http ?? SharedHttp;
		_baseUrl = baseUrl.TrimEnd('/');
		contractPath ??= Path.Combine(AppContext.BaseDirectory, "decisions.json");
		if (!File.Exists(contractPath))
		{
			throw new ReplyException($"{contractPath} not found: copy decisions.json from the export folder there.");
		}
		using var document = JsonDocument.Parse(File.ReadAllText(contractPath));
		_contract = document.RootElement.Clone();
		var ready = _contract.TryGetProperty("prompt_template", out var template) && template.ValueKind == JsonValueKind.Object
			&& _contract.GetProperty("questions").EnumerateArray().All(q => q.TryGetProperty("tokens", out _));
		if (!ready)
		{
			throw new ReplyException($"{contractPath} has no prompt template or answer tokens: export the run again.");
		}
	}
__MAIN__
	private static void Record(__CLS__Decision decision, JsonObject output, JsonElement question, double[] probs)
	{
		var best = Array.IndexOf(probs, probs.Max());
		var name = question.GetProperty("name").GetString()!;
		if (question.GetProperty("type").GetString() == "predicate")
		{
			output[name] = best == 0;
		}
		else
		{
			var options = question.TryGetProperty("choices", out var choices) ? choices : question.GetProperty("levels");
			output[name] = JsonNode.Parse(options[best].GetRawText());
		}
		decision.Confidence[name] = Math.Round(probs[best], 4);
		if (question.TryGetProperty("auto_min_confidence", out var threshold) && probs[best] < threshold.GetDouble())
		{
			decision.Unsure.Add(name);
		}
	}

	// The probability of each option: its answer number's tokens, each read after the ones before it.
	private static async Task<double[]> ProbabilitiesAsync(JsonElement question, double temperature, Func<long[], string, Task<Dictionary<long, double>>> read)
	{
		var seen = new Dictionary<string, Dictionary<long, double>>();
		var scores = new List<double>();
		var complete = new List<bool>();
		var texts = question.GetProperty("token_texts");
		var option = 0;
		foreach (var path in question.GetProperty("tokens").EnumerateArray())
		{
			var ids = path.EnumerateArray().Select(t => t.GetInt64()).ToArray();
			var pieces = texts[option++].EnumerateArray().Select(t => t.GetString() ?? "").ToArray();
			var total = 0.0;
			var known = true;
			for (var k = 0; k < ids.Length; k++)
			{
				var prefix = ids.Take(k).ToArray();
				var key = string.Join(",", prefix);
				if (!seen.TryGetValue(key, out var listed))
				{
					listed = await read(prefix, string.Concat(pieces.Take(k)));
					seen[key] = listed;
				}
				if (!listed.TryGetValue(ids[k], out var logprob))
				{
					// Not listed: at most as likely as the least likely token that is.
					total += listed.Values.Min();
					known = false;
					break;
				}
				total += logprob;
			}
			scores.Add(total / temperature);
			complete.Add(known);
		}
		var top = scores.Max();
		if (!complete[scores.IndexOf(top)])
		{
			throw new ReplyException($"The model's answer to \"{question.GetProperty("name").GetString()}\" wasn't one of the options.");
		}
		var weights = scores.Select(s => Math.Exp(s - top)).ToArray();
		var sum = weights.Sum();
		return weights.Select(w => w / sum).ToArray();
	}

	// Log-probability, by token id, of the likeliest tokens after the prompt.
	private async Task<Dictionary<long, double>> NextAsync(JsonNode prompt, CancellationToken cancellationToken)
	{
		// cache_prompt is off: with it, reading the same prompt twice can give slightly different numbers.
		var reply = await CallAsync("/completion", new JsonObject
		{
			["prompt"] = prompt, ["n_predict"] = 1, ["n_probs"] = NProbs, ["temperature"] = -1, ["cache_prompt"] = false,
		}, cancellationToken);
		var listed = new Dictionary<long, double>();
		if (reply.TryGetProperty("completion_probabilities", out var steps) && steps.GetArrayLength() > 0
			&& steps[0].TryGetProperty("top_logprobs", out var tokens))
		{
			foreach (var token in tokens.EnumerateArray())
			{
				listed[token.GetProperty("id").GetInt64()] = token.GetProperty("logprob").GetDouble();
			}
		}
		if (listed.Count == 0)
		{
			throw new ReplyException("llama-server returned no token probabilities; it needs a 2025 or later release.");
		}
		return listed;
	}

	private async Task<JsonElement> CallAsync(string path, JsonNode? body, CancellationToken cancellationToken)
	{
		string text;
		try
		{
			using var content = body is null ? null : new StringContent(body.ToJsonString(), Encoding.UTF8, "application/json");
			using var response = body is null
				? await _http.GetAsync(_baseUrl + path, cancellationToken)
				: await _http.PostAsync(_baseUrl + path, content, cancellationToken);
			text = await response.Content.ReadAsStringAsync(cancellationToken);
			if (!response.IsSuccessStatusCode)
			{
				throw new ReplyException($"llama-server returned HTTP {(int)response.StatusCode}: {(text.Length > 500 ? text[..500] : text)}");
			}
		}
		catch (HttpRequestException e)
		{
			throw new ReplyException($"No reply from llama-server at {_baseUrl}: {e.Message}", e);
		}
		catch (TaskCanceledException e) when (!cancellationToken.IsCancellationRequested)
		{
			throw new ReplyException($"llama-server at {_baseUrl} did not answer in time.", e);
		}
		try
		{
			using var document = JsonDocument.Parse(text);
			return document.RootElement.Clone();
		}
		catch (JsonException e)
		{
			throw new ReplyException("llama-server's reply wasn't JSON.", e);
		}
	}
}

__CLASSES__
'''

CSHARP_TEXT = r'''
	public async Task<__CLS__Decision> DecideAsync(string input, CancellationToken cancellationToken = default)
	{
		var template = _contract.GetProperty("prompt_template");
		var temperature = _contract.GetProperty("temperature").GetDouble();
		var decision = new __CLS__Decision();
		var output = new JsonObject();
		foreach (var question in _contract.GetProperty("questions").EnumerateArray())
		{
			var parts = question.GetProperty("prompt").GetString()!.Split("{input}", 2);
			var prompt = template.GetProperty("before").GetString() + parts[0] + input + parts[1] + template.GetProperty("after").GetString();
			// Sent as token ids, so the server adds nothing of its own at the start.
			var tokenized = await CallAsync("/tokenize", new JsonObject { ["content"] = prompt, ["add_special"] = false, ["parse_special"] = true }, cancellationToken);
			var ids = tokenized.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt64()).ToArray();
			var probs = await ProbabilitiesAsync(question, temperature, (prefix, _) =>
				NextAsync(new JsonArray(ids.Concat(prefix).Select(t => (JsonNode?)JsonValue.Create(t)).ToArray()), cancellationToken));
			Record(decision, output, question, probs);
		}
		decision.Output = JsonSerializer.Deserialize<__RESULT__>(output.ToJsonString())
			?? throw new ReplyException("The answers couldn't be read into the result type.");
		return decision;
	}
'''

CSHARP_IMAGE = r'''
	public async Task<__CLS__Decision> DecideAsync(string imagePath, string text = "", CancellationToken cancellationToken = default)
	{
		var template = _contract.GetProperty("prompt_template");
		var temperature = _contract.GetProperty("temperature").GetDouble();
		var image = Convert.ToBase64String(await File.ReadAllBytesAsync(imagePath, cancellationToken));
		var props = await CallAsync("/props", null, cancellationToken);
		var marker = props.TryGetProperty("media_marker", out var value) ? value.GetString() : null;
		if (string.IsNullOrEmpty(marker))
		{
			throw new ReplyException("llama-server has no image support loaded: start it with --mmproj.");
		}
		var before = template.GetProperty("before").GetString()!.Replace("{image}", marker);
		var decision = new __CLS__Decision();
		var output = new JsonObject();
		foreach (var question in _contract.GetProperty("questions").EnumerateArray())
		{
			var parts = question.GetProperty("prompt").GetString()!.Split("{input}", 2);
			var body = text.Trim().Length > 0 ? parts[0] + text + parts[1] : question.GetProperty("prompt_without_text").GetString();
			var prompt = before + body + template.GetProperty("after").GetString();
			var probs = await ProbabilitiesAsync(question, temperature, (_, written) =>
				NextAsync(new JsonObject { ["prompt_string"] = prompt + written, ["multimodal_data"] = new JsonArray(image) }, cancellationToken));
			Record(decision, output, question, probs);
		}
		decision.Output = JsonSerializer.Deserialize<__RESULT__>(output.ToJsonString())
			?? throw new ReplyException("The answers couldn't be read into the result type.");
		return decision;
	}
'''


def csharp_decision_client(name, schema, serve, vision=False):
	cls = pascal(name)
	result_type, classes, _ = cs_result(schema, cls)
	return (
		CSHARP.replace("__MAIN__", CSHARP_IMAGE if vision else CSHARP_TEXT)
		.replace("__CLASSES__", classes).replace("__RESULT__", result_type)
		.replace("__NAME__", name).replace("__SERVE__", serve).replace("__CLS__", cls)
	)
