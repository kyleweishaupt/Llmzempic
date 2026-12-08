"""The PHP standalone decision client (see decision_clients.py for what the clients do)."""

from .client_types import snake

PHP = r'''<?php
// Answers the "__NAME__" questions through llama.cpp's llama-server; nothing else needs to run.
// Start the server from the export folder:
//   __SERVE__
// Keep decisions.json (from the export folder) one folder above this file, or pass its path.
//
// Returns ['output' => the answers as one array, 'confidence' => 0 to 1 for each answer,
// 'unsure' => the answers less confident than the level that was 90% right on held-out examples].
// Throws ModelReplyException when the server can't give an answer.

if (!class_exists('ModelReplyException')) {
	class ModelReplyException extends RuntimeException
	{
	}
}

// How many of the likeliest next tokens the server lists; the option numbers are among them.
const __CONST___N_PROBS = 200;

function __FN___call(string $url, ?array $body = null): array
{
	$ch = curl_init($url);
	$options = [CURLOPT_RETURNTRANSFER => true, CURLOPT_TIMEOUT => 120, CURLOPT_HTTPHEADER => ['Content-Type: application/json']];
	if ($body !== null) {
		$options += [CURLOPT_POST => true, CURLOPT_POSTFIELDS => json_encode($body, JSON_UNESCAPED_UNICODE)];
	}
	curl_setopt_array($ch, $options);
	$raw = curl_exec($ch);
	if ($raw === false) {
		throw new ModelReplyException("No reply from llama-server at $url: " . curl_error($ch));
	}
	$status = curl_getinfo($ch, CURLINFO_HTTP_CODE);
	if ($status !== 200) {
		throw new ModelReplyException("llama-server returned HTTP $status: " . substr($raw, 0, 500));
	}
	$reply = json_decode($raw, true);
	if (!is_array($reply)) {
		throw new ModelReplyException("llama-server's reply wasn't JSON: " . substr($raw, 0, 200));
	}
	return $reply;
}

function __FN___contract(string $path): array
{
	static $loaded = [];
	if (!isset($loaded[$path])) {
		if (!is_file($path)) {
			throw new ModelReplyException("$path not found: keep decisions.json from the export folder there.");
		}
		$contract = json_decode(file_get_contents($path), true);
		$ready = is_array($contract) && !empty($contract['prompt_template']);
		foreach ($contract['questions'] ?? [] as $question) {
			$ready = $ready && isset($question['tokens']);
		}
		if (!$ready) {
			throw new ModelReplyException("$path has no prompt template or answer tokens: export the run again.");
		}
		$loaded[$path] = $contract;
	}
	return $loaded[$path];
}

// Log-probability, by token id, of the likeliest tokens after the prompt.
function __FN___next(string $host, array $prompt): array
{
	// cache_prompt is off: with it, reading the same prompt twice can give slightly different numbers.
	$reply = __FN___call($host . '/completion', [
		'prompt' => $prompt, 'n_predict' => 1, 'n_probs' => __CONST___N_PROBS, 'temperature' => -1, 'cache_prompt' => false,
	]);
	$listed = [];
	foreach ($reply['completion_probabilities'][0]['top_logprobs'] ?? [] as $token) {
		$listed[$token['id']] = $token['logprob'];
	}
	if (!$listed) {
		throw new ModelReplyException('llama-server returned no token probabilities; it needs a 2025 or later release.');
	}
	return $listed;
}

// The probability of each option: its answer number's tokens, each read after the ones before it.
function __FN___probabilities(array $question, float $temperature, callable $read): array
{
	$seen = [];
	$scores = [];
	$complete = [];
	foreach ($question['tokens'] as $option => $ids) {
		$total = 0.0;
		$known = true;
		foreach ($ids as $k => $token) {
			$prefix = array_slice($ids, 0, $k);
			$key = implode(',', $prefix);
			$seen[$key] ??= $read($prefix, implode('', array_slice($question['token_texts'][$option], 0, $k)));
			if (!isset($seen[$key][$token])) {
				// Not listed: at most as likely as the least likely token that is.
				$total += min($seen[$key]);
				$known = false;
				break;
			}
			$total += $seen[$key][$token];
		}
		$scores[] = $total / $temperature;
		$complete[] = $known;
	}
	$top = max($scores);
	if (!$complete[array_search($top, $scores, true)]) {
		throw new ModelReplyException("The model's answer to \"{$question['name']}\" wasn't one of the options.");
	}
	$weights = array_map(fn ($score) => exp($score - $top), $scores);
	$sum = array_sum($weights);
	return array_map(fn ($weight) => $weight / $sum, $weights);
}

function __FN___record(array &$result, array $question, array $probs): void
{
	$best = array_search(max($probs), $probs, true);
	$name = $question['name'];
	$result['output'][$name] = $question['type'] === 'predicate' ? $best === 0 : ($question['choices'] ?? $question['levels'])[$best];
	$result['confidence'][$name] = round($probs[$best], 4);
	if ($probs[$best] < ($question['auto_min_confidence'] ?? 0)) {
		$result['unsure'][] = $name;
	}
}
__MAIN__
// Example:
// $answer = __EXAMPLE__;
// echo json_encode($answer['output']);
'''

PHP_TEXT = r'''
function __FN__(string $input, string $host = 'http://localhost:8080', string $contractPath = __DIR__ . '/../decisions.json'): array
{
	$contract = __FN___contract($contractPath);
	$host = rtrim($host, '/');
	$template = $contract['prompt_template'];
	$result = ['output' => [], 'confidence' => [], 'unsure' => []];
	foreach ($contract['questions'] as $question) {
		[$head, $tail] = explode('{input}', $question['prompt'], 2);
		$prompt = $template['before'] . $head . $input . $tail . $template['after'];
		// Sent as token ids, so the server adds nothing of its own at the start.
		$ids = __FN___call($host . '/tokenize', ['content' => $prompt, 'add_special' => false, 'parse_special' => true])['tokens'];
		$read = fn (array $prefix, string $written) => __FN___next($host, array_merge($ids, $prefix));
		__FN___record($result, $question, __FN___probabilities($question, (float) $contract['temperature'], $read));
	}
	return $result;
}
'''

PHP_IMAGE = r'''
function __FN__(string $imagePath, string $text = '', string $host = 'http://localhost:8080', string $contractPath = __DIR__ . '/../decisions.json'): array
{
	$contract = __FN___contract($contractPath);
	$host = rtrim($host, '/');
	$template = $contract['prompt_template'];
	$image = file_get_contents($imagePath);
	if ($image === false) {
		throw new ModelReplyException("Could not read $imagePath");
	}
	$image = base64_encode($image);
	$marker = __FN___call($host . '/props')['media_marker'] ?? '';
	if ($marker === '') {
		throw new ModelReplyException('llama-server has no image support loaded: start it with --mmproj.');
	}
	$result = ['output' => [], 'confidence' => [], 'unsure' => []];
	foreach ($contract['questions'] as $question) {
		[$head, $tail] = explode('{input}', $question['prompt'], 2);
		$body = trim($text) !== '' ? $head . $text . $tail : $question['prompt_without_text'];
		$prompt = str_replace('{image}', $marker, $template['before']) . $body . $template['after'];
		$read = fn (array $prefix, string $written) => __FN___next($host, ['prompt_string' => $prompt . $written, 'multimodal_data' => [$image]]);
		__FN___record($result, $question, __FN___probabilities($question, (float) $contract['temperature'], $read));
	}
	return $result;
}
'''


def php_decision_client(name, serve, vision=False):
	fn = snake(name)
	return (
		PHP.replace("__MAIN__", PHP_IMAGE if vision else PHP_TEXT)
		.replace("__EXAMPLE__", f"{fn}('photo.jpg')" if vision else f"{fn}('Text to decide on')")
		.replace("__NAME__", name).replace("__SERVE__", serve).replace("__CONST__", fn.upper()).replace("__FN__", fn)
	)
