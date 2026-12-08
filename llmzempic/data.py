"""Importing and normalizing fine-tuning examples ({"input": text, "output": structured value})."""

import csv
import io
import json
import posixpath
import uuid
import zipfile
import zlib
from xml.etree import ElementTree

from .images import IMAGE_NAME
from .schema_tools import coerce_value

# Inputs can be whole documents; the default limit (131,072 characters) is far too small. 2**31 - 1
# because the limit is a C long, which is 32 bits on Windows.
csv.field_size_limit(2**31 - 1)

INPUT_KEYS = ("input", "prompt", "text", "question", "document", "content", "instruction")
OUTPUT_KEYS = ("output", "completion", "response", "answer", "expected", "target")
# Columns that name an image file in a spreadsheet of answers (schema fields of the same name win).
FILE_KEYS = ("image", "file", "filename", "file_name", "image_file", "path")
# Spreadsheet formats that can't be read, so the user hears what to do instead of seeing garbled lines.
OTHER_SHEETS = (".xls", ".ods", ".numbers")
# Declared size of one part of an .xlsx file; anything bigger is a zip bomb, not a spreadsheet.
MAX_XLSX_PART = 256 * 1024 * 1024


class InvalidExample(ValueError):
	"""An example that can't be stored as given."""


class UnreadableFile(ValueError):
	"""A file that can't be read at all. Raised, not warned about: an import that kept the rows read
	before it would commit a truncated file (and "replace" would drop the rest of the examples)."""


def image_name(value):
	# Only names of uploaded images: anything else could point at any file on disk.
	name = str(value)
	if not IMAGE_NAME.match(name):
		raise InvalidExample(f"image {name[:60]!r} isn't the name of an uploaded image")
	return name


def new_id():
	return uuid.uuid4().hex[:10]


def parse_output(value):
	"""Expected outputs may arrive as JSON text; decode them so they can be validated."""
	if isinstance(value, str):
		text = value.strip()
		if text[:1] in ("{", "[", '"') or text in ("true", "false", "null"):
			try:
				return json.loads(text)
			except ValueError:
				pass
	return value


def normalize_example(example):
	row = {
		"id": str(example.get("id") or new_id()),
		"input": "" if example.get("input") is None else str(example.get("input")),
		"output": parse_output(example.get("output")),
	}
	if example.get("image"):
		row["image"] = image_name(example["image"])
	return row


def _pick(record, keys):
	lowered = {k.lower(): k for k in record}
	for key in keys:
		if key in lowered:
			return lowered[key]
	return None


def _props(schema):
	props = schema.get("properties") if isinstance(schema, dict) else None
	return props if isinstance(props, dict) else {}


def _one_field(output, props):
	"""A bare answer ("yes") when the schema has a single field is that field's value."""
	if len(props) != 1 or output is None or isinstance(output, dict):
		return output
	[(name, prop)] = props.items()
	return {name: coerce_value(output, prop) if isinstance(output, str) else output}


def _record_parts(record, schema, image_keys=("image",), skip_blank=False):
	"""Split one imported record into (input key, image key, output key, output); the output key is None
	when the other columns make up the output. skip_blank leaves empty cells out."""
	props = _props(schema)
	input_key = _pick(record, INPUT_KEYS)
	image_key = _pick(record, image_keys)
	output_key = _pick(record, OUTPUT_KEYS)
	output = parse_output(record[output_key]) if output_key is not None else None
	if output_key is not None and output_key in props and not isinstance(output, dict):
		output_key = None  # an "answer" column that is one of the schema's fields, not the whole output
	if output_key is not None:
		if skip_blank and output in ("", None):
			return input_key, image_key, output_key, {}
		return input_key, image_key, output_key, _one_field(output, props)
	# Remaining columns become the output object, typed by the schema (handy for CSV label columns).
	output = {}
	for key, value in record.items():
		if key in (input_key, image_key, "id") or (skip_blank and value in ("", None)):
			continue
		output[key] = coerce_value(value, props.get(key)) if isinstance(value, str) else value
	return input_key, image_key, None, output


def _from_record(record, schema):
	if isinstance(record.get("messages"), list):
		user = [m.get("content", "") for m in record["messages"] if m.get("role") == "user"]
		assistant = [m.get("content", "") for m in record["messages"] if m.get("role") == "assistant"]
		if not user or not assistant:
			raise ValueError("messages need a user and an assistant turn")
		return {"input": user[-1], "output": parse_output(assistant[-1])}
	input_key, image_key, output_key, output = _record_parts(record, schema)
	if input_key is None and image_key is None:
		raise ValueError(f"no input field (expected one of: {', '.join(INPUT_KEYS)})")
	if output_key is None and not output:
		raise ValueError("no output field or output columns")
	image = record[image_key] if image_key and record[image_key] else None
	if image is not None and not IMAGE_NAME.match(str(image)):
		raise ValueError(f"image {str(image)[:60]!r} isn't the name of an uploaded image (to match image files by name, "
			"choose them with Add images and load this spreadsheet there)")
	return {"input": record[input_key] if input_key else "", "output": output, "image": image}


def _col(ref):
	"""Zero-based column of a cell reference such as "AB12"."""
	n = 0
	for ch in ref:
		if not ch.isalpha():
			break
		n = n * 26 + ord(ch.upper()) - 64
	return n - 1


def _local(tag):
	return tag.rsplit("}", 1)[-1]


def _xlsx_open(zf, name):
	info = zf.getinfo(name)
	if info.file_size > MAX_XLSX_PART:
		raise UnreadableFile("The spreadsheet is too big.")
	return zf.open(info)


def _xlsx_text(el):
	"""Text of a shared or inline string, skipping phonetic hints (<rPh>)."""
	parts = []
	for child in el:
		tag = _local(child.tag)
		if tag == "t":
			parts.append(child.text or "")
		elif tag == "r":
			parts.extend(t.text or "" for t in child if _local(t.tag) == "t")
	return "".join(parts)


def _xlsx_target(target):
	return target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))


def _xlsx_parts(zf):
	"""Paths of the workbook's first sheet and of its shared strings."""
	sheet_path, shared_path = "xl/worksheets/sheet1.xml", "xl/sharedStrings.xml"
	try:
		with _xlsx_open(zf, "xl/workbook.xml") as f:
			sheet = next((el for _, el in ElementTree.iterparse(f) if _local(el.tag) == "sheet"), None)
		rid = next((v for k, v in sheet.attrib.items() if _local(k) == "id"), None) if sheet is not None else None
		with _xlsx_open(zf, "xl/_rels/workbook.xml.rels") as f:
			for _, el in ElementTree.iterparse(f):
				if _local(el.tag) != "Relationship":
					continue
				if el.get("Id") == rid:
					sheet_path = _xlsx_target(el.get("Target", ""))
				elif el.get("Type", "").endswith("/sharedStrings"):
					shared_path = _xlsx_target(el.get("Target", ""))
	except KeyError:
		pass
	return sheet_path, shared_path


def _xlsx_value(cell, shared):
	kind = cell.get("t", "n")
	if kind == "inlineStr":
		return next((_xlsx_text(c) for c in cell if _local(c.tag) == "is"), "")
	raw = next((c.text or "" for c in cell if _local(c.tag) == "v"), "")
	if kind == "s":
		return shared[int(raw)] if raw.isdigit() and int(raw) < len(shared) else ""
	if kind == "b":
		return "true" if raw == "1" else "false"
	if kind == "e":
		return ""
	if kind == "n" and raw:
		try:
			number = float(raw)
		except ValueError:
			return raw
		return str(int(number)) if number.is_integer() and abs(number) < 1e15 else repr(number)
	return raw


def _xlsx_records(path):
	"""Rows of an .xlsx file's first sheet as dicts keyed by the first row, like csv.DictReader."""
	with zipfile.ZipFile(path) as zf:
		sheet_path, shared_path = _xlsx_parts(zf)
		shared = []
		if shared_path in zf.namelist():
			with _xlsx_open(zf, shared_path) as f:
				for _, el in ElementTree.iterparse(f):
					if _local(el.tag) == "si":
						shared.append(_xlsx_text(el))
						el.clear()
		headers, number = None, 0
		with _xlsx_open(zf, sheet_path) as f:
			for _, row in ElementTree.iterparse(f):
				if _local(row.tag) != "row":
					continue
				number += 1
				cells, col = {}, 0
				for cell in row:
					if _local(cell.tag) == "c":
						col = _col(cell.get("r")) if cell.get("r") else col
						cells[col] = _xlsx_value(cell, shared)
						col += 1
				line = int(row.get("r")) if (row.get("r") or "").isdigit() else number
				row.clear()
				if not any(v.strip() for v in cells.values()):
					continue
				if headers is None:
					headers = {c: v.strip() for c, v in cells.items() if v.strip()}
				else:
					yield line, {name: cells.get(c, "") for c, name in headers.items()}, None


def _open_records(path, name):
	"""Yield (line number, parsed record or None, error or None) from a file on disk; UnreadableFile
	when the file as a whole can't be read."""
	name = name.lower()
	if name.endswith(".xlsx"):
		try:
			yield from _xlsx_records(path)
		except (zipfile.BadZipFile, ElementTree.ParseError, KeyError, RuntimeError, NotImplementedError, EOFError, OSError, zlib.error):
			raise UnreadableFile("This isn't a readable .xlsx file: save it again as .xlsx or CSV.") from None
		return
	if name.endswith(OTHER_SHEETS):
		raise UnreadableFile("This spreadsheet format can't be read: save it as .xlsx or CSV.")
	try:
		with open(path, "r", encoding="utf-8-sig", newline="") as f:
			yield from _raw_records(f, name)
	except UnicodeDecodeError:
		raise UnreadableFile("The file isn't UTF-8 text: save it as \"CSV UTF-8\" or .xlsx.") from None


def _raw_records(f, name):
	"""Yield (line number, parsed record or None, error or None) from an open text file."""
	if name.endswith((".csv", ".tsv")):
		reader = csv.DictReader(f, dialect="excel-tab" if name.endswith(".tsv") else "excel")
		for record in reader:
			yield reader.line_num, dict(record), None
		return
	start = f.read(4096)
	f.seek(0)
	if start.lstrip("﻿ \t\r\n").startswith("["):
		try:
			records = json.load(f)
		except json.JSONDecodeError as e:
			yield e.lineno, None, f"not valid JSON ({e.msg})"
			return
		for i, record in enumerate(records, start=1):
			yield i, record, None
		return
	for i, line in enumerate(f, start=1):
		line = line.lstrip("﻿").strip()
		if not line:
			continue
		try:
			yield i, json.loads(line), None
		except ValueError as e:
			yield i, None, f"not valid JSON ({e.msg})"


def _examples(records, schema):
	for where, record, error in records:
		if error is None and not isinstance(record, dict):
			error = "expected an object"
		if error is None:
			try:
				example = _from_record(record, schema)
				record_id = record.get(_pick(record, ("id",)) or "id")
				if record_id not in (None, ""):
					example["id"] = str(record_id)
				yield where, example, None
				continue
			except ValueError as e:
				error = str(e)
		yield where, None, f"Line {where}: {error}"


def iter_records(path, filename, schema=None):
	"""Stream examples from a JSONL, JSON array, CSV/TSV or .xlsx file. Yields (line number, example or
	None, warning or None); a bad line becomes a warning and never stops the import, a file that can't
	be read raises UnreadableFile."""
	yield from _examples(_open_records(path, filename or ""), schema)


def parse_examples(text, filename="", schema=None):
	"""Parse JSONL, a JSON array, or CSV/TSV text into examples. Returns (examples, warnings)."""
	examples, warnings = [], []
	for _, example, warning in _examples(_raw_records(io.StringIO(text.lstrip("﻿"), newline=""), (filename or "").lower()), schema):
		if example is not None:
			examples.append(normalize_example(example))
		else:
			warnings.append(warning)
	return examples, warnings


def _fit_labels(output, props):
	"""Keep yes/no and option answers only when they are one of the field's values (options match
	whatever their case). Returns the problems with the ones that were dropped."""
	problems = []
	for key in list(output):
		prop, value = props.get(key) or {}, output[key]
		types = prop.get("type") if isinstance(prop.get("type"), list) else [prop.get("type")]
		if value == "" or (value is None and "null" not in types and None not in (prop.get("enum") or [])):
			del output[key]  # a blank cell: left for the user to answer
		elif isinstance(prop.get("enum"), list) and value not in prop["enum"]:
			match = [o for o in prop["enum"] if isinstance(o, str) and isinstance(value, str) and o.casefold() == value.strip().casefold()]
			if match:
				output[key] = match[0]
			else:
				del output[key]
				problems.append(f"{json.dumps(value, ensure_ascii=False)} isn't one of the options for {key} ({', '.join(map(str, prop['enum']))})")
		elif "boolean" in types and not isinstance(value, bool) and not (value is None and "null" in types):
			del output[key]
			problems.append(f"{json.dumps(value, ensure_ascii=False)} isn't a yes/no answer for {key}")
	return problems


def answer_sheet(path, filename, schema):
	"""Read a spreadsheet that lists image files with their answers. Files are named as the user has
	them (a file name, or a path), and are matched to the chosen images in the browser. Blank cells
	leave a field unanswered, and so do yes/no or option values that don't fit (with a warning).
	Returns (rows of {"line", "file", "input", "output"}, warnings)."""
	props = _props(schema)
	file_keys = [k for k in FILE_KEYS if k not in props]
	rows, warnings, ignored = [], [], set()
	for where, record, error in _open_records(path, filename or ""):
		if error is None and not isinstance(record, dict):
			error = "expected an object"
		if error is not None:
			warnings.append(f"Line {where}: {error}")
			continue
		input_key, file_key, _, output = _record_parts(record, schema, file_keys, skip_blank=True)
		if file_key is None:
			warnings.append(f"Line {where}: no column naming the image files (expected one of: {', '.join(file_keys)})")
			break  # every row would say the same
		if not str(record[file_key] or "").strip():
			continue  # a row without a file name, such as notes or a total
		if isinstance(output, dict) and props:
			ignored.update(k for k in output if k not in props)
			output = {k: v for k, v in output.items() if k in props}
			warnings.extend(f"Line {where}: {p}" for p in _fit_labels(output, props))
		text = record[input_key] if input_key else ""
		rows.append({"line": where, "file": str(record[file_key]).strip(), "input": "" if text is None else str(text), "output": output})
	if ignored:
		warnings.insert(0, f"Ignored columns that aren't fields of the answer: {', '.join(sorted(ignored))}")
	return rows, warnings
