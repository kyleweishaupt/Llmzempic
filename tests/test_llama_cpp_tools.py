import os
import subprocess
import time
import zipfile

import pytest

from llmzempic import exporter


def converter(folder, version=None, age_days=0):
	folder.mkdir(parents=True)
	(folder / "convert_hf_to_gguf.py").write_text("# old", encoding="utf-8")
	if version:
		(folder / "VERSION").write_text(version, encoding="utf-8")
		then = time.time() - age_days * 86400
		os.utime(folder / "VERSION", (then, then))
	return folder


@pytest.fixture
def github(monkeypatch):
	calls = {"tag": 0, "download": []}

	def tag(headers):
		calls["tag"] += 1
		if isinstance(calls.get("latest"), Exception):
			raise calls["latest"]
		return calls["latest"]

	def download(dest, tag, headers):
		calls["download"].append(tag)
		if calls.get("fail"):
			raise OSError("connection reset")
		(dest / "VERSION").write_text(tag, encoding="utf-8")
		return dest

	monkeypatch.setattr(exporter, "latest_llama_cpp_tag", tag)
	monkeypatch.setattr(exporter, "download_llama_cpp", download)
	return calls


def test_recently_checked_or_hand_placed_converters_are_used_as_they_are(tmp_path, github):
	dest = converter(tmp_path / "tools" / "llama.cpp", "v0.7.0", age_days=1)
	assert exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools"}) == dest
	(dest / "VERSION").unlink()
	assert exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools"}) == dest
	own = converter(tmp_path / "mine")
	assert exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools", "llama_cpp_dir": str(own)}) == own
	assert github["tag"] == 0 and github["download"] == []


def test_an_old_download_is_updated_to_the_latest_release(tmp_path, github):
	dest = converter(tmp_path / "tools" / "llama.cpp", "v0.7.0", age_days=30)
	github["latest"] = "v0.7.0"
	assert exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools"}) == dest
	assert github["download"] == [] and time.time() - (dest / "VERSION").stat().st_mtime < 60
	os.utime(dest / "VERSION", (0, 0))
	github["latest"] = "v0.8.1"
	exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools"})
	assert github["download"] == ["v0.8.1"] and (dest / "VERSION").read_text(encoding="utf-8") == "v0.8.1"


def test_offline_exports_keep_the_converter_they_have(tmp_path, github):
	dest = converter(tmp_path / "tools" / "llama.cpp", "v0.7.0", age_days=30)
	github["latest"] = OSError("no network")
	assert exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools"}) == dest
	github["latest"], github["fail"] = "v0.8.1", True
	assert exporter.ensure_llama_cpp({"tools_dir": tmp_path / "tools"}) == dest
	assert (dest / "VERSION").read_text(encoding="utf-8") == "v0.7.0"
	github["latest"] = OSError("no network")
	with pytest.raises(OSError):
		exporter.ensure_llama_cpp({"tools_dir": tmp_path / "empty"})


def test_unpack_keeps_the_python_tools_only(tmp_path):
	archive = tmp_path / "release.zip"
	with zipfile.ZipFile(archive, "w") as z:
		z.writestr("llama.cpp-v0.8.1/convert_hf_to_gguf.py", "# new")
		z.writestr("llama.cpp-v0.8.1/conversion/qwen.py", "")
		z.writestr("llama.cpp-v0.8.1/gguf-py/gguf/__init__.py", "")
		z.writestr("llama.cpp-v0.8.1/src/llama.cpp", "")
	dest = converter(tmp_path / "tools" / "llama.cpp", "v0.7.0")
	exporter.unpack_llama_cpp(archive, dest, "v0.8.1")
	files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
	assert files == ["VERSION", "conversion/qwen.py", "convert_hf_to_gguf.py", "gguf-py/gguf/__init__.py"]
	assert (dest / "convert_hf_to_gguf.py").read_text(encoding="utf-8") == "# new"
	previous = tmp_path / "tools" / "llama.cpp.previous"
	assert (previous / "VERSION").read_text(encoding="utf-8") == "v0.7.0"


def test_a_failing_new_converter_falls_back_to_the_previous_release(tmp_path, monkeypatch):
	tools = tmp_path / "tools"
	current, previous = converter(tools / "llama.cpp", "v0.8.1"), converter(tools / "llama.cpp.previous", "v0.7.0")
	used, failing = [], {current}

	def convert(llama_dir, merged_dir, out_path, outtype, mmproj=False):
		used.append(llama_dir)
		if llama_dir in failing:
			raise subprocess.CalledProcessError(1, "convert_hf_to_gguf.py")

	monkeypatch.setattr(exporter, "convert_gguf", convert)
	assert exporter.convert_gguf_or_previous(current, tools, tmp_path / "merged", tmp_path / "m.gguf", "q8_0") == previous
	assert used == [current, previous]
	# A converter set in Settings has no previous release to fall back on.
	own = converter(tmp_path / "mine")
	failing.add(own)
	with pytest.raises(subprocess.CalledProcessError):
		exporter.convert_gguf_or_previous(own, tools, tmp_path / "merged", tmp_path / "m.gguf", "q8_0")
