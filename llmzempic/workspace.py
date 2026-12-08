"""On-disk layout: <workspace>/projects/<id>/{project.json, examples.db, images/, runs/<run id>/...}
and <workspace>/datasets/<id>/ for reference data sets."""

import copy
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from .example_store import ExampleStore
from .fileio import read_json, write_json
from .images import remove_orphans
from .schema_tools import get_template

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")

DEFAULT_TRAINING = {
	"preset": "balanced",
	"epochs": 3,
	"learning_rate": 2e-4,
	"lora_r": 16,
	"lora_alpha": 32,
	"lora_dropout": 0.0,
	"batch_size": 4,
	"grad_accum": 2,
	"max_seq_length": 0,
	"eval_fraction": 0.1,
	"eval_max": 300,
	"max_examples": 0,
	"quantization": "auto",
	"accelerator": "auto",
	"seed": 42,
	# Decision models only: weight of the KL anchor that keeps the tuned model's language close to the base,
	# and the loss: "listwise" adds a cross-entropy over each question's options to the token loss.
	"kl_weight": 0.1,
	"decision_loss": "listwise",
	# Also score the base model generating JSON on the held-out examples (slower; the usual approach's baseline).
	"compare_generation": False,
}

PRESETS = {
	"quick": {"epochs": 2, "learning_rate": 3e-4, "lora_r": 8, "lora_alpha": 16},
	"balanced": {"epochs": 3, "learning_rate": 2e-4, "lora_r": 16, "lora_alpha": 32},
	"thorough": {"epochs": 5, "learning_rate": 1e-4, "lora_r": 32, "lora_alpha": 64},
}

# The generator is any OpenAI-compatible chat endpoint used to write synthetic examples (Ollama by default).
DEFAULT_SETTINGS = {"hf_token": "", "llama_cpp_dir": "", "generator_url": "http://localhost:11434/v1", "generator_model": "", "generator_key": ""}

# One ExampleStore per project folder for the life of the process: opening one migrates and tidies.
_stores = {}
_stores_lock = threading.Lock()


def default_workspace():
	env = os.environ.get("LLMZEMPIC_HOME")
	return Path(env).expanduser() if env else Path.home() / "Llmzempic"


def slugify(name):
	slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
	return slug[:60] or "project"


def default_config(name="", template_id=None):
	"""A new project's settings. Only a starting point chosen by name sets the answer mode: everything else
	(loading a stored project, importing a package, a copy) is JSON unless its own config says otherwise, so
	projects saved before answer modes existed never change kind."""
	template = get_template(template_id)
	input_kind = template.get("input_kind", "text")
	return {
		"name": name,
		"base_model": recommended_model(input_kind),
		"input_kind": input_kind,
		"instructions": template["instructions"],
		"schema": copy.deepcopy(template["schema"]),
		"include_schema_in_prompt": True,
		"answer_mode": template["answer_mode"] if template_id else "json",
		"training": dict(DEFAULT_TRAINING),
	}


class Project:
	def __init__(self, path):
		self.path = Path(path)
		self.id = self.path.name

	@property
	def config_path(self):
		return self.path / "project.json"

	@property
	def examples_path(self):
		return self.path / "examples.db"

	@property
	def runs_dir(self):
		return self.path / "runs"

	@property
	def images_dir(self):
		return self.path / "images"

	def load_config(self):
		stored = read_json(self.config_path, {}) or {}
		config = default_config(stored.get("name") or self.id)
		config.update({k: v for k, v in stored.items() if k != "training"})
		config["training"].update(stored.get("training") or {})
		return config

	def save_config(self, config):
		current = self.load_config()
		current.update({k: v for k, v in config.items() if k != "training"})
		current["training"].update(config.get("training") or {})
		current["updated"] = time.time()
		write_json(self.config_path, current)
		return current

	def examples(self):
		key = str(self.path.resolve())
		with _stores_lock:
			store = _stores.get(key)
			if store is None:
				store = ExampleStore(self.examples_path)
				remove_orphans(self.images_dir, store.referenced_images())
				_stores[key] = store
		return store

	def run_path(self, run_id):
		if not SAFE_ID.match(run_id or ""):
			raise KeyError(run_id)
		path = self.runs_dir / run_id
		if not path.is_dir():
			raise KeyError(run_id)
		return path

	def run_ids(self):
		if not self.runs_dir.exists():
			return []
		return sorted((p.name for p in self.runs_dir.iterdir() if p.is_dir()), reverse=True)

	def new_run_dir(self):
		base = time.strftime("%Y%m%d-%H%M%S")
		run_id, n = base, 1
		while (self.runs_dir / run_id).exists():
			n += 1
			run_id = f"{base}-{n}"
		path = self.runs_dir / run_id
		path.mkdir(parents=True)
		return path


class Workspace:
	def __init__(self, root=None):
		self.root = Path(root or default_workspace()).expanduser().resolve()
		self.projects_dir = self.root / "projects"
		self.tools_dir = self.root / "tools"
		self.projects_dir.mkdir(parents=True, exist_ok=True)

	@property
	def settings_path(self):
		return self.root / "settings.json"

	@property
	def library(self):
		from .datasets import Library  # datasets imports this module for ids
		return Library(self.root / "datasets")

	def load_settings(self):
		settings = dict(DEFAULT_SETTINGS)
		settings.update(read_json(self.settings_path, {}) or {})
		return settings

	def save_settings(self, values):
		settings = self.load_settings()
		settings.update({k: v for k, v in values.items() if k in DEFAULT_SETTINGS and v is not None})
		write_json(self.settings_path, settings)
		return settings

	def projects(self):
		return [Project(p) for p in sorted(self.projects_dir.iterdir()) if (p / "project.json").exists()]

	def get(self, project_id):
		if not SAFE_ID.match(project_id or ""):
			raise KeyError(project_id)
		path = self.projects_dir / project_id
		if not (path / "project.json").exists():
			raise KeyError(project_id)
		return Project(path)

	def resolve(self, name_or_path):
		"""Find a project by id, by display name, or by a path to its folder."""
		path = Path(name_or_path).expanduser()
		if (path / "project.json").exists():
			return Project(path.resolve())
		for project in self.projects():
			if project.id == name_or_path or project.load_config().get("name") == name_or_path:
				return project
		raise KeyError(name_or_path)

	def create(self, name, template_id=None):
		slug = slugify(name)
		project_id, n = slug, 1
		while (self.projects_dir / project_id).exists():
			n += 1
			project_id = f"{slug}-{n}"
		path = self.projects_dir / project_id
		path.mkdir(parents=True)
		project = Project(path)
		write_json(project.config_path, {**default_config(name, template_id), "created": time.time()})
		return project

	def delete(self, project_id):
		project = self.get(project_id)
		with _stores_lock:
			_stores.pop(str(project.path.resolve()), None)
		shutil.rmtree(project.path)


def load_catalog():
	with open(Path(__file__).with_name("catalog.json"), "r", encoding="utf-8") as f:
		return json.load(f)["models"]


def recommended_model(input_kind="text"):
	vision = input_kind == "image"
	models = [m for m in load_catalog() if bool(m.get("vision")) == vision] or load_catalog()
	return next((m["id"] for m in models if m.get("recommended")), models[0]["id"])


def catalog_entry(model_id):
	for model in load_catalog():
		if model["id"] == model_id:
			return model
	return None
