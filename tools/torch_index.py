"""Prints the PyTorch wheel index for this machine's NVIDIA GPU; setup.sh and setup.cmd install torch from it.

PyTorch publishes one index per CUDA version and stops updating each after a while (cu128 ends at torch
2.11), so a fixed choice goes stale. This reads PyTorch's index of every build, keeps the CUDA versions the
GPUs and driver can run, and picks the one with the newest torch for this Python and platform (on a tie, the
oldest CUDA version):

- CUDA 13 needs driver 580 or later and a Turing (compute capability 7.5) or newer GPU;
- CUDA 12 needs driver 525 or later; its builds before 12.8 don't run on Blackwell (compute capability 10+),
  and from 12.8 on they leave out Maxwell and Pascal (below 7.0).

Standard library only (it runs before anything is installed), and it never fails: when nvidia-smi or the
index can't be read it prints cu128, the earlier fixed choice.
"""

import platform
import re
import subprocess
import sys
import urllib.request

BASE = "https://download.pytorch.org/whl/"
FALLBACK = "cu128"
WHEEL = re.compile(r"torch-(\d+)\.(\d+)\.(\d+)(?:\+|%2B)(cu\d+)-(cp\d+)-(cp\d+t?)-([A-Za-z0-9_.]+?)\.whl")


def parse_gpus(text):
	"""[(driver major version, compute capability)] from `nvidia-smi --query-gpu=driver_version,compute_cap
	--format=csv,noheader` output; unreadable lines are left out."""
	gpus = []
	for line in text.splitlines():
		parts = [p.strip() for p in line.split(",")]
		if len(parts) != 2:
			continue
		try:
			gpus.append((int(parts[0].split(".")[0]), float(parts[1])))
		except ValueError:
			continue
	return gpus


def platform_suffix():
	return "win_amd64" if sys.platform == "win32" else platform.machine().lower()


def newest_builds(html, python_tag, plat):
	"""{CUDA variant ("cu130"): newest torch version (major, minor, patch)} among wheels for this Python tag
	(cp312) and platform (win_amd64, or the Linux machine: x86_64, aarch64)."""
	builds = {}
	for major, minor, patch, variant, py, abi, tag in WHEEL.findall(html):
		if py != python_tag or abi != python_tag:
			continue
		if not (tag == plat if plat == "win_amd64" else tag.startswith("manylinux") and tag.endswith(plat)):
			continue
		version = (int(major), int(minor), int(patch))
		builds[variant] = max(builds.get(variant, version), version)
	return builds


def runs(variant, driver, oldest, newest):
	"""Whether a CUDA variant's builds run on these GPUs (lowest and highest compute capability) and driver."""
	cuda_major, cuda_minor = divmod(int(variant[2:]), 10)
	if cuda_major == 13:
		return driver >= 580 and oldest >= 7.5
	if cuda_major == 12:
		return driver >= 525 and (oldest >= 7.0 if cuda_minor >= 8 else newest < 10)
	return False


def pick_index(gpus, builds):
	if not gpus or not builds:
		return FALLBACK
	driver = min(d for d, _ in gpus)
	oldest, newest = min(c for _, c in gpus), max(c for _, c in gpus)
	usable = [v for v in builds if runs(v, driver, oldest, newest)]
	if not usable:
		return FALLBACK
	return max(usable, key=lambda v: (builds[v], -int(v[2:])))


def main():
	try:
		gpus = parse_gpus(subprocess.run(
			["nvidia-smi", "--query-gpu=driver_version,compute_cap", "--format=csv,noheader"],
			capture_output=True, text=True, timeout=30,
		).stdout)
		builds = {}
		if gpus:
			request = urllib.request.Request(BASE + "torch/", headers={"User-Agent": "llmzempic-setup"})
			with urllib.request.urlopen(request, timeout=60) as response:
				html = response.read().decode("utf-8", "replace")
			builds = newest_builds(html, f"cp{sys.version_info.major}{sys.version_info.minor}", platform_suffix())
		index = pick_index(gpus, builds)
	except Exception:
		index = FALLBACK
	print(BASE + index)


if __name__ == "__main__":
	main()
