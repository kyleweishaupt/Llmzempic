import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("torch_index", Path(__file__).parents[1] / "tools" / "torch_index.py")
torch_index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(torch_index)

INDEX = "\n".join(
	f'<a href="/whl/{cu}/torch-{v}%2B{cu}-{py}-{py}-{plat}.whl#sha256=0">torch-{v}+{cu}-{py}-{py}-{plat}.whl</a><br/>'
	for v, cu, py, plat in [
		("2.11.0", "cu128", "cp312", "manylinux_2_28_x86_64"),
		("2.13.0", "cu129", "cp312", "manylinux_2_28_x86_64"),
		("2.14.1", "cu126", "cp312", "manylinux_2_28_x86_64"),
		("2.14.1", "cu130", "cp312", "manylinux_2_28_x86_64"),
		("2.15.0", "cu132", "cp312", "manylinux_2_28_x86_64"),
		("2.15.0", "cu134", "cp312", "manylinux_2_28_x86_64"),
		("2.16.0", "cu134", "cp313", "manylinux_2_28_x86_64"),
		("2.16.0", "cu134", "cp312", "win_amd64"),
		("2.16.0", "cu132", "cp312", "manylinux_2_28_aarch64"),
	]
)


def test_parses_nvidia_smi_csv():
	text = "580.82.07, 8.9\n580.82.07, 12.0\n[N/A], [N/A]\n\n"
	assert torch_index.parse_gpus(text) == [(580, 8.9), (580, 12.0)]


def test_newest_build_per_cuda_version_for_this_python_and_platform():
	builds = torch_index.newest_builds(INDEX, "cp312", "x86_64")
	assert builds == {"cu128": (2, 11, 0), "cu129": (2, 13, 0), "cu126": (2, 14, 1), "cu130": (2, 14, 1), "cu132": (2, 15, 0), "cu134": (2, 15, 0)}
	assert torch_index.newest_builds(INDEX, "cp312", "win_amd64") == {"cu134": (2, 16, 0)}
	assert torch_index.newest_builds(INDEX, "cp312", "aarch64") == {"cu132": (2, 16, 0)}


def test_newest_torch_the_gpus_and_driver_run():
	builds = torch_index.newest_builds(INDEX, "cp312", "x86_64")
	# Newest torch; of equally new builds, the oldest CUDA.
	assert torch_index.pick_index([(580, 8.6)], builds) == "cu132"
	assert torch_index.pick_index([(590, 12.0)], builds) == "cu132"
	# CUDA 13 needs Turing and driver 580: Pascal, Volta and older drivers get CUDA 12.
	assert torch_index.pick_index([(580, 6.1)], builds) == "cu126"
	assert torch_index.pick_index([(580, 8.9), (580, 7.0)], builds) == "cu126"
	assert torch_index.pick_index([(550, 8.6)], builds) == "cu126"
	# Blackwell needs CUDA 12.8 or later.
	assert torch_index.pick_index([(575, 12.0)], builds) == "cu129"


def test_anything_unreadable_keeps_the_earlier_default():
	assert torch_index.pick_index([], {"cu132": (2, 15, 0)}) == "cu128"
	assert torch_index.pick_index([(580, 8.6)], {}) == "cu128"
	assert torch_index.pick_index([(470, 8.6)], {"cu132": (2, 15, 0)}) == "cu128"
