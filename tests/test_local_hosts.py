from fastapi.testclient import TestClient

from llmzempic.decision_engine import DecisionModel
from llmzempic.decision_server import create_decision_app
from llmzempic.local_hosts import allowed_hosts, host_allowed, request_host
from llmzempic.server import create_app
from llmzempic.workspace import Workspace
from test_decisions import QUESTIONS, FakeReader
from test_server import StubHardware, StubJobs


def test_only_loopback_binds_restrict_host_names():
	assert allowed_hosts("0.0.0.0") is None and allowed_hosts("192.168.1.20") is None and allowed_hosts("::") is None
	for bind in ("127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"):
		assert {"localhost", "127.0.0.1", "::1"} <= allowed_hosts(bind)
	assert "127.0.0.2" in allowed_hosts("127.0.0.2")
	# --allow-host adds names (a proxy's or tunnel's), with or without a port.
	extra = allowed_hosts("127.0.0.1", ["LLM.example.com", "box.tail1234.ts.net:443", "fd00::5", "[fd00::6]:7870"])
	assert {"llm.example.com", "box.tail1234.ts.net", "fd00::5", "fd00::6"} <= extra
	assert allowed_hosts("0.0.0.0", ["llm.example.com"]) is None


def test_host_header_parsing():
	assert request_host("LocalHost:7870") == "localhost"
	assert request_host("[::1]:7870") == "::1" and request_host("[::1]") == "::1"
	assert request_host("127.0.0.1") == "127.0.0.1"
	assert request_host(None) == "" and request_host("[broken") == ""
	local = allowed_hosts("127.0.0.1")
	assert host_allowed("localhost:7870", local) and host_allowed("[::1]:7870", local)
	assert not host_allowed("attacker.example:7870", local) and not host_allowed(None, local)
	assert host_allowed("attacker.example", None)


def test_ui_refuses_rebound_host_names(tmp_path):
	app = create_app(Workspace(tmp_path / "ws"), StubJobs(), StubHardware(), allowed_hosts=allowed_hosts("127.0.0.1"))
	client = TestClient(app, base_url="http://localhost:7870")
	assert client.get("/api/settings").status_code == 200
	assert client.get("/api/settings", headers={"Host": "127.0.0.1:7870"}).status_code == 200
	# Same-origin as far as the browser knows, but addressed to the attacker's domain.
	rebound = {"Host": "attacker.example:7870", "Origin": "http://attacker.example:7870"}
	assert client.get("/api/settings", headers=rebound).status_code == 403
	refused = client.put("/api/settings", json={"llama_cpp_dir": "/tmp/x"}, headers=rebound)
	assert refused.status_code == 403 and "--allow-host" in refused.json()["detail"]
	proxied = create_app(Workspace(tmp_path / "ws"), StubJobs(), StubHardware(), allowed_hosts=allowed_hosts("127.0.0.1", ["llm.example.com"]))
	assert TestClient(proxied, base_url="https://llm.example.com").get("/api/settings").status_code == 200


def test_decision_server_refuses_rebound_host_names():
	model = DecisionModel(FakeReader(), "triage", QUESTIONS)
	app = create_decision_app(model, allowed_hosts=allowed_hosts("127.0.0.1"))
	client = TestClient(app, base_url="http://localhost:7871")
	assert client.get("/health").status_code == 200
	res = client.post("/v1/decisions", json={"input": "x"}, headers={"Host": "attacker.example:7871"})
	assert res.status_code == 403 and "host" in res.json()["error"]["message"]

