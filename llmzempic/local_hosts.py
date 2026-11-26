"""Host-header check for servers that listen on this machine only.

A web page can point its own domain name at 127.0.0.1 (DNS rebinding) and then talk to a local server as a
same-origin page, so neither Origin nor Sec-Fetch-Site gives it away. Its requests still carry that domain in
the Host header: a server bound to a loopback address only answers requests addressed to a loopback name.
"""

import ipaddress

LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


def is_loopback(bind):
	"""True when a --host value only listens on this machine."""
	name = (bind or "").strip().strip("[]").lower()
	if name == "localhost":
		return True
	try:
		return ipaddress.ip_address(name).is_loopback
	except ValueError:
		return False


def allowed_hosts(bind, extra=()):
	"""Host names requests may use for a server bound to `bind`, plus `extra` ones (--allow-host, for a proxy
	or tunnel that forwards its own name), or None (no check) when it listens beyond this machine."""
	if not is_loopback(bind):
		return None
	# A bare IPv6 address has several colons and no port.
	names = (name.strip().strip("[]").lower() if name.count(":") > 1 and "]" not in name else request_host(name) for name in extra)
	return frozenset((*LOOPBACK_NAMES, bind.strip().strip("[]").lower(), *names))


def request_host(header):
	"""The host name in a Host header: no port, IPv6 brackets removed, lower case."""
	value = (header or "").strip().lower()
	if value.startswith("["):
		end = value.find("]")
		return value[1:end] if end > 0 else ""
	return value.split(":", 1)[0]


def host_allowed(header, allowed):
	return allowed is None or request_host(header) in allowed
