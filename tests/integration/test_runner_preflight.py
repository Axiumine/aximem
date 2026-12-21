# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The preflight that every job of the self-hosted CI runner starts with: the GPU memory and the Qdrant node."""

import http.server
import os
import threading

import pytest

from scripts.runner import preflight


class _Qdrant(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # the name http.server calls
        key = self.headers.get("api-key", "")
        status = {"good-key": 200, "old-key": 403}.get(key, 401) if self.path == "/collections" else 404
        self.send_response(status)
        self.end_headers()

    def log_message(self, *_):
        return


@pytest.fixture(name="qdrant_url")
def fixture_qdrant_url():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Qdrant)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_the_status_of_a_node_is_read_with_the_key_and_a_dead_port_is_an_error(qdrant_url):
    assert preflight.qdrant_status(qdrant_url, "good-key") == 200
    assert preflight.qdrant_status(qdrant_url, "old-key") == 403
    assert preflight.qdrant_status(qdrant_url, "other") == 401
    with pytest.raises(OSError, match=r"Connection refused|Errno"):
        preflight.qdrant_status("http://127.0.0.1:9", "good-key")
    with pytest.raises(OSError, match="not an http or https URL"):
        preflight.qdrant_status("file:///etc/passwd", "good-key")


def test_preflight_waits_for_memory_to_free_up_and_gives_up_with_the_last_reading():
    readings = iter([preflight.Gpu("card", 24000, free, 24000 - free) for free in (1600, 2000, 7000)])
    now = [0.0]
    naps = []

    def sleep(seconds):
        naps.append(seconds)
        now[0] += seconds

    enough, gpu = preflight.wait_for_memory(6144, 600, read=lambda: next(readings), sleep=sleep, clock=lambda: now[0])
    assert enough
    assert gpu.free == 7000
    assert naps == [preflight.POLL_SECONDS] * 2

    busy = preflight.Gpu("card", 24000, 1600, 22400)
    now[0] = 0.0
    enough, gpu = preflight.wait_for_memory(6144, 45, read=lambda: busy, sleep=sleep, clock=lambda: now[0])
    assert not enough
    assert gpu.free == 1600


def test_preflight_reads_the_card_from_nvidia_smi_and_reports_a_busy_card_with_who_holds_it(tmp_path, monkeypatch):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --query-gpu*) echo "NVIDIA RTX PRO 4000 Blackwell, 24467, 1605, 22862" ;;\n'
        '  --query-compute-apps*) echo "123, /opt/llama-server, 3698"; echo "456, python, 2726" ;;\n'
        "esac\n",
    )
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")

    assert preflight.read_gpu() == preflight.Gpu("NVIDIA RTX PRO 4000 Blackwell", 24467, 1605, 22862)
    assert preflight.holders() == ["pid 123 /opt/llama-server (3698 MiB)", "pid 456 python (2726 MiB)"]
    problems = preflight.check_gpu({"AXIMEM_CI_MIN_FREE_VRAM_MIB": "6144", "AXIMEM_CI_GPU_WAIT_SECONDS": "0"})
    assert len(problems) == 1
    assert "1605 MiB free of 24467 MiB" in problems[0]
    assert "llama-server" in problems[0]
    assert preflight.check_gpu({"AXIMEM_CI_MIN_FREE_VRAM_MIB": "1000", "AXIMEM_CI_GPU_WAIT_SECONDS": "0"}) == []


def test_preflight_main_fails_with_the_cause_and_succeeds_when_the_card_has_room(tmp_path, monkeypatch, capsys):
    smi = tmp_path / "nvidia-smi"
    smi.write_text('#!/bin/sh\ncase "$1" in --query-gpu*) echo "card, 24000, 20000, 4000" ;; esac\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    environment = {"AXIMEM_CI_GPU_WAIT_SECONDS": "0"}

    assert preflight.main(environment) == 0
    assert "the GPU has room" in capsys.readouterr().out
    assert preflight.main({**environment, "AXIMEM_CI_MIN_FREE_VRAM_MIB": "30000"}) == 1
    assert "the GPU is busy" in capsys.readouterr().err
