"""Run only under xvfb-run -a -s '-screen 0 1600x1000x24' from repository root."""

import argparse
import base64
import json
import os
import secrets
import subprocess
import tempfile
import threading
import time
import tomllib
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image, ImageDraw, ImageGrab

cfg = tomllib.loads(Path("opendive.toml").read_text())["inference"]
models = {
    "inkling": "inkling-2-mini-iq4_nl-512k",
    "pi": cfg["model"],
    "fn": "qwen3.8-flash-next-iq3_s-256k",
}
reference = Path(__file__).with_name("reference.png")
example = {
    "type": "image_url",
    "image_url": {
        "url": "data:image/png;base64,"
        + base64.b64encode(reference.read_bytes()).decode()
    },
}
task = "turn it into a rocket"
copy = (
    " Replicate the rocket drawing in the reference image, ignoring the surrounding UI."
)


def infer(data):
    if data["model"] == models["inkling"]:
        data["reasoning_effort"] = "none"
        data["chat_template_kwargs"] = {"enable_thinking": False}
    key = Path(cfg["key_file"]).expanduser().read_text().strip()
    req = urllib.request.Request(
        cfg["url"] + "/chat/completions",
        json.dumps(data).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    try:
        with urllib.request.urlopen(req, timeout=150) as resp:
            result = json.load(resp)
    except urllib.error.HTTPError as error:
        print(error.code, error.read(500), flush=True)
        raise
    assert result["model"] == data["model"]
    print(
        result["model"],
        result["choices"][0]["finish_reason"],
        result.get("usage"),
        flush=True,
    )
    return result


def plan(model, use_ref, dest):
    prompt = (
        "Canvas is 1600x1000 pixels. A circle of radius 100 pixels already exists at "
        "(800,540). Turn it into a rocket."
        + (copy if use_ref else "")
        + " Give the complete drawing as a list of additional pen strokes. Each stroke "
        "is a list of 2 to 32 integer [x,y] points. Coordinates normalized separately "
        "from 0 to 1000 across width and height from top left. Straight lines connect "
        "successive points. Do not redraw the existing circle."
    )
    point = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": 1000},
        "minItems": 2,
        "maxItems": 2,
    }
    paths = {
        "type": "array",
        "minItems": 1,
        "maxItems": 12,
        "items": {"type": "array", "items": point, "minItems": 2, "maxItems": 32},
    }
    schema = {
        "type": "object",
        "properties": {"paths": paths},
        "required": ["paths"],
        "additionalProperties": False,
    }
    response = infer(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": 2048,
            "reasoning_effort": "off",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}]
                    + ([example] if use_ref else []),
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "drawing", "schema": schema},
            },
        }
    )
    strokes = json.loads(response["choices"][0]["message"]["content"])["paths"]
    dest.with_suffix(".json").write_text(json.dumps(strokes))
    im = Image.new("RGB", (1600, 1000), "white")
    pen = ImageDraw.Draw(im)
    pen.ellipse((700, 440, 900, 640), outline="black", width=3)
    for stroke in strokes:
        pen.line(
            [(round(x * 1.599), round(y * 0.999)) for x, y in stroke],
            fill="black",
            width=3,
        )
    im.thumbnail((960, 540))
    im.save(dest.with_suffix(".png"))
    return strokes


class Bridge(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if (
            self.path != "/v1/chat/completions"
            or self.headers.get("Authorization") != "Bearer " + self.server.token
        ):
            return self.send_error(403)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            if self.server.queue is not None:
                # Replay only. No model judgment is requested or scored here.
                if self.server.queue:
                    result = self.server.queue.pop(0)
                elif (
                    "state"
                    in body["response_format"]["json_schema"]["schema"]["properties"]
                ):
                    result = {
                        "state": "complete",
                        "missing": [],
                        "evidence": "End of scripted inputs",
                    }
                else:
                    result = {"action": "done", "text": "End of scripted inputs"}
                payload = {
                    "model": body["model"],
                    "choices": [{"message": {"content": json.dumps(result)}}],
                }
            else:
                if self.server.agent_tokens:
                    body["max_tokens"] = self.server.agent_tokens
                if self.server.use_ref:
                    msg = body["messages"][-1]["content"]
                    msg[:0] = [
                        {"type": "text", "text": "Reference example only."},
                        example,
                        {
                            "type": "text",
                            "text": "Current desktop follows. Act only here.",
                        },
                    ]
                payload = infer(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            self.send_error(502, str(exc))


def desktop(server, model, use_ref, dest, strokes=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        config = Path(tmp) / "run.toml"
        profile = (
            Path("opendive.toml")
            .read_text()
            .replace(cfg["url"], f"http://127.0.0.1:{server.server_port}/v1")
        )
        profile = profile.replace(cfg["model"], model).replace(
            "key_file = ", 'key_env = "TRIAL_TOKEN" # '
        )
        for item in ["instructions.md", "skills/editing.md"]:
            profile = profile.replace(item, str(Path(item).resolve()))
        config.write_text(profile.replace("[inference]", "[inference]\ntimeout = 160"))
        chrome = subprocess.Popen(
            [
                "google-chrome",
                "--user-data-dir=" + tmp + "/chrome",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-dev-shm-usage",
                "--window-size=1600,1000",
                "--window-position=0,0",
                "https://excalidraw.com/",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def run(queue, instruction):
            server.queue = queue
            server.use_ref = use_ref
            return subprocess.run(
                [
                    "target/release/opendive",
                    "--config",
                    config,
                    "run",
                    "--delay",
                    "0",
                    "--task",
                    instruction,
                ],
                env=dict(os.environ, OPENDIVE_TRACE="1", TRIAL_TOKEN=server.token),
                check=False,
                timeout=300,
            )

        try:
            time.sleep(6)
            assert b"Excalidraw" in subprocess.check_output(
                ["xwininfo", "-root", "-tree"]
            )
            run(
                [
                    {"action": "click", "x": 475, "y": 125},
                    {"action": "shape_drag", "x": 500, "y": 540, "radius": 100},
                ],
                "draw one circle",
            ).check_returncode()

            def snap(suffix):
                im = ImageGrab.grab()
                im.thumbnail((960, 540))
                im.save(str(dest) + suffix + ".png")

            snap("-start")
            if strokes is None:
                rc = run(None, task + (copy if use_ref else ""))
            else:
                rc = run(
                    [{"action": "click", "x": 550, "y": 125}]
                    + [{"action": "stroke", "points": s} for s in strokes],
                    "Replay the supplied strokes.",
                )
            snap("")
            rc.check_returncode()
        finally:
            chrome.terminate()
            chrome.wait(timeout=10)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("model", choices=models)
    args.add_argument("out", type=Path)
    args.add_argument("--only", choices=["plan", "agent", "replay"])
    args.add_argument("--agent-tokens", type=int)
    args.add_argument("--ref-only", action="store_true")
    opt = args.parse_args()
    assert "xvfb-run" in os.environ.get("XAUTHORITY", "") and ImageGrab.grab().size == (
        1600,
        1000,
    )
    server = HTTPServer(("127.0.0.1", 0), Bridge)
    server.token = secrets.token_hex(24)
    server.agent_tokens = opt.agent_tokens
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opt.out.mkdir(exist_ok=True, parents=True)
    failed = False
    for use_ref in [True] if opt.ref_only else [True, False]:
        name = opt.model + ("-ref" if use_ref else "-text")
        for mode in ["plan", "replay", "agent"]:
            if opt.only and mode != opt.only:
                continue
            print(name, mode, flush=True)
            dest = opt.out / (name + "-" + mode)
            try:
                if mode == "plan":
                    plan(models[opt.model], use_ref, dest)
                else:
                    strokes = (
                        json.loads((opt.out / (name + "-plan.json")).read_text())
                        if mode == "replay"
                        else None
                    )
                    desktop(server, models[opt.model], use_ref, dest, strokes)
            except (
                OSError,
                ValueError,
                KeyError,
                AssertionError,
                subprocess.SubprocessError,
            ) as e:
                failed = True
                print("FAILED", name, mode, repr(e), flush=True)
    raise SystemExit(int(failed))
