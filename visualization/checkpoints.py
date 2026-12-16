"""Manual E3 check points. Run python -m visualization.checkpoints from the repo."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_suffix(".html")
COUNT = 5


def write_json(path, data):
    """Replace atomically so an interrupted save cannot truncate existing annotations."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     delete=False, suffix=".tmp") as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Store:
    def __init__(self, root, experiment="E3"):
        self.experiment = experiment
        e7 = experiment == "E7"
        folder = root / ("data/frames/E7/every_60" if e7 else "data/frames/set1")
        self.target = root / "data/checkpoints/set1.json"
        self.draft = root / ".runtime/checkpoints/set1.draft.json"
        self.frames = json.loads((folder / "summary.json").read_text("utf-8-sig"))["saved"]
        if e7:
            self.target = root / "data/checkpoints/e7.json"
            self.draft = root / ".runtime/checkpoints/e7.draft.json"
            if [r["src_frame"] for r in self.frames] != [0,60,120,180,240,300]:
                raise ValueError("E7 needs the every_60 images from Set 1.")
            self.frames = [self.frames[1], self.frames[5]]
        if len(self.frames) < 2:
            raise ValueError("Set 1 requires at least two frames.")
        self.images = []
        h = hashlib.sha256()
        for i, frame in enumerate(self.frames):
            idx = (1,5)[i] if e7 else i
            if frame["file"] != f"frame_{idx:03}.jpg" or min(frame["width"], frame["height"]) < 1:
                raise ValueError("Unexpected frame metadata in Set 1.")
            image = (folder / frame["file"]).read_bytes()
            self.images.append(image)
            h.update(hashlib.sha256(image).digest())
        self.signature = h.hexdigest()
        self.keys = ["60-300"] if e7 else [f"{i}-{i+1}" for i in range(len(self.frames)-1)]
        self.lock = threading.Lock()

    def validate(self, points, *, complete):
        """Draft coordinates may be empty in pairs. Final rows are [x,y,x2,y2]."""
        if not isinstance(points, dict) or set(points) != set(self.keys):
            raise ValueError("프레임 쌍 목록을 확인하세요.")
        for i, key in enumerate(self.keys):
            rows = points[key]
            if not isinstance(rows, list) or len(rows) != COUNT:
                raise ValueError(f"{key}에 검증점 {COUNT}쌍이 필요합니다.")
            seen = [set(), set()]
            for n, row in enumerate(rows, 1):
                if not isinstance(row, list) or len(row) != 4:
                    raise ValueError(f"{key} P{n} 좌표 형식이 잘못되었습니다.")
                for side in range(2):
                    x, y = row[side*2:side*2+2]
                    if not complete and x is None and y is None:
                        continue
                    frame = self.frames[i+side]
                    if not (type(x) is int and type(y) is int and
                            0 <= x < frame["width"] and 0 <= y < frame["height"]):
                        raise ValueError(f"{key} P{n}에 비어 있거나 범위를 벗어난 좌표가 있습니다.")
                    if (x, y) in seen[side]:
                        raise ValueError(f"{key} P{n}은 이미 찍은 점과 같습니다. 다른 지점을 고르세요.")
                    seen[side].add((x, y))

    def state(self):
        points = {k: [[None]*4 for _ in range(COUNT)] for k in self.keys}
        final = None
        digest = hashlib.sha256(self.signature.encode())
        if self.target.exists():
            data = self.target.read_bytes()
            digest.update(data)
            final = json.loads(data.decode("utf-8-sig"))
            self.validate(final, complete=True)
            points = final
        if self.draft.exists():
            data = self.draft.read_bytes()
            digest.update(data)
            draft = json.loads(data)
            if draft["frames"] != self.signature:
                raise ValueError("임시 저장 이후 이미지가 바뀌었습니다. .runtime/checkpoints를 확인하세요.")
            if draft["base"] != final:
                raise ValueError("제출 파일이 외부에서 변경되었습니다. 임시 저장 파일을 확인하세요.")
            points = draft["points"]
            self.validate(points, complete=False)
        return dict(points=points, final=final, revision=digest.hexdigest())

    def update(self, points, revision, publish):
        with self.lock:
            old = self.state()
            if old["revision"] != revision:
                raise ValueError("다른 창에서 내용이 변경되었습니다. 새로고침 후 다시 확인하세요.")
            self.validate(points, complete=publish)
            if publish:
                if points != old["points"]:
                    raise ValueError("임시 저장을 마친 뒤 다시 시도하세요.")
                if old["final"] is not None and old["final"] != points:
                    write_json(self.draft.with_name(self.target.stem + ".previous.json"), old["final"])
                write_json(self.target, points)
                self.draft.unlink(missing_ok=True)
            else:
                write_json(self.draft, dict(frames=self.signature, base=old["final"], points=points))
            return self.state()


def create_server(store):
    token = secrets.token_hex(24)
    images = {f"/images/{i}": image for i, image in enumerate(store.images)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data, kind="application/json"):
            if kind == "application/json":
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            return self.headers.get("Host") == address

        def do_GET(self):
            if not self.local():
                return self.reply(403, {})
            if self.path == "/":
                page = PAGE.read_text(encoding="utf-8")
                if store.experiment == "E7":
                    page = page.replace("E3", "E7").replace("set1.json", "e7.json").replace(
                        "Set 1 · Homography", "Set 1 · 원본 60 → 300 · 왼쪽 사진 오른쪽 끝과 오른쪽 사진 왼쪽 끝을 비교하세요")
                return self.reply(200, page.encode("utf-8"), "text/html; charset=utf-8")
            if self.path in images:
                return self.reply(200, images[self.path], "image/jpeg")
            if self.path == "/state":
                try:
                    with store.lock:
                        state = store.state()
                    return self.reply(200, dict(**state, token=token, frames=store.frames))
                except (ValueError, KeyError, OSError) as exc:
                    return self.reply(400, dict(error=str(exc)))
            self.reply(404, {})

        def do_POST(self):
            if (not self.local() or self.headers.get("X-Session") != token or
                    self.headers.get("Origin") != "http://" + address):
                return self.reply(403, dict(error="연결이 바뀌었습니다. 새로고침하세요."))
            if self.path == "/stop":
                self.reply(200, {})
                self.server.shutdown()
                return
            if self.path not in ("/draft", "/save"):
                return self.reply(404, {})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 65536:
                    raise ValueError("잘못된 요청 크기입니다.")
                body = json.loads(self.rfile.read(size))
                state = store.update(body["points"], body["revision"], self.path == "/save")
                if self.path == "/save":
                    print(f"Saved: {store.target}", flush=True)
                self.reply(200, state)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.reply(400, dict(error=str(exc)))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    address = f"127.0.0.1:{server.server_port}"
    return server


def main():
    cli = argparse.ArgumentParser(description="Mark Set 1 check points for E3 or E7.")
    cli.add_argument("--experiment", choices=["E3","E7"], default="E3")
    cli.add_argument("--no-browser", action="store_true", help="Print the local URL without opening it")
    args = cli.parse_args()
    store = Store(ROOT, args.experiment)
    store.state()
    with create_server(store) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"{args.experiment} manual check points  {url}\nOutput: {store.target}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
