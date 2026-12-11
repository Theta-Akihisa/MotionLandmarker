"""サイドカー（landmarker.py）の要求ごとの時刻を記録するフック（リポジトリのコードは変えない）.

環境変数 ML_BENCH_TRACE=<ファイル> と PYTHONPATH=<bench/hook> を付けてサイドカーを起動すると（Swift 版の --import は
環境変数をサイドカーにそのまま渡す），標準入力と標準出力を包んで，要求ごとに次を JSON Lines で書く：
  {"k": "frame"|"control", "ts": 時刻, "len": バイト数, "hdr": ヘッダを受け取った時刻, "rx": 画像を受け取り終えた時刻,
   "tx": 応答を書いた時刻, "depth_ms": 深度推定の時間（応答にあれば）}
時刻は time.perf_counter() の秒．{"ev": "start" | "pid" | "ready", "t": 時刻} の行で，起動の時刻（このフックが読み込まれた時刻）と
{"pid"} / {"ready"} を書いた時刻も書く.
"""
import os
import sys

_path = os.environ.get("ML_BENCH_TRACE")
if _path and sys.argv and sys.argv[0].endswith("landmarker.py"):
    import json
    import re
    import struct
    import time

    _t_start = time.perf_counter()
    _wall_start = time.time()
    # 1 行ずつすぐに書く（アプリはサイドカーを SIGTERM で止めるので，終了時にまとめて書くと失われる）
    _file = open(_path, "w", buffering=1)
    _events = {"start": _t_start, "wall_start": _wall_start}

    def _emit(obj):
        try:
            _file.write(json.dumps(obj) + "\n")
        except (OSError, ValueError):
            pass

    _emit({"ev": "start", "t": _t_start, "wall": _wall_start})
    _pending = []          # 応答を待っている要求（応答は要求の順に 1 行ずつ返る）
    _depth_ms = re.compile(r'"depth": \{[^{}]*?"ms": ([0-9.eE+-]+)')

    class _In:
        """stdin.buffer を包む．ヘッダ（12 バイト）と画像の読み込みの時刻を記録する."""

        def __init__(self, raw):
            self._raw = raw
            self._want_payload = None

        def read(self, n=-1):
            data = self._raw.read(n)
            t = time.perf_counter()
            if self._want_payload is not None and n == self._want_payload["len"]:
                self._want_payload["rx"] = t
                self._want_payload = None
            elif n == 12 and len(data) == 12:
                length, ts = struct.unpack(">IQ", data)
                rec = {"k": "control" if length == 0 else "frame", "ts": ts, "len": length, "hdr": t,
                       "rx": t if length == 0 else None}
                _pending.append(rec)
                if length:
                    self._want_payload = rec
            return data

        def __getattr__(self, name):
            return getattr(self._raw, name)

    class _StdinProxy:
        def __init__(self, inner):
            self._inner = inner
            self.buffer = _In(inner.buffer)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class _Out:
        """stdout（テキスト）を包む．1 行の応答を書いた時刻を，待っている最初の要求に付ける."""

        def __init__(self, inner):
            self._inner = inner

        def write(self, s):
            r = self._inner.write(s)
            if s.endswith("\n"):
                t = time.perf_counter()
                head = s[:24]
                if '"pid"' in head and "pid" not in _events:
                    _events["pid"] = t
                    _emit({"ev": "pid", "t": t})
                elif '"ready"' in head and "ready" not in _events:
                    _events["ready"] = t
                    _emit({"ev": "ready", "t": t})
                elif _pending:
                    rec = _pending.pop(0)
                    rec["tx"] = t
                    if '"depth"' in s:
                        m = _depth_ms.search(s)
                        if m:
                            try:
                                rec["depth_ms"] = float(m.group(1))
                            except ValueError:
                                pass
                    _emit(rec)
            return r

        def __getattr__(self, name):
            return getattr(self._inner, name)

    sys.stdin = _StdinProxy(sys.stdin)
    sys.stdout = _Out(sys.stdout)
