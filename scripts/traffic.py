#!/usr/bin/env python3
"""Generador de trafico para la API online (demo del canary de CodeDeploy).

Envia N requests a POST /predict repartidos uniformemente en M minutos y muestra cuantas respuestas
dio cada `version_modelo` (con 10 % de canary se ve ~10 % de la version nueva) y su tasa de
segmento "alto", que es lo que vigila la alarma ModelHighRiskAlarm.

Payloads realistas: clientes del OOT local (data/raw/<PERIOD>/oot_clientes_sample.csv +
oot_requerimientos_sample.csv), muestreados con reemplazo. Si no estan, usa examples/request.json
(todas las predicciones seran iguales: sirve para ver el reparto, no la tasa de alto riesgo).

Modo LIVE (--live, terminal 1 de la demo en vivo): una linea por request con el modelo que
respondio,
    0388 · 200 · modelo v1 · alto  · 131 ms · 2b1f...
a --rate req/s (default 8) hasta Ctrl-C o --requests N, con un resumen por minuto y uno final.
A 8 req/s llegan ~48 predicciones/min al 10 % del canary (la alarma de calidad exige >= 30/min;
a 5 req/s serian ~30/min, justo en el limite). El stage de API Gateway limita a 10 req/s.

Uso:
    API_URL=https://xxxx.execute-api.us-east-1.amazonaws.com python3 scripts/traffic.py \
        --requests 1500 --minutes 5
    python3 scripts/traffic.py --live --rate 8    # hasta Ctrl-C
    python3 scripts/traffic.py --dry-run          # solo muestra el plan y un payload, no envia

Solo stdlib (sin dependencias). No firma SigV4: requiere PredictAuthorization=NONE.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "request.json"
REQ_FIELDS = ("CODMES", "TIPO_REQUERIMIENTO2", "DICTAMEN", "PRODUCTO_SERVICIO_2", "SUBMOTIVO_2")
HIGH_RISK = "alto"


def _cast(value: str, example: Any) -> Any:
    """Convierte un valor del CSV al tipo del campo en examples/request.json."""
    value = value.strip()
    if value == "":
        return None
    if isinstance(example, int):  # bool es subclase de int
        return int(float(value))
    if isinstance(example, float) or example is None:
        try:
            return float(value)
        except ValueError:
            return value
    return value


def load_payloads(period: str, data_root: Path) -> tuple[list[dict[str, Any]], str]:
    """Payloads /predict desde el OOT local; fallback a examples/request.json."""
    template = json.loads(EXAMPLE.read_text())
    clientes_csv = data_root / period / "oot_clientes_sample.csv"
    reqs_csv = data_root / period / "oot_requerimientos_sample.csv"
    if not clientes_csv.exists():
        return [template], f"{EXAMPLE.relative_to(ROOT)} (sin {clientes_csv.relative_to(ROOT)})"

    fields = template["cliente"]
    reqs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if reqs_csv.exists():
        with reqs_csv.open(newline="") as fh:
            for row in csv.DictReader(fh):
                item: dict[str, Any] = {k: (row.get(k) or "").strip() or None for k in REQ_FIELDS}
                if item["CODMES"] is None:
                    continue
                item["CODMES"] = int(float(item["CODMES"]))
                reqs[row["ID_CORRELATIVO"].strip()].append(item)

    payloads: list[dict[str, Any]] = []
    with clientes_csv.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                cliente = {k: _cast(row.get(k, ""), ex) for k, ex in fields.items()}
            except ValueError:
                continue
            cid = row["ID_CORRELATIVO"].strip()
            payloads.append({"cliente": cliente, "requerimientos": reqs.get(cid, [])[:500]})
    return payloads, f"{clientes_csv.relative_to(ROOT)} ({len(payloads)} clientes)"


def post(url: str, body: dict[str, Any], timeout: float) -> tuple[int, dict[str, Any]]:
    """POST JSON; devuelve (status, body). status 0 = error de red / timeout."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="POST", headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (URL del usuario)
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, {}


class Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status: Counter[int] = Counter()
        self.versions: Counter[str] = Counter()
        self.high: Counter[str] = Counter()
        self.minute: dict[int, Counter[str]] = defaultdict(Counter)
        self.minute_high: dict[int, Counter[str]] = defaultdict(Counter)

    def add(self, minute: int, status: int, body: dict[str, Any]) -> None:
        with self.lock:
            self.status[status] += 1
            if status == 200:
                version = str(body.get("version_modelo", "?"))
                self.versions[version] += 1
                self.minute[minute][version] += 1
                if body.get("segmento_riesgo") == HIGH_RISK:
                    self.high[version] += 1
                    self.minute_high[minute][version] += 1


def format_live_line(seq: int, status: int, body: dict[str, Any], latency_ms: float) -> str:
    """`0388 · 200 · modelo v1 · alto  · 131 ms · <request_id>` (una linea por request)."""
    if status == 200:
        model = f"modelo v{body.get('version_modelo', '?')}"
        segment = str(body.get("segmento_riesgo", "?"))
    else:
        model = "modelo -" if status else "sin respuesta"
        segment = "-"
    request_id = body.get("request_id") or "-"
    return f"{seq:04d} · {status:3d} · {model} · {segment:<5} · {latency_ms:5.0f} ms · {request_id}"


def summary_line(versions: Counter[str], high: Counter[str], errors: int) -> str:
    """`v1=432 (90%, alto 13%) | v3=48 (10%, alto 100%) | errores 0`."""
    total = sum(versions.values()) or 1
    parts = [
        f"v{v}={n} ({n / total:.0%}, alto {high[v] / n if n else 0:.0%})"
        for v, n in sorted(versions.items())
    ]
    return " | ".join(parts or ["sin respuestas 200"]) + f" | errores {errors}"


def run_live(
    url: str,
    payloads: list[dict[str, Any]],
    rng: random.Random,
    rate: float,
    max_requests: int,
    workers: int,
    timeout: float,
    send: Any = post,
    out: Any = None,
    warmup: int = 0,
) -> Stats:
    """Trafico continuo a `rate` req/s; imprime cada respuesta y un resumen por minuto.

    `warmup` requests secuenciales antes de arrancar el ritmo: con la API fria cada request
    concurrente abriria su propio cold start (~20 s); asi el primero calienta un entorno."""
    out = out or sys.stdout
    stats = Stats()
    minute_errors: Counter[int] = Counter()
    print_lock = threading.Lock()
    t0 = time.monotonic()
    state = {"minute": 0}

    def emit(text: str) -> None:
        with print_lock:
            print(text, file=out, flush=True)

    def one(seq: int, body: dict[str, Any], minute: int) -> None:
        start = time.monotonic()
        status, resp = send(url, body, timeout)
        latency = (time.monotonic() - start) * 1000
        stats.add(minute, status, resp)
        if status != 200:
            with stats.lock:
                minute_errors[minute] += 1
        emit(format_live_line(seq, status, resp, latency))

    def minute_summary(minute: int) -> None:
        with stats.lock:
            versions = Counter(stats.minute.get(minute, Counter()))
            high = Counter(stats.minute_high.get(minute, Counter()))
            errors = minute_errors[minute]
        emit(f"--- min {minute + 1}: {summary_line(versions, high, errors)}")

    interval = 1.0 / rate
    seq = 0
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    interrupted = False
    try:
        for _ in range(max(0, warmup)):
            if 0 < max_requests <= seq:
                break
            seq += 1
            one(seq, rng.choice(payloads), 0)
        t0 = time.monotonic() - seq * interval
        while max_requests <= 0 or seq < max_requests:
            due = t0 + seq * interval
            now = time.monotonic()
            if due > now:
                time.sleep(due - now)
            minute = int((time.monotonic() - t0) // 60)
            if minute > state["minute"]:
                minute_summary(state["minute"])
                state["minute"] = minute
            seq += 1
            pool.submit(one, seq, rng.choice(payloads), minute)
    except KeyboardInterrupt:
        interrupted = True
        emit("\nCtrl-C: esperando las respuestas en vuelo...")
    finally:
        pool.shutdown(wait=True, cancel_futures=interrupted)
    with stats.lock:
        errors = sum(stats.status[s] for s in stats.status if s != 200)
        emit(f"\nTotal: {seq} requests · {summary_line(stats.versions, stats.high, errors)}")
        emit(f"HTTP status: {dict(sorted(stats.status.items()))}  (0 = error de red/timeout)")
    return stats


def _fmt(counter: Counter[str]) -> str:
    total = sum(counter.values()) or 1
    return ", ".join(
        f"v{v}={n} ({n / total:.0%})" for v, n in sorted(counter.items(), key=lambda kv: kv[0])
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--api-url", default=os.environ.get("API_URL", ""), help="default: $API_URL")
    ap.add_argument(
        "--requests", "-n", type=int, default=None, help="total (1500; --live: sin limite)"
    )
    ap.add_argument("--minutes", "-m", type=float, default=5.0, help="duracion en minutos (5)")
    ap.add_argument("--period", default=os.environ.get("PERIOD", "202408"))
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--workers", type=int, default=8, help="requests concurrentes maximos (8)")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="solo imprime el plan; no envia nada")
    ap.add_argument("--live", action="store_true", help="una linea por request hasta Ctrl-C / -n")
    ap.add_argument("--rate", type=float, default=8.0, help="--live: requests por segundo (8)")
    ap.add_argument("--warmup", type=int, default=1, help="--live: requests secuenciales previos")
    args = ap.parse_args(argv)

    payloads, source = load_payloads(args.period, args.data_root)
    rng = random.Random(args.seed)
    if args.live:
        if args.rate <= 0:
            ap.error("--rate > 0")
        n = args.requests or 0
        url = args.api_url.rstrip("/") + "/predict"
        target = url if args.api_url else "<API_URL sin definir>"
        limit = "hasta Ctrl-C" if n <= 0 else f"{n} requests"
        print(f"Trafico LIVE: {args.rate:g} req/s -> {target} ({limit}) · payloads: {source}")
        print(
            f"Con canary 10 %: ~{args.rate * 60 * 0.10:.0f} predicciones/min de la version nueva "
            "(la alarma de calidad exige >= min_predictions de config/model.json)."
        )
        if args.dry_run:
            return 0
        if not args.api_url:
            print("Definir API_URL o --api-url (output ApiUrl del stack online).", file=sys.stderr)
            return 2
        stats = run_live(
            url, payloads, rng, args.rate, n, args.workers, args.timeout, warmup=args.warmup
        )
        return 0 if sum(stats.versions.values()) else 1

    if args.requests is None:
        args.requests = 1500
    if args.requests < 1 or args.minutes <= 0:
        ap.error("--requests >= 1 y --minutes > 0")
    interval = args.minutes * 60 / args.requests
    url = args.api_url.rstrip("/") + "/predict"
    print(
        f"Plan: {args.requests} requests en {args.minutes:g} min "
        f"(~{args.requests / (args.minutes * 60):.2f} req/s, 1 cada {interval:.2f}s) -> "
        f"{url if args.api_url else '<API_URL sin definir>'}"
    )
    print(f"Payloads: {source}")
    print(
        "Con canary 10 %: ~"
        f"{args.requests / args.minutes * 0.10:.0f} predicciones/min de la version nueva "
        "(comparar con min_predictions de config/model.json)."
    )
    if args.dry_run:
        sample = rng.choice(payloads)
        print("Ejemplo de payload (--dry-run, no se envia nada):")
        print(json.dumps(sample, ensure_ascii=False)[:600] + " ...")
        return 0
    if not args.api_url:
        print("Definir API_URL o --api-url (output ApiUrl del stack online).", file=sys.stderr)
        return 2

    stats = Stats()
    t0 = time.monotonic()
    last_report = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for i in range(args.requests):
            due = t0 + i * interval
            now = time.monotonic()
            if due > now:
                time.sleep(due - now)
            minute = int((time.monotonic() - t0) // 60)
            body = rng.choice(payloads)
            pool.submit(lambda b=body, m=minute: stats.add(m, *post(url, b, args.timeout)))
            if minute > last_report:
                with stats.lock:
                    print(f"  min {last_report + 1}: {_fmt(stats.minute[last_report])}", flush=True)
                last_report = minute
    with stats.lock:
        if stats.minute.get(last_report):
            print(f"  min {last_report + 1}: {_fmt(stats.minute[last_report])}")

    print("\nRespuestas por version_modelo (reparto del canary):")
    total_ok = sum(stats.versions.values())
    for version, n in sorted(stats.versions.items()):
        rate = stats.high[version] / n if n else 0.0
        print(f"  v{version}: {n:5d} ({n / max(total_ok, 1):6.1%})  alto riesgo: {rate:6.1%}")
    print(f"HTTP status: {dict(sorted(stats.status.items()))}  (0 = error de red/timeout)")
    return 0 if total_ok else 1


if __name__ == "__main__":
    sys.exit(main())
