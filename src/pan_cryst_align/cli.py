from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .cryst_parity.service import CrystParityService, generate_synthetic_tow_samples
from .http_api import build_http_server
from .pipeline import PanCrystPipeline


def _emit_json(data: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run_demo(db_path: str = ":memory:", count: int = 48) -> dict[str, object]:
    pipeline = PanCrystPipeline(db_path=db_path)
    try:
        samples = generate_synthetic_tow_samples(count=count, seed=202611)
        outcome = pipeline.align_samples(
            samples=samples,
            batch_key="demo-batch-001",
            line_id="line-A",
            batch_size=12,
        )
        parity = pipeline.parity.verify_five_mode_parity(
            samples=samples,
            spec=pipeline.active_rule_spec(),
            micro_batch_size=12,
            shard_count=4,
        )
        return {
            "command": "demo",
            "alignment": outcome.to_dict(),
            "five_mode_parity": {
                "all_equivalent": parity.all_equivalent,
                "max_weight_diff": parity.max_weight_diff,
                "max_moment_diff": parity.max_moment_diff,
                "digests_identical": parity.digests_identical,
            },
        }
    finally:
        pipeline.close()


def run_bench(items: int = 600, batches: int = 12, seed: int = 202611) -> dict[str, object]:
    parity = CrystParityService()
    report = parity.run_benchmark(items=items, batches=batches, seed=seed)
    return {
        "command": "bench",
        "metrics": report.to_dict(),
    }


def run_fault_replay(db_path: str = ":memory:") -> dict[str, object]:
    pipeline = PanCrystPipeline(db_path=db_path)
    try:
        report = pipeline.run_fault_replay()
        return {
            "command": "fault-replay",
            "report": report,
        }
    finally:
        pipeline.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pan_cryst_align",
        description="PAN precursor steam-stretching crystallinity micro-batch alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end synthetic tow alignment and 5-mode check")
    demo_p.add_argument("--db", default=":memory:", help="SQLite database path")
    demo_p.add_argument("--count", type=int, default=48, help="Synthetic tow sample count")

    bench_p = sub.add_parser("bench", help="Measure O(N) throughput, P95 latency, and peak memory")
    bench_p.add_argument("--items", type=int, default=600, help="Total tow samples to process")
    bench_p.add_argument("--batches", type=int, default=12, help="Number of micro-batch shards")
    bench_p.add_argument("--seed", type=int, default=202611, help="Deterministic RNG seed")

    replay_p = sub.add_parser(
        "fault-replay",
        help="Replay numerical offset, extreme-scale, masking, version-reset, and rollback checks",
    )
    replay_p.add_argument("--db", default=":memory:", help="SQLite database path")

    serve_p = sub.add_parser("serve", help="Start stdlib HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8080, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("PAN_CRYST_DB", "fiber_vault.sqlite3"),
        help="SQLite WAL database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        result = run_demo(db_path=args.db, count=args.count)
        _emit_json(result)
        return 0

    if args.command == "bench":
        result = run_bench(items=args.items, batches=args.batches, seed=args.seed)
        _emit_json(result)
        return 0

    if args.command == "fault-replay":
        result = run_fault_replay(db_path=args.db)
        _emit_json(result)
        return 0 if result["report"]["all_passed"] else 1

    if args.command == "serve":
        pipeline = PanCrystPipeline(db_path=args.db)
        server = build_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    return 2
