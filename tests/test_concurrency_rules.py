from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from pan_cryst_align.cryst_parity.service import generate_synthetic_tow_samples
from pan_cryst_align.fiber_vault.service import FiberVaultService
from pan_cryst_align.http_api import TowApiApplication, build_http_server
from pan_cryst_align.pipeline import PanCrystPipeline
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.stretch_accum.contracts import CalibrationWeights


def _weights(rule_version: str, intercept: float, digest: str) -> CalibrationWeights:
    return CalibrationWeights(
        rule_version=rule_version,
        intercept=intercept,
        coefficients=(0.5, -0.2, 1.4, 0.1, -0.3, -0.15),
        ridge_alpha=0.05,
        step_count=1,
        moments_digest=digest,
    )


class TestOldRuleNeverTopplesNew(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = FiberVaultService(db_path=":memory:")

    def tearDown(self) -> None:
        self.vault.close()

    def test_stale_rule_commit_does_not_supersede_newer_active_checkpoint(self) -> None:
        self.vault.register_rule(NormRuleSpec(rule_version="steam-v1"), activate=True)
        r1 = self.vault.commit_checkpoint("b-v1", "line-A", _weights("steam-v1", 50.0, "d-v1"), 10, ("sh-1",))
        self.assertTrue(r1.applied_as_active)

        self.vault.register_rule(NormRuleSpec(rule_version="steam-v2"), activate=True)
        r2 = self.vault.commit_checkpoint("b-v2", "line-A", _weights("steam-v2", 60.0, "d-v2"), 10, ("sh-2",))
        self.assertTrue(r2.applied_as_active)

        # Late arrival computed under the old rule: recorded but not applied.
        r3 = self.vault.commit_checkpoint("b-v1-late", "line-A", _weights("steam-v1", 51.0, "d-v1b"), 10, ("sh-3",))
        self.assertFalse(r3.applied_as_active)
        self.assertEqual(r3.active_rule_version, "steam-v2")

        active = self.vault.get_active_checkpoint("line-A")
        assert active is not None
        self.assertEqual(active.rule_version, "steam-v2")
        self.assertEqual(active.moments_digest, "d-v2")
        # Stale commit is auditable with its own lock_version but never active.
        stale_rows = [c for c in self.vault.list_checkpoints("line-A") if c.status == "stale"]
        self.assertEqual(len(stale_rows), 1)
        self.assertEqual(stale_rows[0].moments_digest, "d-v1b")

        # Idempotent replay of the stale commit preserves the stale verdict.
        r3b = self.vault.commit_checkpoint("b-v1-late", "line-A", _weights("steam-v1", 51.0, "d-v1b"), 10, ("sh-3",))
        self.assertTrue(r3b.replayed)
        self.assertFalse(r3b.applied_as_active)

    def test_same_rule_commit_after_upgrade_still_applies(self) -> None:
        self.vault.register_rule(NormRuleSpec(rule_version="steam-v1"), activate=True)
        self.vault.commit_checkpoint("b1", "line-A", _weights("steam-v1", 50.0, "d1"), 10, ("s1",))
        r2 = self.vault.commit_checkpoint("b2", "line-A", _weights("steam-v1", 51.0, "d2"), 10, ("s2",))
        self.assertTrue(r2.applied_as_active)
        active = self.vault.get_active_checkpoint("line-A")
        assert active is not None
        self.assertEqual(active.moments_digest, "d2")


class TestOutOfOrderRetractionUniqueResult(unittest.TestCase):
    def setUp(self) -> None:
        self.vault = FiberVaultService(db_path=":memory:")

    def tearDown(self) -> None:
        self.vault.close()

    def _commit_three(self) -> None:
        self.vault.register_rule(NormRuleSpec(rule_version="steam-v1"), activate=True)
        self.vault.commit_checkpoint("b-1", "line-A", _weights("steam-v1", 51.0, "digest-1"), 10, ("sh-1",))
        self.vault.commit_checkpoint("b-2", "line-A", _weights("steam-v1", 52.0, "digest-2"), 10, ("sh-2",))
        self.vault.commit_checkpoint("b-3", "line-A", _weights("steam-v1", 53.0, "digest-3"), 10, ("sh-3",))

    def test_retract_old_shard_keeps_newest_surviving_checkpoint(self) -> None:
        self._commit_three()
        # Late correction for the oldest batch must not discard newer commits.
        self.vault.retract_shard("ret-1", "sh-1")
        active = self.vault.get_active_checkpoint("line-A")
        assert active is not None
        self.assertEqual(active.moments_digest, "digest-3")
        self.assertEqual(active.lock_version, 4)

    def test_final_state_depends_only_on_retracted_set_not_order(self) -> None:
        # Order A: retract sh-2 then sh-3.
        self._commit_three()
        self.vault.retract_shard("ret-a1", "sh-2")
        self.vault.retract_shard("ret-a2", "sh-3")
        final_a = self.vault.get_active_checkpoint("line-A")
        assert final_a is not None
        self.vault.close()

        # Order B: same set retracted in reverse order on a fresh vault.
        self.vault = FiberVaultService(db_path=":memory:")
        self._commit_three()
        self.vault.retract_shard("ret-b1", "sh-3")
        self.vault.retract_shard("ret-b2", "sh-2")
        final_b = self.vault.get_active_checkpoint("line-A")
        assert final_b is not None

        self.assertEqual(final_a.moments_digest, final_b.moments_digest)
        self.assertEqual(final_a.moments_digest, "digest-1")
        self.assertEqual(final_a.intercept, final_b.intercept)
        self.assertEqual(final_a.lock_version, final_b.lock_version)

    def test_retract_all_survivors_falls_back_to_zero_baseline(self) -> None:
        self._commit_three()
        self.vault.retract_shard("r-1", "sh-1")
        self.vault.retract_shard("r-2", "sh-2")
        self.vault.retract_shard("r-3", "sh-3")
        active = self.vault.get_active_checkpoint("line-A")
        assert active is not None
        self.assertEqual(active.moments_digest, "0" * 20)
        self.assertEqual(active.active_count, 0)


class TestCrossLineAttribution(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = PanCrystPipeline(db_path=":memory:")
        self.app = TowApiApplication(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_mixed_line_payload_is_split_with_attribution_receipt(self) -> None:
        samples_a = [s.to_dict() for s in generate_synthetic_tow_samples(count=12, seed=11, line_id="line-A")]
        samples_b = [s.to_dict() for s in generate_synthetic_tow_samples(count=12, seed=22, line_id="line-B")]
        payload = {
            "batch_key": "mixed-001",
            "line_id": "line-A",
            "samples": samples_a + samples_b,
            "batch_size": 8,
        }
        status, body = self.app.dispatch("POST", "/api/v1/tow/align", json.dumps(payload).encode("utf-8"))
        self.assertEqual(status, 200)
        self.assertTrue(body["multi_line"])
        attribution = body["attribution"]
        self.assertEqual(attribution["mode"], "split_by_sample_line")
        self.assertEqual(attribution["group_count"], 2)
        self.assertEqual({g["line_id"] for g in attribution["groups"]}, {"line-A", "line-B"})
        self.assertEqual(len(attribution["attribution_digest"]), 24)

        # Each line got its own checkpoint chain starting at lock_version 1.
        for line_id in ("line-A", "line-B"):
            line_out = body["lines"][line_id]
            self.assertEqual(line_out["line_id"], line_id)
            self.assertEqual(line_out["commit_receipt"]["lock_version"], 1)
            ckpts = self.pipeline.list_checkpoints(line_id=line_id)
            self.assertEqual(len(ckpts), 1)
            self.assertEqual(ckpts[0].status, "active")

        # Split results must equal pure single-line runs of the same samples.
        solo_a = self.pipeline.align_samples(
            generate_synthetic_tow_samples(count=12, seed=11, line_id="line-A"),
            "solo-a", "line-A", batch_size=8,
        )
        self.assertEqual(
            body["lines"]["line-A"]["weights"]["moments_digest"],
            solo_a.weights.moments_digest,
        )

        # Replaying the same mixed payload is idempotent and keeps the digest.
        status2, body2 = self.app.dispatch("POST", "/api/v1/tow/align", json.dumps(payload).encode("utf-8"))
        self.assertEqual(status2, 200)
        self.assertEqual(body2["attribution"]["attribution_digest"], attribution["attribution_digest"])
        self.assertTrue(body2["lines"]["line-A"]["commit_receipt"]["replayed"])

    def test_uniform_payload_keeps_single_line_shape(self) -> None:
        samples = [s.to_dict() for s in generate_synthetic_tow_samples(count=10, seed=33)]
        payload = {"batch_key": "uni-001", "line_id": "line-A", "samples": samples}
        status, body = self.app.dispatch("POST", "/api/v1/tow/align", json.dumps(payload).encode("utf-8"))
        self.assertEqual(status, 200)
        self.assertFalse(body["multi_line"])
        self.assertEqual(body["attribution"]["mode"], "single_line")
        self.assertEqual(body["attribution"]["group_count"], 1)
        self.assertIn("commit_receipt", body)


class TestConcurrentAlignAndRuleSwitch(unittest.TestCase):
    def test_http_soak_with_rule_switching_has_zero_crashes(self) -> None:
        pipeline = PanCrystPipeline(db_path=":memory:")
        server = build_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        serve_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        serve_thread.start()

        samples = [s.to_dict() for s in generate_synthetic_tow_samples(count=12, seed=99)]
        errors: list[str] = []
        statuses: list[int] = []
        lock = threading.Lock()

        def post(path: str, payload: dict) -> None:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=10) as resp:
                    code = resp.getcode()
            except urllib.error.HTTPError as exc:
                code = exc.code
            except Exception as exc:  # connection reset etc. = service crash symptom
                with lock:
                    errors.append(f"{type(exc).__name__}: {exc}")
                return
            with lock:
                statuses.append(code)

        def align_worker(tid: int) -> None:
            for i in range(10):
                post("/api/v1/tow/align", {
                    "batch_key": f"soak-{tid}-{i}",
                    "line_id": f"line-{tid % 3}",
                    "samples": samples,
                })

        def rule_worker(tid: int) -> None:
            for i in range(5):
                post("/api/v1/tow/rules", {"rule_version": f"steam-soak-v{tid}-{i}", "activate": True})

        threads = [threading.Thread(target=align_worker, args=(t,)) for t in range(8)]
        threads += [threading.Thread(target=rule_worker, args=(t,)) for t in range(2)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60)
        finally:
            server.shutdown()
            server.server_close()
            serve_thread.join(timeout=5)
            pipeline.close()

        self.assertEqual(errors, [])
        self.assertEqual(len(statuses), 8 * 10 + 2 * 5)
        self.assertTrue(all(code in (200, 201, 409) for code in statuses))
        self.assertNotIn(500, statuses)

    def test_pipeline_level_concurrent_commits_never_corrupt_state(self) -> None:
        pipeline = PanCrystPipeline(db_path=":memory:")
        errors: list[str] = []
        receipts: list[dict] = []
        lock = threading.Lock()
        samples = generate_synthetic_tow_samples(count=12, seed=55)

        def worker(tid: int) -> None:
            for i in range(8):
                try:
                    if i % 4 == 0:
                        pipeline.register_rule(NormRuleSpec(rule_version=f"steam-t{tid}-i{i}"), activate=True)
                    out = pipeline.align_samples(
                        samples, f"pl-{tid}-{i}", f"line-{tid % 2}", batch_size=6,
                    )
                    with lock:
                        receipts.append(out.commit_receipt.to_dict())
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        pipeline.close()

        self.assertEqual(errors, [])
        self.assertEqual(len(receipts), 6 * 8)
        # Any stale receipt must name a different (newer) rule as active.
        for rcpt in receipts:
            if not rcpt["applied_as_active"]:
                self.assertNotEqual(rcpt["active_rule_version"], rcpt["rule_version"])


if __name__ == "__main__":
    unittest.main()
