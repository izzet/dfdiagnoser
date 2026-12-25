import glob
import json
import os
import signal
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import structlog

from .trend import TrendStrategy, get_trend_strategy
from .types import DiagnosisResult
from .utils.log_utils import console_block

logger = structlog.get_logger()

# Window evidence that is a string, not a number: forwarded to the optimizer as-is (see key_metrics below).
_STRING_EVIDENCE = frozenset({"step_series"})

# Views whose facts are longitudinal. Online streaming uses `window`; offline batch
# uses the trace's natural temporal dimensions (epoch/step/time_range). Everything
# else is spatial/one-shot. See dfanalyzer docs/window-as-longitudinal-axis.md.
TEMPORAL_VIEW_TYPES = {"window", "epoch", "step", "time_range"}
# The longitudinal coordinate field carried by each temporal view (its axis), so the
# diagnoser keys persistence/trend on the right number per view_type.
TEMPORAL_COORD = {"window": "window_index", "epoch": "epoch",
                  "step": "step", "time_range": "time_bucket"}

_shutdown_requested = False


def _sigterm_handler(signum, frame):
    del signum, frame
    global _shutdown_requested
    _shutdown_requested = True


def install_shutdown_handler():
    """Install the SIGTERM handler. No-op off the main thread.

    `signal.signal` raises ValueError anywhere but the main thread, and under the Option C node
    agent (LIVEFLOW-ARCHITECTURE.md sec 6) this diagnoser runs as ONE THREAD alongside the
    analyzer and optimizer rather than owning a process. Signal disposition is process-wide, so a
    stage thread was never the right place to set it.

    Same change as dfanalyzer's and dfoptimizer's install_shutdown_handler. All three components
    made this assumption independently, because until now each was always its own process.
    """
    global _shutdown_requested
    _shutdown_requested = False
    if threading.current_thread() is not threading.main_thread():
        return
    signal.signal(signal.SIGTERM, _sigterm_handler)


class Diagnoser:
    def __init__(self, trend_strategy: str = "fixed", trend_lookback: int = 3,
                 **trend_kwargs):
        from .state import DiagnosisStateStore

        self.state = DiagnosisStateStore()
        self._trend: TrendStrategy = get_trend_strategy(
            trend_strategy, lookback=trend_lookback, **trend_kwargs,
        )
        # Which observation's evidence metrics get forwarded in a finding (see _build_findings):
        #   "peak"    (default, historical): the max-severity observation over the whole run.
        #   "current": the observation for the window being emitted -- required by a CLOSED-LOOP
        #              controller, which must act on THIS window's metrics.
        # DEFAULT IS "current". "peak" forwards the metrics of the highest-severity observation,
        # which is silently broken for every threshold-free rule set: those emit a CONSTANT
        # severity, so max() ties, returns the FIRST observation, and every finding thereafter
        # carries window 0's metrics forever. Measured on DLIO: ten consecutive findings with
        # byte-identical fetch/compute times (input 2.4045, compute 1.2722, wall 3.6767) while the
        # analyzer underneath was emitting fetch 3.05, 1.81, 2.38, 1.36, 2.23, ... per window. A
        # planner that learns from the objective cannot learn anything from that, and nothing in
        # the logs says the values are stale.
        #
        # Only setup_env_halo3d.sh set "current", and halo3d was the one workload already running
        # threshold-free rules -- so the coupling was known and applied in exactly one place.
        # Now that threshold-free is the standing direction, the safe default is the one that
        # works with it. DFDIAGNOSER_METRICS_FROM=peak restores the old behaviour for reproducing
        # earlier gated runs.
        self._metrics_from = os.environ.get("DFDIAGNOSER_METRICS_FROM", "current").lower()
        # Native control-window facts carry their authoritative identity in the
        # envelope.  Legacy epoch facts retain arrival-order compatibility.
        self._last_fact_window_index = self.state.current_window
        self._last_facts_native_window = False
        self._last_facts_carried_window = False

    def diagnose_file(self, path: str, metric_boundaries: dict = {}):
        """Offline diagnosis from an analyzer output=file bundle dir: replay its
        facts.jsonl into findings. Scoring/fact-building lives in the analyzer,
        so the diagnoser is purely a fact consumer."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Bundle directory {path} does not exist")
        if not os.path.isdir(path):
            raise NotADirectoryError(f"Bundle path {path} is not a directory")

        facts_path = os.path.join(path, "facts.jsonl")
        if not os.path.exists(facts_path):
            raise ValueError(f"Bundle directory {path} does not contain facts.jsonl")
        return DiagnosisResult(findings=self._replay_facts(facts_path))

    def diagnose_checkpoint(self, checkpoint_dir: str, metric_boundaries: dict = {}):
        """Offline diagnosis from a DFAnalyzer checkpoint dir (the intermediate
        ``_flat_view_*.parquet`` / ``_raw_stats_*.json`` views) instead of a facts
        bundle. The checkpoint has no facts, so we derive them rule-free with the
        analyzer's metric builder (slope facts over ``*_ops_slope`` columns) and
        replay through the same pipeline as the bundle/streaming paths."""
        import glob
        import pandas as pd

        if not os.path.exists(checkpoint_dir):
            raise FileNotFoundError(f"Checkpoint directory {checkpoint_dir} does not exist")
        if not os.path.isdir(checkpoint_dir):
            raise NotADirectoryError(f"Checkpoint path {checkpoint_dir} is not a directory")

        flat_view_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "_flat_view_*.parquet")))
        if not flat_view_paths:
            raise ValueError(
                f"Checkpoint directory {checkpoint_dir} contains no _flat_view_*.parquet "
                "views. Run dfanalyzer with analyzer.checkpoint=True first."
            )

        flat_views = {
            self._checkpoint_view_key(p): pd.read_parquet(p) for p in flat_view_paths
        }
        raw_stats = self._load_checkpoint_raw_stats(checkpoint_dir)
        envelope = self._build_checkpoint_fact_envelope(flat_views, raw_stats)
        return DiagnosisResult(
            findings=self._replay_fact_envelopes([envelope], source=checkpoint_dir)
        )

    @staticmethod
    def _checkpoint_view_key(path: str):
        """``_flat_view_time_range_1.parquet`` -> ``("time_range",)``: strip the
        prefix, ``.parquet``, and the trailing ``_<time_granularity>``."""
        import re

        name = os.path.basename(path)
        name = name[len("_flat_view_"):] if name.startswith("_flat_view_") else name
        name = name[: -len(".parquet")] if name.endswith(".parquet") else name
        name = re.sub(r"_\d+$", "", name)
        return (name,)

    @staticmethod
    def _load_checkpoint_raw_stats(checkpoint_dir: str) -> dict:
        """Load ``_raw_stats_*.json``; return {} if absent."""
        import glob

        for p in sorted(glob.glob(os.path.join(checkpoint_dir, "_raw_stats_*.json"))):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError):
                continue
        return {}

    def _build_checkpoint_fact_envelope(self, flat_views, raw_stats) -> dict:
        """Derive facts from the flat views with the analyzer's metric builder and
        package them as an ``analyzer.fact-envelope.v1`` dict. Import is lazy so the
        bundle/streaming paths stay free of the analyzer dependency."""
        try:
            from dftracer.analyzer.fact_engine import MetricFactBuilder
            from dftracer.analyzer.types import FactEnvelope, FactEnvelopeContext
        except ImportError as exc:
            raise ImportError(
                "diagnose_checkpoint derives facts from checkpoint flat views and "
                "needs the analyzer's metric fact builder. Install DFAnalyzer "
                "(pip install dftracer-analyzer) or diagnose an output=file fact "
                "bundle with diagnose_file instead."
            ) from exc

        layers = self._layers_from_flat_views(flat_views)
        builder = MetricFactBuilder(layers=layers, default_emit_mode="aggregate")
        facts_by_view = builder.evaluate(flat_views=flat_views, raw_stats=raw_stats)

        facts = []
        for view_facts in facts_by_view.values():
            for fact in view_facts:
                fact.finalize_id()
                facts.append(fact)

        context = FactEnvelopeContext(
            layers=layers,
            view_types=[view_key[-1] for view_key in flat_views],
            time_granularity=raw_stats.get("time_granularity") if isinstance(raw_stats, dict) else None,
            time_resolution=raw_stats.get("time_resolution") if isinstance(raw_stats, dict) else None,
            total_event_count=raw_stats.get("total_event_count") if isinstance(raw_stats, dict) else None,
        )
        logger.info(
            "diagnoser.checkpoint.facts_built",
            fact_count=len(facts),
            layers=layers,
            views=[view_key[-1] for view_key in flat_views],
        )
        return FactEnvelope(context=context, facts=facts).to_dict()

    @staticmethod
    def _layers_from_flat_views(flat_views) -> list:
        """Discover the layer set from the ``<layer>_ops_slope`` columns."""
        suffix = "_ops_slope"
        layers = set()
        for df in flat_views.values():
            for col in df.columns:
                if col.endswith(suffix):
                    layers.add(col[: -len(suffix)])
        return sorted(layers)

    def diagnose_facts(self, facts_path: str, output_handler=None) -> DiagnosisResult:
        """Offline replay of saved analyzer fact envelopes -> findings, with no
        Mofka/streaming dependency. ``facts_path`` may be a ``.jsonl`` file (one
        ``analyzer.fact-envelope.v1`` object per line) or a directory of
        per-window envelope ``.json`` files."""
        if not os.path.exists(facts_path):
            raise FileNotFoundError(f"Facts path {facts_path} does not exist")
        result = DiagnosisResult(findings=self._replay_facts(facts_path))
        if output_handler is not None:
            output_handler(result)
        return result

    def _replay_facts(self, facts_path: str):
        """Replay fact envelopes through the same longitudinal pipeline the Mofka
        stream uses, then build findings. Shared by diagnose_facts and diagnose_file.
        current_window is aligned to each fact's window coordinate on ingest
        (record_fact), so a single envelope spanning many windows/epochs still
        accumulates persistence and matches the online path (online/offline parity)."""
        return self._replay_fact_envelopes(
            self._read_fact_envelopes(facts_path), source=facts_path,
        )

    def _replay_fact_envelopes(self, envelopes, source: str = "<memory>"):
        """Ingest an iterable of fact-envelope dicts through the longitudinal
        pipeline and build findings. Transport-agnostic core shared by the file
        bundle replay (``_replay_facts``) and the in-memory checkpoint path
        (``diagnose_checkpoint``), so all offline sources produce identical
        findings."""
        with console_block("Replay fact envelopes"):
            window_count = 0
            for envelope in envelopes:
                self._ingest_fact_envelope(envelope)
                window_count += 1
        logger.info("diagnoser.facts.replayed", windows=window_count, path=source)

        findings = self._build_longitudinal_summary()
        for finding in findings:
            logger.info(
                "diagnoser.finding",
                finding_type=finding.finding_type,
                scope=finding.scope,
                view_type=finding.view_type,
                motif=finding.motif,
                severity=finding.severity,
                prevalence=round(finding.trend.prevalence, 4),
                persistence=finding.trend.persistence,
                trend_direction=finding.trend.trend_direction,
                summary=finding.summary,
            )
        return findings

    @staticmethod
    def _read_fact_envelopes(facts_path: str):
        """Yield fact-envelope dicts from a ``.jsonl`` file (one per line) or a
        directory of per-window envelope ``.json`` files (sorted by name)."""
        if os.path.isdir(facts_path):
            paths = sorted(glob.glob(os.path.join(facts_path, "*.json")))
            if not paths:
                raise ValueError(f"No .json envelope files found in {facts_path}")
            for p in paths:
                with open(p, "r", encoding="utf-8") as f:
                    yield json.load(f)
        else:
            with open(facts_path, "r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON on line {line_no} of {facts_path}: {exc}"
                        ) from exc

    def diagnose_mofka(
        self,
        group_file: str,
        topic_name: str,
        metric_boundaries: dict = {},
        stop_name: str = "end",
        output_handler=None,
        consumer_name: str = "",
        idle_timeout_sec: int = 0,
        pull_timeout_ms: int = 1000,
        output_topic: str = "",
    ):
        from .streaming.transport import ack_event, open_consumer, open_producer

        output_handler = output_handler or (lambda result: None)

        driver, consumer = open_consumer(
            group_file, topic_name, consumer_name=consumer_name or None
        )

        # Open producer for publishing findings to optimizer
        findings_producer = None
        if output_topic:
            try:
                _, findings_producer = open_producer(group_file, output_topic)
                logger.info("diagnoser.findings_producer.open", topic=output_topic)
            except Exception:
                logger.warning("diagnoser.findings_producer.failed", exc_info=True)

        event_count = 0
        flat_view_count = 0
        facts_count = 0
        error_count = 0
        last_event_time = None  # None until first event received
        upstream_eos = False

        logger.info(
            "diagnoser.stream.start",
            topic=topic_name,
            idle_timeout_sec=idle_timeout_sec,
            pull_timeout_ms=pull_timeout_ms,
        )

        try:
            install_shutdown_handler()
            timeout_count = 0
            wait_ms = pull_timeout_ms if pull_timeout_ms > 0 else 1000

            future = consumer.pull()
            while not _shutdown_requested:
                # Check idle timeout (only after first event received)
                now = time.monotonic()
                if (
                    last_event_time is not None
                    and idle_timeout_sec > 0
                    and (now - last_event_time) >= idle_timeout_sec
                ):
                    logger.info(
                        "diagnoser.stream.idle_timeout",
                        idle_sec=round(now - last_event_time, 1),
                        threshold_sec=idle_timeout_sec,
                        timeout_count=timeout_count,
                    )
                    break

                # Wait on current future; timeout is raised as exception
                try:
                    event = future.wait(timeout_ms=wait_ms)
                except Exception as ex:
                    ex_msg = str(ex).lower()
                    if "timeout" in ex_msg:
                        timeout_count += 1
                        continue
                    raise

                if event is None:
                    timeout_count += 1
                    continue

                last_event_time = time.monotonic()
                event_count += 1
                raw_metadata = event.metadata if hasattr(event, "metadata") else None
                if isinstance(raw_metadata, dict):
                    metadata = raw_metadata
                elif isinstance(raw_metadata, str):
                    try:
                        metadata = json.loads(raw_metadata)
                    except (ValueError, TypeError):
                        metadata = {"raw": raw_metadata}
                else:
                    metadata = {}

                artifact_type = metadata.get("artifact_type", "flat_view")
                payload = event.data
                payload_size = 0
                if payload is not None:
                    if isinstance(payload, list):
                        payload_size = sum(len(p) for p in payload)
                    elif isinstance(payload, (bytes, bytearray)):
                        payload_size = len(payload)

                logger.info(
                    "diagnoser.event.received",
                    event_index=event_count,
                    artifact_type=artifact_type,
                    metadata_keys=list(metadata.keys()),
                    payload_size=payload_size,
                    timeouts_before=timeout_count,
                )
                timeout_count = 0

                # Check for stop sentinel
                if metadata.get("name") == stop_name:
                    logger.info("diagnoser.stream.stop_sentinel", event_count=event_count)
                    ack_event(event)
                    upstream_eos = True
                    break

                try:
                    if artifact_type == "analysis_facts":
                        touched_keys = self._handle_analysis_facts(event, metadata)
                        facts_count += 1
                        # Emit only current-window control findings so the
                        # optimizer acts on fresh state rather than replayed
                        # longitudinal snapshots.
                        if findings_producer is not None:
                            control_findings = self._build_control_findings(
                                window_index=self._last_fact_window_index,
                                touched_keys=touched_keys,
                            )
                            if control_findings:
                                self._publish_findings(
                                    findings_producer,
                                    control_findings,
                                    publish_mode="control",
                                )
                                logger.info(
                                    "diagnoser.findings.control",
                                    count=len(control_findings),
                                    window=self._last_fact_window_index,
                                )
                            # The complete native facts envelope has now been consumed
                            # and every control finding was published in FIFO order.
                            # Scoring diagnostic flat views is not on the control path.
                            if self._last_facts_native_window:
                                self._publish_window_completion(findings_producer, {
                                    "view_type": "window",
                                    "window_index": self._last_fact_window_index,
                                })
                    else:
                        # Non-facts artifacts (e.g. flat views) are ignored: the
                        # diagnoser is a pure fact consumer now (scoring/fact-building
                        # moved to the analyzer).
                        flat_view_count += 1
                        # A window flat view is the analyzer's completion watermark.
                        # It may follow a fact-bearing window or be the only artifact
                        # for a no-fact window.  It never represents a diagnosis, and
                        # therefore cannot initiate control by itself.
                        if findings_producer is not None:
                            self._publish_window_completion(
                                findings_producer, metadata
                            )
                except Exception:
                    error_count += 1
                    logger.exception(
                        "diagnoser.event.error",
                        artifact_type=artifact_type,
                        event_index=event_count,
                    )

                # Facts that carry their own window coordinate already aligned
                # current_window on ingest. Only coordinate-less facts still
                # advance it by arrival order.
                if artifact_type == "analysis_facts" and not self._last_facts_carried_window:
                    self.state.advance_window()
                ack_event(event)
                future = consumer.pull()

            if _shutdown_requested:
                logger.info("diagnoser.stream.stop_signal", signal="SIGTERM")

        finally:
            logger.info(
                "diagnoser.stream.done",
                event_count=event_count,
                flat_view_count=flat_view_count,
                facts_count=facts_count,
                error_count=error_count,
            )

            # Build longitudinal summary
            findings = self._build_longitudinal_summary()
            if findings:
                for finding in findings:
                    logger.info(
                        "diagnoser.finding",
                        finding_type=finding.finding_type,
                        scope=finding.scope,
                        layer=finding.layer,
                        motif=finding.motif,
                        severity=finding.severity,
                        confidence=round(finding.confidence, 4),
                        prevalence=round(finding.trend.prevalence, 4),
                        persistence=finding.trend.persistence,
                        support_windows=finding.trend.support_windows,
                        last_seen_window=finding.trend.last_seen_window,
                        trend_direction=finding.trend.trend_direction,
                        opportunity_tags=finding.opportunity_tags,
                        contributing_facts=finding.contributing_facts,
                        summary=finding.summary,
                    )

                # Publish findings to Mofka for optimizer consumption
                if findings_producer is not None:
                    self._publish_findings(
                        findings_producer,
                        findings,
                        publish_mode="summary",
                    )

            # EOS is a FIFO boundary, not an idle timeout.  Forward it only after any
            # longitudinal summary, so the optimizer drains every finding before terminating.
            if upstream_eos and findings_producer is not None:
                findings_producer.push(metadata={"name": stop_name}, data=b"")
                findings_producer.flush()
                logger.info("diagnoser.stream.stop_forwarded", stop_name=stop_name)

            del consumer
            del driver

    def diagnose_zmq(
        self,
        address: str,
        bind: bool = True,
        metric_boundaries: dict = {},
        stop_name: str = "end",
        output_address: str = "",
        output_bind: bool = True,
        idle_timeout_sec: float = 10.0,
        poll_timeout_ms: int = 1000,
    ) -> DiagnosisResult:
        """ZMQ streaming consumer mirroring diagnose_mofka. Pulls analyzer fact
        envelopes (multipart [metadata_json, payload], matching analyzer ZMQOutput)
        off a PULL socket, ingests them through the shared transport-agnostic core,
        optionally streams control findings to a PUSH output socket, and returns the
        longitudinal summary on idle timeout / stop sentinel / shutdown."""
        import zmq
        from .streaming.zmq_io import open_consumer, open_producer

        context, consumer = open_consumer(address, bind=bind)
        poller = zmq.Poller()
        poller.register(consumer, zmq.POLLIN)

        out_ctx = findings_producer = None
        if output_address:
            try:
                out_ctx, findings_producer = open_producer(output_address, bind=output_bind)
                logger.info("diagnoser.findings_producer.open", address=output_address)
            except Exception:
                logger.warning("diagnoser.findings_producer.failed", exc_info=True)

        facts_count = 0
        last_event_time = None
        logger.info("diagnoser.zmq.start", address=address, idle_timeout_sec=idle_timeout_sec)
        install_shutdown_handler()
        try:
            while not _shutdown_requested:
                socks = dict(poller.poll(timeout=poll_timeout_ms))
                if consumer not in socks:
                    if (last_event_time is not None and idle_timeout_sec > 0
                            and (time.monotonic() - last_event_time) >= idle_timeout_sec):
                        logger.info("diagnoser.zmq.idle_timeout",
                                    idle_sec=round(time.monotonic() - last_event_time, 1))
                        break
                    continue
                parts = consumer.recv_multipart()
                last_event_time = time.monotonic()
                if not parts:
                    continue
                try:
                    metadata = json.loads(parts[0].decode("utf-8"))
                except (ValueError, TypeError):
                    metadata = {}
                if metadata.get("name") == stop_name:
                    logger.info("diagnoser.zmq.stop_sentinel", facts_count=facts_count)
                    break
                artifact_type = metadata.get("artifact_type", "flat_view")
                try:
                    if artifact_type == "analysis_facts" and len(parts) > 1:
                        envelope = json.loads(parts[1].decode("utf-8"))
                        touched_keys = self._ingest_fact_envelope(envelope)
                        facts_count += 1
                        if findings_producer is not None:
                            control = self._build_control_findings(
                                window_index=self.state.current_window,
                                touched_keys=touched_keys,
                            )
                            if control:
                                self._publish_findings_zmq(findings_producer, control, "control")
                    # else: non-facts (flat_view) ignored -- the diagnoser is a pure
                    # fact consumer (scoring/fact-building live in the analyzer).
                except Exception:
                    logger.exception("diagnoser.zmq.event_error", artifact_type=artifact_type)
        finally:
            findings = self._build_longitudinal_summary()
            logger.info("diagnoser.zmq.done", facts_count=facts_count, findings=len(findings))
            if findings_producer is not None:
                try:
                    self._publish_findings_zmq(findings_producer, findings, "summary")
                finally:
                    findings_producer.close(linger=0)
                    out_ctx.term()
            consumer.close(linger=0)
            context.term()
        return DiagnosisResult(findings=findings)

    def _publish_findings_zmq(self, producer, findings, publish_mode="summary"):
        """Send findings over a ZMQ PUSH socket as multipart [metadata, wire_dict],
        the diagnosis_findings -> optimizer hop (mirrors the Mofka publish)."""
        for finding in findings:
            metadata = {
                "artifact_type": "diagnosis_finding",
                "publish_mode": publish_mode,
                "finding_type": finding.finding_type,
                "scope": finding.scope,
            }
            producer.send_multipart([
                json.dumps(metadata).encode("utf-8"),
                json.dumps(finding.to_wire_dict()).encode("utf-8"),
            ])

    def _handle_analysis_facts(self, event, metadata):
        """Mofka-path wrapper: decode the event payload into a fact envelope,
        then delegate to the shared, transport-agnostic ingest core so the
        streaming and offline paths accumulate state identically."""
        payload = event.data
        if payload is None:
            logger.warning("diagnoser.analysis_facts.no_data")
            return set()
        if isinstance(payload, list):
            if not payload:
                logger.warning("diagnoser.analysis_facts.empty_payload")
                return set()
            payload = b"".join(payload)

        envelope = json.loads(payload.decode("utf-8"))
        return self._ingest_fact_envelope(envelope)

    def _ingest_fact_envelope(self, envelope: dict):
        """Accumulate one analyzer fact envelope into longitudinal state.

        Transport-agnostic: shared verbatim by the Mofka stream path
        (``_handle_analysis_facts``) and the offline replay path
        (``diagnose_facts``). Because both feed the same envelope dicts produced
        by ``AnalysisResult.to_fact_envelope()``, online and offline produce
        byte-identical findings. Returns the set of (fact_type, scope) keys
        touched in this window.
        """
        from .state import FactObservation

        facts = envelope.get("facts", [])

        native_windows = set()
        for fact in facts:
            window = fact.get("window", {}) if isinstance(fact, dict) else {}
            # A proc_name fact may be sourced from the diagnostic view while
            # carrying the analyzer-owned completed control-window identity.
            # Native ordering depends on that identity, not on pretending the
            # source view itself is the aggregate window view.
            if isinstance(window, dict) and window.get("window") is not None:
                value = window.get("window")
                try:
                    native_windows.add(int(value))
                except (TypeError, ValueError):
                    raise ValueError("native window fact is missing an integer window identity")
        if native_windows:
            if any(
                not isinstance((fact.get("window", {}) if isinstance(fact, dict) else {}), dict)
                or (fact.get("window", {}) if isinstance(fact, dict) else {}).get("window") is None
                for fact in facts
            ):
                raise ValueError("native control facts envelope mixes missing window provenance")
            if len(native_windows) != 1:
                raise ValueError("one facts envelope cannot mix native control windows")
            authoritative_window = native_windows.pop()
            if authoritative_window < self._last_fact_window_index:
                raise ValueError(
                    "native control window arrived out of order: %s < %s"
                    % (authoritative_window, self._last_fact_window_index)
                )
            self.state.current_window = authoritative_window
            self._last_fact_window_index = authoritative_window
            self._last_facts_native_window = True
        else:
            self._last_fact_window_index = self.state.current_window
            self._last_facts_native_window = False

        logger.info(
            "analysis_facts.received",
            fact_count=len(facts),
            view_type=envelope.get("view_type", "unknown"),
        )

        touched_keys = set()
        self._last_facts_carried_window = self._last_facts_native_window
        for fact in facts:
            metrics = fact.get("evidence", {}).get("metrics", {})
            if metrics.get("liveflow_v1_attribution") == 1.0 and metrics.get("planner_history_ready") != 1:
                logger.info("diagnoser.liveflow_v1.startup_skipped", window=self._last_fact_window_index)
                continue
            logger.debug("diagnoser.fact.detail", **fact)
            # severity is a nested dict: {"score": float, "label": str, ...}
            severity = fact.get("severity", {})
            if isinstance(severity, dict):
                severity_score = severity.get("score", 0)
                severity_label = severity.get("label", "unknown")
            else:
                severity_score = float(severity) if severity else 0
                severity_label = "unknown"

            # The fact's window carries its view_type, the analysis window (the
            # longitudinal coordinate for temporal views), and epoch/step metadata.
            window = fact.get("window", {})
            view_type = window.get("view_type") if isinstance(window, dict) else None
            epoch = window.get("epoch") if isinstance(window, dict) else None
            # Select the longitudinal coordinate by the view's axis: window->window_index,
            # epoch->epoch, step->step, time_range->time_bucket.
            coord_field = TEMPORAL_COORD.get(view_type)
            fact_coord = (window.get(coord_field)
                          if (isinstance(window, dict) and coord_field) else None)
            if view_type in TEMPORAL_VIEW_TYPES and fact_coord is not None:
                self._last_facts_carried_window = True

            # scope is a nested dict: {"entity": str|null, "layer": str|null, ...}.
            # Two-level scope keyed off the fact's view_type:
            #   aggregate fact (entity is None / "window") -> "layer:view_type"
            #       (whole-view rollup, e.g. "reader_posix:file_name", "app:epoch")
            #   detail fact (entity set)                  -> "layer:view_type:entity"
            #       (per-entity, e.g. "reader_posix:file_name:/d/x.npz", "app:epoch:5")
            scope = fact.get("scope", "global")
            if isinstance(scope, dict):
                node = scope.get("node", "")
                layer = scope.get("layer")
                raw_entity = scope.get("entity")
                base = view_type or "global"
                if layer:
                    base = f"{layer}:{base}"
                entity = "" if raw_entity is None else str(raw_entity)
                if entity and entity != "window":
                    scope_key = f"{base}:{entity}"
                else:
                    scope_key = base
                # Per-node scope: prepend node for independent tracking
                if node:
                    scope_key = f"node:{node}:{scope_key}"
            else:
                scope_key = str(scope)

            obs = FactObservation(
                # A native control window identifies the whole envelope. Otherwise
                # temporal facts are keyed on the coordinate they carry, and
                # spatial facts fall back to the current window.
                window_index=(
                    self._last_fact_window_index
                    if self._last_facts_native_window
                    else fact_coord
                    if (view_type in TEMPORAL_VIEW_TYPES and fact_coord is not None)
                    else self.state.current_window
                ),
                epoch=epoch,
                severity_score=severity_score,
                severity_label=severity_label,
                evidence=fact.get("evidence", {}),
                opportunity_tags=fact.get("opportunity_tags", []),
                suppresses_tags=fact.get("suppresses_tags", []),
                view_type=view_type,
            )
            key = (fact.get("fact_type", "unknown"), scope_key)
            self.state.record_fact(key, obs)
            touched_keys.add(key)

            logger.info(
                "diagnoser.fact.recorded",
                window_index=self._last_fact_window_index,
                fact_type=fact.get("fact_type"),
                scope=scope_key,
                view_type=view_type,
                severity_score=round(severity_score, 3),
                severity_label=severity_label,
                opportunity_tags=fact.get("opportunity_tags", []),
                epoch=epoch,
            )

        if not self._last_facts_native_window:
            # Coordinate-carrying facts move current_window during ingest.
            self._last_fact_window_index = self.state.current_window

        return touched_keys

    def _build_control_findings(self, window_index: int, touched_keys):
        return self._build_findings(
            window_index=window_index,
            touched_keys=touched_keys,
        )

    def _build_longitudinal_summary(self):
        return self._build_findings()

    def _build_findings(self, window_index: Optional[int] = None, touched_keys=None):
        from .types import DiagnosisFinding, TrendEvidence

        findings = []
        tracker_map = dict(self.state.all_trackers())
        total_windows = self.state.effective_total_windows()

        for key in sorted(tracker_map):
            tracker = tracker_map[key]
            if touched_keys is not None and key not in touched_keys:
                continue
            if window_index is not None and not tracker.observed_in_window(window_index):
                continue

            fact_type, scope = key
            prevalence = tracker.prevalence(total_windows=total_windows)
            persistence = tracker.persistence()
            support_windows = tracker.support_windows()
            last_seen_window = tracker.last_seen_window()

            if not tracker.observations:
                continue

            onset_window = tracker.observations[0].window_index
            peak_obs = max(tracker.observations, key=lambda o: o.severity_score)
            peak_window = peak_obs.window_index
            if last_seen_window is None:
                last_seen_window = peak_window

            # Determine trend direction via pluggable strategy
            severity_series = [o.severity_score for o in tracker.observations]
            trend_direction = self._trend.compute(severity_series)

            trend = TrendEvidence(
                prevalence=prevalence,
                persistence=persistence,
                onset_window=onset_window,
                peak_severity_window=peak_window,
                last_seen_window=last_seen_window,
                support_windows=support_windows,
                trend_direction=trend_direction,
            )

            # Motif classification
            motif, recommendation, confidence, contributing_facts = self._classify_motif(
                fact_type,
                scope,
                tracker,
                prevalence,
                persistence,
                onset_window,
                trend_direction,
                tracker_map,
                total_windows,
            )

            # Collect all opportunity_tags from observations (deduplicated, ordered)
            all_tags = []
            seen_tags = set()
            all_suppresses = []
            seen_suppresses = set()
            for obs in tracker.observations:
                for tag in obs.opportunity_tags:
                    if tag not in seen_tags and tag != "none":
                        all_tags.append(tag)
                        seen_tags.add(tag)
                for tag in obs.suppresses_tags:
                    if tag not in seen_suppresses:
                        all_suppresses.append(tag)
                        seen_suppresses.add(tag)

            summary = self._build_finding_summary(
                fact_type=fact_type,
                scope=scope,
                motif=motif,
                prevalence=prevalence,
                persistence=persistence,
                trend_direction=trend_direction,
                peak_obs=peak_obs,
                contributing_facts=contributing_facts,
            )

            layer, _ = self._split_scope(scope)
            # view_type is consistent within a tracker since the scope key
            # derives from it; take it from the peak obs.
            view_type = peak_obs.view_type
            # Forward evidence metrics from the peak observation so the
            # optimizer can compute target values (e.g., Amdahl's Law).
            # DFDIAGNOSER_METRICS_FROM=current instead forwards THIS window's observation. Needed for
            # closed-loop control: with a threshold-free rule (constant severity_score) every
            # observation ties, so max() returns the FIRST one and every finding would carry the
            # stale window-1 metrics forever (observed: 20 identical findings while persistence 1..20).
            src_obs = peak_obs
            if self._metrics_from == "current" and tracker.observations:
                cur = ([o for o in tracker.observations if o.window_index == window_index]
                       if window_index is not None else [])
                src_obs = cur[-1] if cur else tracker.observations[-1]
            peak_metrics = self._observation_metrics(src_obs)
            # Filter to float-convertible, non-null values only.
            # The fact engine converts NaN/NA to None via _to_scalar,
            # so we must handle None explicitly.
            key_metrics = {}
            for k, v in peak_metrics.items():
                if v is None:
                    continue
                if k in _STRING_EVIDENCE:
                    # The window's per-step series travels as one string (dfoptimizer/step_series.py).
                    if isinstance(v, str) and v:
                        key_metrics[k] = v
                    continue
                try:
                    fv = float(v)
                    # Skip NaN (can appear if _to_scalar didn't catch it)
                    if fv != fv:  # NaN check
                        continue
                    key_metrics[k] = fv
                except (TypeError, ValueError):
                    pass
            finding = DiagnosisFinding(
                finding_type=fact_type,
                scope=scope,
                layer=layer,
                motif=motif,
                severity=peak_obs.severity_label,
                severity_score=peak_obs.severity_score,
                confidence=confidence,
                trend=trend,
                contributing_facts=contributing_facts,
                recommendation_bundle=recommendation,
                summary=summary,
                opportunity_tags=all_tags,
                suppresses_tags=all_suppresses,
                key_metrics=key_metrics,
                view_type=view_type,
            )
            findings.append(finding)

        return findings

    @staticmethod
    def _split_scope(scope: str) -> Tuple[Optional[str], str]:
        layer, sep, entity = scope.partition(":")
        if sep:
            return layer, entity
        return None, scope

    @staticmethod
    def _observation_metrics(observation) -> Dict[str, Any]:
        if not isinstance(observation.evidence, dict):
            return {}
        metrics = observation.evidence.get("metrics", {})
        return metrics if isinstance(metrics, dict) else {}

    @staticmethod
    def _metric_by_suffix(metrics: Dict[str, Any], suffix: str) -> Optional[float]:
        for key, value in metrics.items():
            if not key.endswith(suffix):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None

    def _dominant_imbalance_side(self, fact_type: str, observation) -> Optional[str]:
        metrics = self._observation_metrics(observation)
        if fact_type == "operation_imbalance":
            read_value = self._metric_by_suffix(metrics, "read_count_sum")
            write_value = self._metric_by_suffix(metrics, "write_count_sum")
        elif fact_type == "size_imbalance":
            read_value = self._metric_by_suffix(metrics, "read_size_sum")
            write_value = self._metric_by_suffix(metrics, "write_size_sum")
        else:
            return None

        if read_value is None or write_value is None or read_value == write_value:
            return None
        return "read" if read_value > write_value else "write"

    def _build_finding_summary(
        self,
        *,
        fact_type: str,
        scope: str,
        motif: str,
        prevalence: float,
        persistence: int,
        trend_direction: str,
        peak_obs,
        contributing_facts: List[Tuple[str, str]],
    ) -> str:
        metrics = self._observation_metrics(peak_obs)
        parts = [
            f"{fact_type}({scope})",
            f"motif={motif}",
            f"prevalence={prevalence:.2f}",
            f"persistence={persistence}",
            f"trend={trend_direction}",
        ]

        if fact_type == "metadata_dominance":
            peak_share = self._metric_by_suffix(metrics, "metadata_time_frac_parent")
            if peak_share is not None:
                parts.append(f"peak_metadata_share={peak_share:.2f}")
        elif fact_type == "small_read_dominance":
            peak_share = self._metric_by_suffix(metrics, "read_time_frac_parent")
            peak_size = self._metric_by_suffix(metrics, "read_size_mean")
            if peak_share is not None:
                parts.append(f"peak_read_share={peak_share:.2f}")
            if peak_size is not None:
                parts.append(f"peak_mean_size_mib={peak_size / (1024 ** 2):.3f}")
        elif fact_type == "small_write_dominance":
            peak_share = self._metric_by_suffix(metrics, "write_time_frac_parent")
            peak_size = self._metric_by_suffix(metrics, "write_size_mean")
            if peak_share is not None:
                parts.append(f"peak_write_share={peak_share:.2f}")
            if peak_size is not None:
                parts.append(f"peak_mean_size_mib={peak_size / (1024 ** 2):.3f}")
        elif fact_type in {"operation_imbalance", "size_imbalance"}:
            ratio_suffix = "operation_imbalance_ratio" if fact_type == "operation_imbalance" else "size_imbalance_ratio"
            peak_ratio = self._metric_by_suffix(metrics, ratio_suffix)
            dominant_side = self._dominant_imbalance_side(fact_type, peak_obs)
            if dominant_side:
                parts.append(f"dominant={dominant_side}")
            if peak_ratio is not None:
                parts.append(f"peak_ratio={peak_ratio:.2f}")

        paired_facts = sorted({name for name, fact_scope in contributing_facts if fact_scope == scope and name != fact_type})
        if paired_facts:
            parts.append(f"paired_with={'+'.join(paired_facts)}")

        return ", ".join(parts)

    def _classify_motif(
        self,
        fact_type,
        scope,
        tracker,
        prevalence,
        persistence,
        onset_window,
        trend_direction,
        tracker_map: Dict[Tuple[str, str], Any],
        total_windows: int,
    ):
        contributing_facts = [(fact_type, scope)]
        layer, _ = self._split_scope(scope)

        # warmup_transient: high severity in first 1-2 windows, declining after
        if onset_window <= 1 and trend_direction == "improving" and prevalence < 0.4:
            return "warmup_transient", "none", 0.7, contributing_facts

        if fact_type == "metadata_dominance":
            if layer == "reader_posix" and prevalence > 0.5 and persistence > 2:
                return "metadata_bound", "metadata_reduction", 0.8, contributing_facts
            if layer == "checkpoint_posix" and prevalence > 0.3 and persistence > 1:
                return "checkpoint_metadata_overhead", "checkpoint_metadata_reduction", 0.75, contributing_facts

        if fact_type in {"small_read_dominance", "small_write_dominance"}:
            if layer == "reader_posix" and prevalence > 0.5 and persistence > 3:
                return "small_io_input_pressure", "investigate_small_io_reader", 0.8, contributing_facts
            if layer == "checkpoint_posix" and fact_type == "small_write_dominance" and prevalence > 0.3 and persistence > 2:
                return "checkpoint_fragmentation", "checkpoint_io_batching", 0.8, contributing_facts

        if fact_type in {"operation_imbalance", "size_imbalance"}:
            paired_fact_type = "size_imbalance" if fact_type == "operation_imbalance" else "operation_imbalance"
            paired_tracker = tracker_map.get((paired_fact_type, scope))
            if paired_tracker and paired_tracker.observations:
                current_side = self._dominant_imbalance_side(fact_type, tracker.observations[-1])
                paired_side = self._dominant_imbalance_side(paired_fact_type, paired_tracker.observations[-1])
                joint_prevalence = min(
                    prevalence,
                    paired_tracker.prevalence(total_windows=total_windows),
                )
                joint_persistence = min(persistence, paired_tracker.persistence())
                if (
                    current_side
                    and paired_side
                    and current_side == paired_side
                    and joint_prevalence > 0.4
                    and joint_persistence > 2
                ):
                    recommendation = (
                        "checkpoint_io_batching"
                        if layer == "checkpoint_posix" and current_side == "write"
                        else f"investigate_{current_side}_heavy_phase"
                    )
                    motif = (
                        "read_dominant_steady_state"
                        if current_side == "read"
                        else "write_dominant_steady_state"
                    )
                    confidence = 0.85 if joint_persistence > 3 else 0.75
                    return motif, recommendation, confidence, [(fact_type, scope), (paired_fact_type, scope)]

        # rank_skew_induced: co-occurrence of fetch_imbalance + straggler
        all_fact_types = {k[0] for k, _ in self.state.all_trackers()}
        if (
            {"fetch_rank_imbalance", "epoch_straggler"}.issubset(all_fact_types)
            and fact_type in ("fetch_rank_imbalance", "epoch_straggler")
        ):
            return "rank_skew_induced", "rank_balance_repartition", 0.75, contributing_facts

        # checkpoint_tail_risk
        if fact_type == "checkpoint_tail_skew" and prevalence > 0.3:
            return "checkpoint_tail_risk", "checkpoint_io_batching", 0.65, contributing_facts

        # persistent_pressure: prevalence > 0.5, persistence > 3 for pipeline pressure facts
        if fact_type in {"fetch_pressure", "fetch_interval_pressure"} and prevalence > 0.5 and persistence > 3:
            return "persistent_pressure", "input_pipeline_tuning", 0.8, contributing_facts

        return "unclassified", "investigate", 0.5, contributing_facts

    def _publish_findings(self, producer, findings, publish_mode: str):
        """Publish DiagnosisFindings to Mofka for optimizer consumption."""
        for finding in findings:
            logger.debug(
                "diagnoser.finding.detail",
                finding_type=finding.finding_type,
                opportunity_tags=finding.opportunity_tags,
                key_metrics=finding.key_metrics,
                severity=finding.severity,
                persistence=finding.trend.persistence,
                trend_direction=finding.trend.trend_direction,
                publish_mode=publish_mode,
            )
            # Shared serializer (parity with offline findings.json output).
            payload_dict = finding.to_wire_dict()
            payload_dict["publish_mode"] = publish_mode
            payload = json.dumps(payload_dict).encode("utf-8")
            metadata = {
                "type": "diagnosis_finding",
                "finding_type": finding.finding_type,
                "scope": finding.scope,
                "layer": finding.layer,
                "motif": finding.motif,
                "publish_mode": publish_mode,
            }
            try:
                producer.push(metadata=metadata, data=payload)
                logger.info(
                    "diagnoser.finding.published",
                    finding_type=finding.finding_type,
                    scope=finding.scope,
                    layer=finding.layer,
                    motif=finding.motif,
                    publish_mode=publish_mode,
                    tags=finding.opportunity_tags,
                    # Retain the exact serialized metrics sent downstream so a
                    # diagnostic can join finding and post-horizon fact evidence.
                    payload=payload.decode("utf-8"),
                )
            except Exception:
                logger.exception("diagnoser.finding.publish_failed")

        try:
            producer.flush()
            logger.info("diagnoser.findings.flushed", count=len(findings))
        except Exception:
            logger.exception("diagnoser.findings.flush_failed")

    def _publish_window_completion(self, producer, metadata):
        """Forward a native window watermark without creating a finding.

        The optimizer uses this only to finalize a previously accumulated
        fact-bearing window.  Missing or malformed provenance is ignored, so
        arrival order can never become a synthetic control window.
        """
        if metadata.get("view_type") != "window":
            return
        try:
            window_index = int(metadata["window_index"])
        except (KeyError, TypeError, ValueError):
            logger.warning("diagnoser.window_completion.missing_native_window")
            return
        if window_index < 0:
            logger.warning("diagnoser.window_completion.invalid_native_window",
                           window_index=window_index)
            return
        try:
            producer.push(
                metadata={"type": "control_window_complete", "window_index": window_index},
                data=json.dumps({"window_index": window_index}).encode("utf-8"),
            )
            producer.flush()
            logger.info("diagnoser.window_completion.published",
                        window_index=window_index)
        except Exception:
            logger.exception("diagnoser.window_completion.publish_failed",
                             window_index=window_index)

    def _diagnose(self, data: dict):
        pass
