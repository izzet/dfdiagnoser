import json

import pytest

from dfdiagnoser.diagnoser import Diagnoser


pytestmark = [pytest.mark.smoke, pytest.mark.full]


class _FakeEvent:
    def __init__(self, payload: bytes):
        self.data = payload


class _FakeProducer:
    def __init__(self):
        self.messages = []
        self.flushes = 0

    def push(self, *, metadata, data):
        self.messages.append((metadata, json.loads(data.decode("utf-8"))))

    def flush(self):
        self.flushes += 1


def _record_window(diagnoser: Diagnoser, facts):
    envelope = {
        "view_type": "epoch",
        "facts": facts,
    }
    # current_window is aligned to each fact's window coordinate on ingest, so no
    # explicit advance is needed (facts here carry epoch = current_window + 1).
    diagnoser._handle_analysis_facts(
        _FakeEvent(json.dumps(envelope).encode("utf-8")),
        metadata={},
    )


def _finding_for(findings, fact_type: str, scope: str):
    for finding in findings:
        if finding.finding_type != fact_type:
            continue
        if (fact_type, scope) in finding.contributing_facts:
            return finding
    raise AssertionError(f"Missing finding for {fact_type}@{scope}")


def test_handle_analysis_facts_separates_layer_scoped_trackers():
    diagnoser = Diagnoser()
    envelope = {
        "view_type": "epoch",
        "facts": [
            {
                "fact_type": "small_read_dominance",
                "scope": {"layer": "reader_posix", "entity": None, "rank_set": "all"},
                "window": {"view_type": "epoch", "epoch":1},
                "severity": {"score": 0.7, "label": "high"},
                "opportunity_tags": ["small_io_reduction"],
                "evidence": {"metrics": {"reader_posix_read_time_frac_parent": 0.8}},
            },
            {
                "fact_type": "small_read_dominance",
                "scope": {"layer": "checkpoint_posix", "entity": None, "rank_set": "all"},
                "window": {"view_type": "epoch", "epoch":1},
                "severity": {"score": 0.6, "label": "high"},
                "opportunity_tags": ["small_io_reduction"],
                "evidence": {"metrics": {"checkpoint_posix_read_time_frac_parent": 0.9}},
            },
        ],
    }

    diagnoser._handle_analysis_facts(
        _FakeEvent(json.dumps(envelope).encode("utf-8")),
        metadata={},
    )

    tracker_keys = {key for key, _ in diagnoser.state.all_trackers()}
    assert ("small_read_dominance", "reader_posix:epoch") in tracker_keys
    assert ("small_read_dominance", "checkpoint_posix:epoch") in tracker_keys


def test_native_window_identity_is_authoritative_and_never_renumbered():
    diagnoser = Diagnoser()

    def deliver(window, fact_type="input_compute_signal"):
        return diagnoser._handle_analysis_facts(
            _FakeEvent(json.dumps({
                "view_type": "window",
                "facts": [{
                    "fact_type": fact_type,
                    "scope": {"layer": "reader_posix", "entity": "window", "rank_set": "all"},
                    "window": {"view_type": "window", "window": window, "epoch": 3, "step": 17},
                    "severity": {"score": 0.7, "label": "high"},
                    "opportunity_tags": ["reader_parallelism"],
                    "evidence": {"metrics": {"active_time": 1.0}},
                }],
            }).encode("utf-8")), metadata={}
        )

    first = deliver(9)
    assert diagnoser.state.current_window == 9
    assert diagnoser._build_control_findings(9, first)[0].trend.last_seen_window == 9

    # A second envelope for the same control window remains at 9 rather than
    # becoming an arrival-order pseudo-window.
    deliver(9, fact_type="operation_family_time_disproportion")
    assert diagnoser.state.current_window == 9
    deliver(12)
    assert diagnoser.state.current_window == 12  # genuine missing-window gap survives


def test_native_window_conflict_and_out_of_order_are_rejected():
    diagnoser = Diagnoser()

    def event(windows):
        return _FakeEvent(json.dumps({
            "view_type": "window",
            "facts": [{
                "fact_type": "input_compute_signal",
                "scope": {"layer": "reader_posix", "entity": "window", "rank_set": "all"},
                "window": {"view_type": "window", "window": window},
                "severity": {"score": 0.7, "label": "high"},
                "evidence": {"metrics": {"active_time": 1.0}},
            } for window in windows],
        }).encode("utf-8"))

    with pytest.raises(ValueError, match="mix native control windows"):
        diagnoser._handle_analysis_facts(event([9, 10]), metadata={})
    diagnoser._handle_analysis_facts(event([10]), metadata={})
    with pytest.raises(ValueError, match="out of order"):
        diagnoser._handle_analysis_facts(event([9]), metadata={})


def test_proc_name_fact_keeps_source_view_and_uses_native_window_ordering():
    diagnoser = Diagnoser()
    event = _FakeEvent(json.dumps({
        "view_type": "proc_name",
        "facts": [{
            "fact_type": "operation_family_time_disproportion",
            "scope": {"layer": "reader_posix", "entity": "reader_posix_read.worker_pool", "rank_set": "all"},
            "window": {"view_type": "proc_name", "window": 17},
            "severity": {"score": 0.7, "label": "high"},
            "opportunity_tags": ["reader_parallelism"],
            "evidence": {"metrics": {"reader_posix_read_ops_slope": 0.3}},
        }],
    }).encode("utf-8"))

    diagnoser._handle_analysis_facts(event, metadata={})
    assert diagnoser.state.current_window == 17
    assert diagnoser._last_facts_native_window is True

    mixed = _FakeEvent(json.dumps({
        "view_type": "proc_name",
        "facts": [
            {"fact_type": "a", "scope": {}, "window": {"view_type": "proc_name", "window": 18}, "severity": {}},
            {"fact_type": "b", "scope": {}, "window": {"view_type": "proc_name"}, "severity": {}},
        ],
    }).encode("utf-8"))
    with pytest.raises(ValueError, match="mixes missing window provenance"):
        diagnoser._handle_analysis_facts(mixed, metadata={})


def test_window_completion_is_native_window_only_and_not_a_finding():
    diagnoser = Diagnoser()
    producer = _FakeProducer()
    diagnoser._publish_window_completion(
        producer, {"view_type": "window", "window_index": 17}
    )
    assert producer.messages == [
        ({"type": "control_window_complete", "window_index": 17}, {"window_index": 17})
    ]
    assert producer.flushes == 1

    diagnoser._publish_window_completion(
        producer, {"view_type": "proc_name", "window_index": 17}
    )
    diagnoser._publish_window_completion(producer, {"view_type": "window"})
    assert len(producer.messages) == 1


def test_build_longitudinal_summary_classifies_reader_metadata_bound():
    diagnoser = Diagnoser()

    for share in (0.61, 0.64, 0.66, 0.63):
        _record_window(
            diagnoser,
            [
                {
                    "fact_type": "metadata_dominance",
                    "scope": {"layer": "reader_posix", "entity": None, "rank_set": "all"},
                    "window": {"view_type": "epoch", "epoch":diagnoser.state.current_window + 1},
                    "severity": {"score": 0.7, "label": "high"},
                    "opportunity_tags": ["metadata_reduction"],
                    "evidence": {
                        "metrics": {
                            "reader_posix_metadata_time_frac_parent": share,
                            "reader_posix_open_time_frac_parent": share * 0.6,
                            "reader_posix_close_time_frac_parent": share * 0.2,
                            "reader_posix_seek_time_frac_parent": share * 0.1,
                            "reader_posix_stat_time_frac_parent": share * 0.1,
                        }
                    },
                }
            ],
        )

    finding = _finding_for(
        diagnoser._build_longitudinal_summary(),
        "metadata_dominance",
        "reader_posix:epoch",
    )

    assert finding.motif == "metadata_bound"
    assert finding.recommendation_bundle == "metadata_reduction"
    assert "peak_metadata_share=" in finding.summary


def test_build_longitudinal_summary_classifies_checkpoint_fragmentation():
    diagnoser = Diagnoser()

    for share, size_mib in ((0.68, 0.40), (0.72, 0.35), (0.70, 0.25)):
        _record_window(
            diagnoser,
            [
                {
                    "fact_type": "small_write_dominance",
                    "scope": {"layer": "checkpoint_posix", "entity": None, "rank_set": "all"},
                    "window": {"view_type": "epoch", "epoch":diagnoser.state.current_window + 1},
                    "severity": {"score": 0.75, "label": "high"},
                    "opportunity_tags": ["small_io_reduction"],
                    "evidence": {
                        "metrics": {
                            "checkpoint_posix_write_time_frac_parent": share,
                            "checkpoint_posix_write_size_mean": size_mib * 1024 * 1024,
                        }
                    },
                }
            ],
        )

    finding = _finding_for(
        diagnoser._build_longitudinal_summary(),
        "small_write_dominance",
        "checkpoint_posix:epoch",
    )

    assert finding.motif == "checkpoint_fragmentation"
    assert finding.recommendation_bundle == "checkpoint_io_batching"
    assert "peak_write_share=" in finding.summary


def test_build_longitudinal_summary_classifies_read_dominant_steady_state():
    diagnoser = Diagnoser()

    for epoch in range(1, 5):
        _record_window(
            diagnoser,
            [
                {
                    "fact_type": "operation_imbalance",
                    "scope": {"layer": "reader_posix", "entity": None, "rank_set": "all"},
                    "window": {"view_type": "epoch", "epoch":epoch},
                    "severity": {"score": 0.8, "label": "high"},
                    "opportunity_tags": ["read_write_rebalancing"],
                    "evidence": {
                        "metrics": {
                            "reader_posix_read_count_sum": 120.0,
                            "reader_posix_write_count_sum": 12.0,
                            "reader_posix_operation_imbalance_ratio": 9.0,
                        }
                    },
                },
                {
                    "fact_type": "size_imbalance",
                    "scope": {"layer": "reader_posix", "entity": None, "rank_set": "all"},
                    "window": {"view_type": "epoch", "epoch":epoch},
                    "severity": {"score": 0.78, "label": "high"},
                    "opportunity_tags": ["read_write_rebalancing"],
                    "evidence": {
                        "metrics": {
                            "reader_posix_read_size_sum": 128.0 * 1024 * 1024,
                            "reader_posix_write_size_sum": 8.0 * 1024 * 1024,
                            "reader_posix_size_imbalance_ratio": 15.0,
                        }
                    },
                },
            ],
        )

    finding = _finding_for(
        diagnoser._build_longitudinal_summary(),
        "operation_imbalance",
        "reader_posix:epoch",
    )

    assert finding.motif == "read_dominant_steady_state"
    assert finding.recommendation_bundle == "investigate_read_heavy_phase"
    assert ("size_imbalance", "reader_posix:epoch") in finding.contributing_facts
    assert "dominant=read" in finding.summary


def test_build_control_findings_uses_current_window_and_fresh_scope():
    diagnoser = Diagnoser()

    first_envelope = {
        "view_type": "epoch",
        "facts": [
            {
                "fact_type": "metadata_dominance",
                "scope": {"layer": "reader_posix", "entity": None, "rank_set": "all"},
                "window": {"view_type": "epoch", "epoch":1},
                "severity": {"score": 0.7, "label": "high"},
                "opportunity_tags": ["metadata_reduction"],
                "evidence": {
                    "metrics": {
                        "reader_posix_metadata_time_frac_parent": 0.64,
                    }
                },
            }
        ],
    }

    first_keys = diagnoser._handle_analysis_facts(
        _FakeEvent(json.dumps(first_envelope).encode("utf-8")),
        metadata={},
    )
    first_control = diagnoser._build_control_findings(
        window_index=diagnoser.state.current_window,
        touched_keys=first_keys,
    )

    assert len(first_control) == 1
    assert first_control[0].scope == "reader_posix:epoch"
    assert first_control[0].trend.prevalence == pytest.approx(1.0)
    assert first_control[0].trend.support_windows == 1
    # current_window is aligned to the fact's window coordinate (epoch=1), so the
    # control finding is stamped at window 1 (the real window number, not a 0-based
    # processing counter). The next envelope's coordinate advances it.
    assert first_control[0].trend.last_seen_window == 1

    second_envelope = {
        "view_type": "epoch",
        "facts": [
            {
                "fact_type": "small_write_dominance",
                "scope": {"layer": "checkpoint_posix", "entity": None, "rank_set": "all"},
                "window": {"view_type": "epoch", "epoch":2},
                "severity": {"score": 0.75, "label": "high"},
                "opportunity_tags": ["small_io_reduction"],
                "evidence": {
                    "metrics": {
                        "checkpoint_posix_write_time_frac_parent": 0.7,
                        "checkpoint_posix_write_size_mean": 0.4 * 1024 * 1024,
                    }
                },
            }
        ],
    }

    second_keys = diagnoser._handle_analysis_facts(
        _FakeEvent(json.dumps(second_envelope).encode("utf-8")),
        metadata={},
    )
    second_control = diagnoser._build_control_findings(
        window_index=diagnoser.state.current_window,
        touched_keys=second_keys,
    )

    assert len(second_control) == 1
    assert second_control[0].scope == "checkpoint_posix:epoch"
    assert second_control[0].finding_type == "small_write_dominance"
    assert all(
        finding.finding_type != "metadata_dominance"
        for finding in second_control
    )
