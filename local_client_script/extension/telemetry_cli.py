"""Interactive terminal demo for harmless synthetic Android telemetry."""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable, Sequence

from DataSet.TrainingCorpus.generator.generator import PROFILES, SyntheticGenerator


SAMPLES = (
    ("demo_benign.apk", "benign", "Low-activity baseline with occasional benign bursts."),
    ("demo_ransomware_like.apk", "ransomware_like", "Simulated file-write and rename activity."),
    ("demo_spyware_like.apk", "spyware_like", "Simulated photo/contact counters and network events."),
    ("demo_sms_like.apk", "sms_like", "Simulated SMS-event and network counters."),
    ("demo_adware_like.apk", "adware_like", "Simulated advertising and notification counters."),
)
COUNTERS = (
    "file_read_count",
    "file_write_count",
    "file_rename_count",
    "simulated_photo_access_count",
    "simulated_contact_access_count",
    "simulated_sms_event_count",
    "simulated_network_event_count",
    "simulated_ad_event_count",
    "notification_event_count",
)


def _display_name(value: str, fallback: str) -> str:
    name = value.strip().replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if not name or name in {".", ".."}:
        name = fallback
    if not name.lower().endswith(".apk"):
        name += ".apk"
    return name


def _select_sample(input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> tuple[str, str, str]:
    output_fn("Virtual APK samples (labels only; no APK files are opened or scanned):")
    for index, (apk_name, profile, description) in enumerate(SAMPLES, start=1):
        output_fn(f"  {index}. {apk_name:<32} {description}")
    while True:
        choice = input_fn("Choose a sample [1-5]: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(SAMPLES):
            return SAMPLES[int(choice) - 1]
        output_fn("Invalid choice. Enter a number from 1 to 5.")


def run_demo(
    profile: str,
    apk_name: str,
    *,
    seed: int = 42,
    observations: int = 24,
    interval_seconds: int = 5,
    delay_seconds: float = 0.6,
    output_fn: Callable[[str], None] = print,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Print a deterministic, animated report from simulated counters only."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown synthetic profile: {profile}")
    if observations < 1:
        raise ValueError("observations must be at least 1")
    if interval_seconds < 1 or delay_seconds < 0:
        raise ValueError("interval_seconds must be positive and delay_seconds cannot be negative")

    sample = next(item for item in SAMPLES if item[1] == profile)
    display_name = _display_name(apk_name, sample[0])

    output_fn("=" * 72)
    output_fn("ANDROSEM ANDROID BEHAVIOR MONITOR | DEMO")
    output_fn("=" * 72)
    output_fn("DEMO MODE: activity below is simulated; this is not an APK scan and no APK is loaded or scanned.")
    output_fn(f"APK label    : {display_name}")
    output_fn(f"Profile      : {profile}")
    output_fn(f"Scenario     : {profile} - {sample[2]}")
    output_fn(f"Seed         : {seed} | Observations: {observations} | Interval: {interval_seconds}s")
    output_fn("-" * 72)
    output_fn("[1/3] Building the scenario activity timeline...")
    rows = SyntheticGenerator(seed=seed, interval_seconds=interval_seconds).session(
        profile, observations=observations
    )
    if delay_seconds:
        sleeper(delay_seconds)

    output_fn(f"[2/3] Reviewing {len(rows)} observations and configured demo thresholds...")
    signal_observations = sum(row["threshold_exceeded"] for row in rows)
    feature_alert_observations = sum(bool(row["threshold_violations"]) for row in rows)
    if delay_seconds:
        sleeper(delay_seconds)

    output_fn("[3/3] Rendering observation-by-observation analysis:")

    previous = {counter: 0 for counter in COUNTERS}
    for row in rows:
        changes = [
            f"{counter.removesuffix('_count')} + {row[counter] - previous[counter]}"
            for counter in COUNTERS
            if row[counter] > previous[counter]
        ]
        event_text = ", ".join(changes) if changes else "no activity in this interval"
        threshold_text = "THRESHOLD SIGNAL" if row["threshold_exceeded"] else "below demo threshold"
        violations = row["threshold_violations"]
        violation_text = (
            "feature limits: " + ", ".join(
                f"{item['feature']}={item['observed']} (limit {item['threshold']})"
                for item in violations
            )
            if violations else "no feature-limit alerts"
        )
        output_fn(
            f"[{row['time_offset_seconds']:>4}s] {event_text}; "
            f"score={row['threshold_score']:.3f} ({threshold_text}); {violation_text}"
        )
        previous = {counter: row[counter] for counter in COUNTERS}
        if delay_seconds:
            sleeper(delay_seconds)

    final = rows[-1]
    output_fn("-" * 72)
    output_fn("DEMO SESSION SUMMARY")
    output_fn(f"Scenario: {profile}")
    output_fn(
        f"Observations: {len(rows)} | Overall threshold signals: {signal_observations} | "
        f"Feature-limit alert observations: {feature_alert_observations}"
    )
    output_fn("Final cumulative counters:")
    for counter in COUNTERS:
        output_fn(f"  {counter}: {final[counter]}")
    crossing = final["first_threshold_crossing_offset_seconds"]
    output_fn(f"First demo-threshold crossing: {crossing if crossing is not None else 'none'}")
    output_fn("This demo output is not a malware verdict or evidence of APK safety.")
    output_fn("=" * 72)


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(description="Run an animated Android behavior-monitor demo.")
    parser.add_argument("--profile", choices=PROFILES, help="skip the interactive virtual-sample menu")
    parser.add_argument("--apk-name", help="display label only; this file is never accessed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observations", type=int, default=24)
    parser.add_argument("--interval-seconds", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.6, help="seconds between analysis updates; use 0 for no delay")
    args = parser.parse_args(argv)

    selected = next((sample for sample in SAMPLES if sample[1] == args.profile), None) if args.profile else None
    if selected is None:
        selected = _select_sample(input_fn, output_fn)
    run_demo(
        selected[1],
        args.apk_name or selected[0],
        seed=args.seed,
        observations=args.observations,
        interval_seconds=args.interval_seconds,
        delay_seconds=args.delay,
        output_fn=output_fn,
        sleeper=sleeper,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
