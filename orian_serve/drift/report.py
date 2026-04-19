"""
report.py — Auto-generates a markdown drift report from monitor results.
"""

import time
from orian_serve.drift.concept_drift import DriftResult


def generate_report(
    results: list[DriftResult],
    output_path: str | None = None,
) -> str:
    """
    Generate a markdown drift report from a list of DriftResult objects.

    Args:
        results:     List of DriftResult from DriftMonitor.get_latest_results()
        output_path: If provided, write report to this file path

    Returns:
        Report as a markdown string
    """
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# ORIAN Drift Report",
        f"**Generated:** {ts}",
        "",
        "## Summary",
    ]

    detected = [r for r in results if r.detected]
    if not detected:
        lines.append("✅ No drift detected. All metrics within normal ranges.")
    else:
        lines.append(f"⚠️ **{len(detected)} drift type(s) detected.**")
        for r in detected:
            emoji = "🔴" if r.severity == "critical" else "🟡"
            lines.append(f"- {emoji} **{r.drift_type.value}** — {r.description}")

    lines += ["", "## Detailed Results", ""]
    lines += ["| Drift Type | Detected | Severity | Metric | Value | Threshold |"]
    lines += ["|---|---|---|---|---|---|"]
    for r in results:
        detected_icon = "✅" if not r.detected else ("🔴" if r.severity == "critical" else "🟡")
        lines.append(
            f"| {r.drift_type.value} | {detected_icon} | {r.severity} | "
            f"{r.metric_name} | {r.metric_value:.4f} | {r.threshold:.4f} |"
        )

    lines += ["", "## Recommended Actions", ""]
    severities = {r.severity for r in detected}
    if "critical" in severities:
        lines += [
            "🔴 **Critical drift detected. Immediate action recommended:**",
            "1. Review recent input data for distribution changes",
            "2. Consider retraining the model on updated data",
            "3. Check data pipeline for bugs or schema changes",
            "4. Alert the ML engineering team",
        ]
    elif "warning" in severities:
        lines += [
            "🟡 **Minor drift detected. Monitor closely:**",
            "1. Continue monitoring for escalation",
            "2. Review recent input data samples",
            "3. Schedule model evaluation on held-out recent data",
        ]
    else:
        lines.append("✅ No action required. Continue normal monitoring.")

    report = "\n".join(lines)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"[orian-drift] Report written to {output_path}")

    return report
