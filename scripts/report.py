"""Build the README tables from results/*.json and splice them in between
<!-- BEGIN:name --> / <!-- END:name --> markers."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(name: str) -> dict | None:
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def sci(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}"


def table(header: list[str], rows: list[list[str]], align: str) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(":---" if a == "l" else "---:" for a in align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def survey_table(d: dict) -> str:
    rows = []
    for r in d["rows"]:
        if r.get("distinct") is None:
            varies = f"{r['positions_differing']} of {r['variants']} positions differ"
        elif r.get("lengths_varying"):
            # padding rows: a different probe query at each context length
            upto = "up to " if r["distinct"] > 1 else ""
            varies = (f"{upto}{r['distinct']} distinct of {r['variants']} per context length; "
                      f"{r['lengths_varying']} context lengths vary")
        else:
            varies = f"{r['distinct']} distinct of {r['variants']}"
            if r.get("groups") and r["distinct"] > 1:
                varies += f" (same bits within {r['groups'].replace(' | ', ' / ')} rows)"
        rows.append([r["op"], r["source"], varies, sci(r["max_abs_diff"])])
    return table(["op", "what changes", "results for the same row", "max abs diff"], rows, "llll")


def variation_table(d: dict) -> str:
    by = {}
    order = []
    for r in d["rows"]:
        key = (r["source"], r["setting"])
        if key not in by:
            order.append(key)
        by.setdefault(key, {})[r["ops"]] = r
    rows = []
    for key in order:
        cells = by[key]
        de = cells["default"]
        extra = ""
        if "preemption" in key[0]:
            extra = f" ({de['preemptions']} preemptions, {de['recomputed_tokens']:,} tokens recomputed)"

        def pos(name: str) -> str:
            c = cells[name]
            return f"{c['positions_differing']:,}"

        rows.append([
            f"{key[0]}: {key[1]}{extra}",
            f"{de['positions_differing']:,} / {de['positions']:,}",
            sci(de["max_abs_logit_diff"]),
            f"{de['expected_flips_per_M']:.2f}",
            f"{de['diverged']}",
            pos("invariant linear only"),
            pos("invariant attention only"),
            pos("invariant"),
        ])
    return table(
        ["condition (vs. reference)", "default: positions differing", "default: max abs logit diff",
         "default: expected flips per 1M tokens", "default: sequences diverged",
         "linear only: positions differing", "attention only: positions differing", "invariant: positions differing"],
        rows, "lrrrrrrr",
    )


def onpolicy_table(d: dict) -> str:
    rows = []
    for name in ["default", "invariant"]:
        for s in d[name]:
            rows.append([
                name, str(s["step"]),
                f"{s['tokens_with_gap']:,} / {s['tokens']:,}",
                sci(s["max_abs_logprob_gap"]),
                sci(s["max_abs_seq_log_ratio"]),
                f"[{s['ratio_min']:.8f}, {s['ratio_max']:.8f}]",
                sci(s["mean_token_kl"]),
            ])
    return table(
        ["ops", "RL step", "tokens with a logprob gap", "max abs gap", "max abs sequence log-ratio",
         "importance ratio range", "mean per-token KL(sampler, trainer)"],
        rows, "lrrrrrr",
    )


def bench_tables(d: dict) -> tuple[str, str]:
    def t64(r):
        if "invariant_tile64_us" not in r:
            return "-"
        return f"{r['invariant_tile64_us']:,.0f} ({r['invariant_tile64_us'] / r['default_us']:.1f}x)"

    micro = table(
        ["op", "shape", "default (us)", "invariant (us)", "invariant / default", "invariant, 64-row tiles (us)"],
        [[r["op"], r["shape"], f"{r['default_us']:,.0f}", f"{r['invariant_us']:,.0f}",
          f"{r['invariant_us'] / r['default_us']:.1f}x", t64(r)] for r in d["micro"]],
        "llrrrr",
    )
    e2e = table(
        ["workload", "unit", "default", "invariant", "default / invariant"],
        [[r["what"], r["unit"], f"{r['default']:,.0f}", f"{r['invariant']:,.0f}", f"{r['default'] / r['invariant']:.1f}x"]
         for r in d["end_to_end"]],
        "llrrr",
    )
    return micro, e2e


def splice(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", re.S)
    if not pat.search(text):
        print(f"no markers for {name}", file=sys.stderr)
        return text
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)


def main() -> None:
    blocks = {}
    if (d := load("survey")) is not None:
        blocks["survey"] = survey_table(d)
    if (d := load("variation")) is not None:
        blocks["variation"] = variation_table(d)
    if (d := load("onpolicy")) is not None:
        blocks["onpolicy"] = onpolicy_table(d)
    if (d := load("bench")) is not None:
        blocks["bench_micro"], blocks["bench_e2e"] = bench_tables(d)
    readme = ROOT / "README.md"
    text = readme.read_text()
    for name, body in blocks.items():
        text = splice(text, name, body)
    readme.write_text(text)
    (RES / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in blocks.items()) + "\n")


if __name__ == "__main__":
    main()
