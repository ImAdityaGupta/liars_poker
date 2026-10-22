"""Write a browser-openable M02 report with both PNGs embedded in the HTML."""
from __future__ import annotations

import base64
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "experiments" / "69_claim"


def embedded(name: str) -> str:
    data = base64.b64encode((DOCS / name).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main() -> None:
    opening = embedded("cfr69_nested_m02_opening_comparison.png")
    response = embedded("cfr69_nested_m02_response_changes.png")
    output = DOCS / "2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.html"
    output.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>69 claims · M02 policy comparison</title>
<style>
body{{margin:0;background:#f4f6f8;color:#17232d;font:17px system-ui,sans-serif;line-height:1.55}}
main{{max-width:1280px;margin:auto;padding:42px 24px 80px}}
h1{{font-size:2rem;margin:0 0 8px}}h2{{margin-top:44px}}p{{max-width:85ch}}
figure{{margin:18px 0 35px;background:white;border:1px solid #dbe3e8;border-radius:14px;overflow:hidden;box-shadow:0 8px 28px #17232d0a}}
figure img{{display:block;width:100%;height:auto}}figcaption{{padding:13px 20px;color:#536577;font-size:.9rem}}
table{{border-collapse:collapse;background:white;margin:22px 0;min-width:600px}}td,th{{padding:12px 18px;border-bottom:1px solid #dbe3e8;text-align:left}}
th{{background:#e9f0f4}}a{{color:#087f8c}}
</style></head><body><main>
<h1>69 claims: what changed in nested meta iteration 2</h1>
<p>M02 saves P1's opening and first response, then follows B. It was trained after adding a fresh P2 depth-one responder to the continuation menu. The two figures are embedded in this file, so they remain visible when opened directly in a browser.</p>
<table><tr><th>P1 policy</th><th>P1 wins vs its fresh P2 depth-one responder</th></tr>
<tr><td>Pure B</td><td>45.7154% (historical)</td></tr>
<tr><td>P22 then B</td><td>45.9225% (historical)</td></tr>
<tr><td>M01</td><td>44.6693% [44.5436, 44.7951]</td></tr>
<tr><td><strong>M02</strong></td><td><strong>46.9272% [46.8206, 47.0338]</strong></td></tr></table>
<p>The responder is rebuilt for each policy. Intervals cover game sampling conditional on that responder; historical controls are unpaired.</p>
<h2>Where P1 opens</h2>
<figure><img src="{opening}" alt="Opening claim distributions for B, P22 followed by B, M01, and M02"><figcaption>Exact deal-weighted opening marginals. M02 versus M01 opening rows have 25.15% deal-weighted total variation.</figcaption></figure>
<h2>How the first response changes</h2>
<figure><img src="{response}" alt="Reach-weighted first-response changes from M01 to M02"><figcaption>Reach under M02 opening versus P2 B; the chart ranks public roots by reach × conditional strategy variation.</figcaption></figure>
<p>For method, fixed-opponent scores, and interpretation, read the <a href="2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md">full Markdown report</a>.</p>
</main></body></html>""", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
