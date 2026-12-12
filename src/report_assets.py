"""Model ranking CSV, performance chart and a sortable HTML table. Run: python src/report_assets.py"""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT

R = ROOT / "reports"
b = json.loads((R / "backtest.json").read_text(encoding="utf-8"))
rows = []
for k, v in b["results"].items():
    t = v["test"]
    rows.append(dict(model=k, validation_log_loss=v["validation_log_loss"], test_log_loss=t["log_loss"],
                     delta_x1e5=1e5 * t["d_log_loss"], ci_lo_x1e5=1e5 * t["d_log_loss_ci"][0],
                     ci_hi_x1e5=1e5 * t["d_log_loss_ci"][1], brier=t["brier"], ece=t["ece"], roc_auc=t["roc_auc"],
                     pr_auc=t["pr_auc"], mrr=t["mrr"], **{f"precision@{k_}": t["topk"][k_]["precision"] for k_ in t["topk"]},
                     **{f"hit_rate_any@{k_}": t["topk"][k_]["hit_rate_any"] for k_ in t["topk"]}))
m = pd.DataFrame(rows).sort_values("test_log_loss")
m.to_csv(R / "model_comparison.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 9))
m2 = m.iloc[::-1]
ax.errorbar(m2.delta_x1e5, range(len(m2)), xerr=[m2.delta_x1e5 - m2.ci_lo_x1e5, m2.ci_hi_x1e5 - m2.delta_x1e5], fmt="o", color="#335")
ax.axvline(0, color="red", lw=1)
ax.set_yticks(range(len(m2)), m2.model)
ax.set_xlabel("Test log loss minus random baseline (x1e-5); left of red line = better; bars = 95% CI")
ax.set_title("2024-2026 out-of-sample, 1065 draws")
fig.tight_layout(); fig.savefig(R / "model_vs_baseline.png", dpi=130)

pred = json.loads(sorted(R.glob("prediction_*.json"))[-1].read_text(encoding="utf-8"))
cols = [("Hạng", "rank"), ("Số", "number"), ("7 kỳ", "frequency_7"), ("14 kỳ", "frequency_14"), ("30 kỳ", "frequency_30"),
        ("Vắng", "days_since_last"), ("Score7", "s7"), ("Score14", "s14"), ("Score30", "s30"), ("Cầu", "pattern_score"),
        ("Nền %", "base"), ("Xác suất %", "p"), ("Điểm nghiên cứu %", "r"), ("Kỳ vọng nháy", "expected_count"),
        ("Chênh", "diff"), ("Biên mô hình %", "unc"), ("Trạng thái", "st"), ("Giải thích", "explanation")]
data = []
for n in pred["numbers"]:
    u = n["uncertainty"]
    data.append(dict(n, s7=round(100 * n["score_7"], 2), s14=round(100 * n["score_14"], 2), s30=round(100 * n["score_30"], 2),
                     base=round(100 * n["baseline_probability"], 2), p=round(100 * n["probability"], 2),
                     r=round(100 * n["research_score"], 2), diff=round(100 * n["probability_difference"], 2),
                     unc=f"{100*u['model_min']:.1f}–{100*u['model_max']:.1f}", st="Chỉ là baseline"))
payload = json.dumps([[d[k] for _, k in cols] for d in data], ensure_ascii=False).replace("<", "\\u003c")
day = "/".join(reversed(pred["prediction_date"].split("-")))
html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>XSMB {day}: bảng 100 số</title>
<meta name="claude:search" content="Bảng thống kê 100 cặp lô tô XSMB cho một kỳ quay, sắp xếp được theo từng cột. Nêu rõ không mô hình nào dự báo tốt hơn ngẫu nhiên.">
<style>:root{{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--head:#f3f3f3}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161616;--fg:#eee;--mut:#aaa;--line:#383838;--head:#242424}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0;padding:16px}}
h1{{font-size:20px;margin:0 0 8px}}p{{max-width:70ch;color:var(--mut)}}b{{color:var(--fg)}}
.w{{overflow:auto;max-height:75vh;border:1px solid var(--line)}}table{{border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}}
th,td{{padding:5px 9px;border-bottom:1px solid var(--line);text-align:right}}th{{position:sticky;top:0;background:var(--head);cursor:pointer;user-select:none}}
td:nth-child(2){{font-weight:700}}td:last-child{{text-align:left}}input{{font:inherit;padding:5px;background:var(--bg);color:var(--fg);border:1px solid var(--line)}}</style></head>
<body><h1>XSMB kỳ {day}: bảng 100 số</h1>
<p><b>Không mô hình nào tốt hơn ngẫu nhiên.</b> Mọi số đều có xác suất về ít nhất 1 nháy là <b>23,77%</b>. Thứ hạng xếp theo điểm của mô hình nghiên cứu, vốn đã không vượt baseline khi kiểm thử, nên không dùng để đặt tiền. Dữ liệu đến {"/".join(reversed(pred["data_cutoff"].split("-")))}. Bấm tiêu đề cột để sắp xếp.</p>
<p><input id="q" placeholder="Tìm số, ví dụ 07" inputmode="numeric" maxlength="2"></p><div class="w"><table><thead><tr id="h"></tr></thead><tbody id="b"></tbody></table></div>
<script>const H={json.dumps([c for c,_ in cols], ensure_ascii=False)},D={payload};let k=0,dir=1;
const h=document.getElementById('h'),b=document.getElementById('b'),q=document.getElementById('q');
function draw(){{const rows=D.filter(r=>r[1].includes(q.value)).sort((x,y)=>{{const a=x[k],c=y[k];return dir*(typeof a=='number'?a-c:String(a).localeCompare(String(c)))}});
b.replaceChildren(...rows.map(r=>{{const tr=document.createElement('tr');r.forEach(v=>{{const td=document.createElement('td');td.textContent=v;tr.append(td)}});return tr}}));
[...h.children].forEach((th,i)=>th.textContent=H[i]+(i==k?(dir>0?' ▲':' ▼'):''))}}
H.forEach((n,i)=>{{const th=document.createElement('th');th.onclick=()=>{{dir=k==i?-dir:1;k=i;draw()}};h.append(th)}});q.oninput=draw;draw();</script></body></html>"""
(R / "bang_du_doan.html").write_text(html, encoding="utf-8")
print(m[["model", "validation_log_loss", "delta_x1e5", "ci_lo_x1e5", "ci_hi_x1e5", "precision@10"]].round(5).head(8).to_string(index=False))
print([(d["number"], d["r"], d["frequency_30"], d["pattern_score"]) for d in data[:10]])
