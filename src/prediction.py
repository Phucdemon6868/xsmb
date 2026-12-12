"""Tomorrow's table of 100 numbers (JSON + CSV)."""
import json
import numpy as np, pandas as pd
from baseline import P0, E0, P0_TWICE, P0_SPECIAL, P0_STRUCTURAL
import data, models as M

VERSION = "xsmb-1.0"


def predict(s, bt, cfg):
    df, occ, counts, X, names = s["df"], s["occ"], s["counts"], s["X"], s["names"]
    T = s["T"]
    z = np.load(data.PROC / "predictions.npz"); start = int(z["start"])
    final = bt["final_model"]
    best_ml = bt["best_on_validation"]
    prob = z[final][T - start]
    alt = z[best_ml][T - start]
    # spread of all calibrated models = disagreement; binomial CI of the long-run rate = sampling noise
    allm = np.stack([z[k][T - start] for k in bt["results"]])
    rate = occ.mean(0); se = np.sqrt(rate * (1 - rate) / T)
    f = {w: counts[T - w:].sum(0) for w in (7, 14, 30)}
    days = {w: occ[T - w:].sum(0) for w in (7, 14, 30)}
    gap = X[T, :, names.index("days_since_last_appearance")].astype(int)
    score = {w: (days[w] + 100 * P0) / (w + 100) for w in (7, 14, 30)}
    pat = X[T, :, names.index("position_pattern_support")] * 100
    status = ("baseline: không mô hình nào vượt baseline có ý nghĩa trên tập test" if final == "baseline_theoretical"
              else "vượt baseline trên tập test")
    rows = []
    order = np.lexsort((np.arange(100), -alt, -prob))
    for rank, n in enumerate(order, 1):
        rows.append(dict(rank=rank, number=f"{n:02d}", frequency_7=int(f[7][n]), frequency_14=int(f[14][n]),
                         frequency_30=int(f[30][n]), days_since_last=int(gap[n]),
                         score_7=float(score[7][n]), score_14=float(score[14][n]), score_30=float(score[30][n]),
                         pattern_score=int(round(float(pat[n]))), baseline_probability=P0,
                         probability=float(prob[n]), research_score=float(alt[n]), expected_count=E0,
                         probability_difference=float(prob[n] - P0),
                         uncertainty=dict(model_min=float(allm[:, n].min()), model_max=float(allm[:, n].max()),
                                          long_run_ci95=[float(rate[n] - 1.96 * se[n]), float(rate[n] + 1.96 * se[n])]),
                         validation_status=status,
                         explanation=(f"7/14/30 kỳ: {f[7][n]}/{f[14][n]}/{f[30][n]} nháy; vắng {gap[n]} kỳ; "
                                      f"{int(round(float(pat[n])))} cầu vị trí đang thông >=3 kỳ trỏ về số này (không làm tăng xác suất)")))
    res = bt["results"][final]["test"]
    out = dict(prediction_date=str(s["next_date"].date()), data_cutoff=str(df.date.iat[-1].date()),
               model_version=VERSION, model=final, research_model=best_ml,
               model_validation_status=status, baseline_probability=P0, probability_at_least_twice=P0_TWICE,
               probability_special_last2=P0_SPECIAL, structural_probability=P0_STRUCTURAL, expected_count=E0, windows=[7, 14, 30],
               data_confidence="nguồn GitHub + kỳ mới nhất từ web; đối chiếu chéo theo mẫu, không phải toàn bộ",
               test_log_loss=res["log_loss"], numbers=rows)
    (data.ROOT / "reports").mkdir(exist_ok=True)
    stem = data.ROOT / "reports" / f"prediction_{out['prediction_date']}"
    stem.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).drop(columns="uncertainty").assign(
        model_min=[r["uncertainty"]["model_min"] for r in rows],
        model_max=[r["uncertainty"]["model_max"] for r in rows]).to_csv(stem.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    return out
