"""Charts (PNG and interactive HTML in outputs/) and the dashboard (dashboard.html).

    python src/charts.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
M = json.load(open(OUT / "metrics.json"))
D = json.load(open(OUT / "events_dashboard.json"))
R = M["results"]
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
KC = {"forward": "#00798C", "bonus": "#D9822B", "reverse": "#B3412E"}


def arr(v):
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def style(fig, title, h=560, w=1100):
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=19, color=INK)), height=h, width=w,
                      paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=70, r=30, t=85, b=60),
                      font=dict(family="Calibri, Arial", color=MUTED, size=12), legend=dict(orientation="h", y=-0.14, x=0.02))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#C9CED8")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#9AA3B2")
    return fig


def save(fig, name):
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def band(fig, p, color, name, row=None, col=None, dash="solid", rgba="rgba(0,121,140,0.15)"):
    day = np.array(p["day"]); aar = np.array([np.nan if v is None else v for v in p["aar"]], dtype=float)
    se = np.array([np.nan if v is None else v for v in p["aar_se"]], dtype=float)
    caar = np.cumsum(aar) * 100
    cse = np.sqrt(np.cumsum(se**2)) * 100  # independence across days
    kw = {} if row is None else {"row": row, "col": col}
    fig.add_trace(go.Scatter(x=day, y=caar + 1.96 * cse, line=dict(width=0), showlegend=False, hoverinfo="skip"), **kw)
    fig.add_trace(go.Scatter(x=day, y=caar - 1.96 * cse, fill="tonexty", fillcolor=rgba, line=dict(width=0), showlegend=False, hoverinfo="skip"), **kw)
    fig.add_trace(go.Scatter(x=day, y=caar, name=name, line=dict(color=color, width=3, dash=dash),
                             hovertemplate="day %{x}<br>CAAR %{y:.2f}%<extra></extra>"), **kw)


def caar_main():
    f = R["ba"]["forward"]
    fig = go.Figure()
    band(fig, f["path"], KC["forward"], f"Beta-adjusted, stock minus beta times index (N = {f['n_events']})")
    for m, lab, col, dash in (("ma", "Market-adjusted, stock minus index", INK, "dot"), ("mm", "Market model with its estimated intercept", "#B3412E", "dash")):
        p = R[m]["forward"]["path"]
        fig.add_trace(go.Scatter(x=p["day"], y=np.cumsum(arr(p["aar"])) * 100, name=lab, line=dict(color=col, width=2, dash=dash)))
    fig.add_vline(x=0, line=dict(color=INK, dash="dash"), annotation_text="ex-date", annotation_position="top left")
    fig.update_xaxes(title_text="Trading days relative to the split's ex-date")
    fig.update_yaxes(title_text="Cumulative average abnormal return (%)")
    w = f["windows"]
    style(fig, f"Forward splits: a {w['run-up [-250,-1]']['mean_car']*100:+.0f}% run-up before, a jump on the ex-date, and the long-run answer depends on the model", h=600)
    save(fig, "01_caar_forward_splits")


def zoom():
    f = R["ba"]["forward"]["path"]
    day = np.array(f["day"]); m = (day >= -20) & (day <= 20)
    aar = arr(f["aar"])[m] * 100; se = arr(f["aar_se"])[m] * 100
    car = np.cumsum(aar)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=day[m], y=aar, name="Average abnormal return that day", marker_color=["#B3412E" if v < 0 else "#00798C" for v in aar],
                         error_y=dict(type="data", array=1.96 * se, color="#9AA3B2", thickness=1)), secondary_y=False)
    fig.add_trace(go.Scatter(x=day[m], y=car, name="Cumulative from day -20", line=dict(color=INK, width=2.5)), secondary_y=True)
    fig.update_xaxes(title_text="Trading days relative to the ex-date")
    fig.update_yaxes(title_text="Average abnormal return (%)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative (%)", secondary_y=True, showgrid=False)
    style(fig, "Six weeks around the ex-date: daily average abnormal returns with 95% intervals", h=540)
    save(fig, "02_ex_date_zoom")


def paths3d():
    fig = go.Figure()
    days = np.arange(-M["meta"]["pre"], M["meta"]["post"] + 1)
    for d in D:
        a = np.array([np.nan if x is None else x for x in d["ar_ba"]], dtype=float)
        c = np.nancumsum(a) * 100
        c[np.isnan(a)] = np.nan
        y = int(d["d"][:4]) + int(d["d"][5:7]) / 12
        fig.add_trace(go.Scatter3d(x=days[::5], y=[y] * len(days[::5]), z=c[::5], mode="lines", line=dict(color=KC[d["k"]], width=3),
                                   name=d["k"], legendgroup=d["k"], showlegend=False, hovertemplate=f"{d['t']} {d['d']} ({d['ratio']:g}:1)<br>day %{{x}}<br>CAR %{{z:.1f}}%<extra></extra>"))
    for k, c in KC.items():
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", line=dict(color=c, width=6), name=f"{k} split"))
    fig.update_layout(scene=dict(xaxis_title="Event day", yaxis_title="Year of split", zaxis_title="Cumulative abnormal return (%)",
                                 camera=dict(eye=dict(x=1.7, y=-1.6, z=0.8))))
    style(fig, "Every split in the universe: beta-adjusted cumulative abnormal return from day -250 to +250, laid out by year", h=740)
    save(fig, "03_event_paths_3d")


def windows_chart():
    groups = [g for g in ("forward", "forward, US-listed", "forward, home market", "forward, before 2000", "forward, 2000 and later", "bonus", "reverse")
              if R["ba"].get(g) and R["ba"][g]["windows"]["around [-1,+1]"].get("n", 0) >= 3]
    wins = ["run-up [-250,-1]", "around [-1,+1]", "month after [+1,+20]", "year after [+1,+250]"]
    fig = make_subplots(rows=1, cols=len(wins), subplot_titles=wins, horizontal_spacing=0.05, shared_yaxes=True)
    for j, w in enumerate(wins):
        xs, ys, lo, hi, txt = [], [], [], [], []
        for g in groups:
            s = R["ba"][g]["windows"][w]
            if s.get("n", 0) < 3:
                continue
            xs.append(s["mean_car"] * 100); ys.append(f"{g} (N={s['n']})"); lo.append((s["mean_car"] - s["boot_lo"]) * 100); hi.append((s["boot_hi"] - s["mean_car"]) * 100)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", error_x=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=MUTED),
                                 marker=dict(size=11, color=[KC["bonus"] if "bonus" in y else KC["reverse"] if "reverse" in y else KC["forward"] for y in ys]),
                                 showlegend=False), 1, j + 1)
        fig.add_vline(x=0, line=dict(color=INK, dash="dot"), row=1, col=j + 1)
        fig.update_xaxes(title_text="Mean CAR (%)", row=1, col=j + 1)
    fig.update_yaxes(autorange="reversed")
    style(fig, "Mean cumulative abnormal return by window and group, with bootstrap 95% intervals (beta-adjusted)", h=520, w=1500)
    save(fig, "04_windows_by_group")


def nominal_price():
    ev = M["events"]
    fig = go.Figure()
    for k, c in KC.items():
        e = [x for x in ev if x["kind"] == k]
        if not e:
            continue
        fig.add_trace(go.Scatter(x=[x["date"] for x in e], y=[x["price_before"] for x in e], mode="markers", name=f"{k} split",
                                 marker=dict(color=c, size=[8 + 3 * min(x["ratio"], 10) for x in e] if k == "forward" else 8, line=dict(color="white", width=1), opacity=0.85),
                                 text=[f"{x['ticker']} {x['ratio']:g}:1" for x in e], hovertemplate="%{text}<br>%{x}<br>price before %{y:,.2f}<extra></extra>"))
    fig.update_yaxes(type="log", title_text="Nominal price the day before the split (local currency, log scale)")
    fig.update_xaxes(title_text="Ex-date")
    style(fig, f"Why companies split: US-listed forward splits came at a median nominal price of ${M['extra']['price_before_us']['median']:,.0f} (marker size = ratio)", h=560)
    save(fig, "05_nominal_price_before_split")


def after_effects():
    ev = [x for x in M["events"] if x["kind"] == "forward"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Beta-adjusted CAR around the ex-date [-1,+1]", "Volatility after / before (120 days)", "Dollar volume after / before (60 days)"],
                        horizontal_spacing=0.07)
    fig.add_trace(go.Histogram(x=[x["car_m1p1"] * 100 for x in ev if x["car_m1p1"] is not None], nbinsx=30, marker_color=KC["forward"], showlegend=False), 1, 1)
    fig.add_trace(go.Histogram(x=[x["vol_ratio"] for x in ev if x["vol_ratio"] is not None], nbinsx=30, marker_color="#5FA8D3", showlegend=False), 1, 2)
    fig.add_trace(go.Histogram(x=[x["dollar_volume_ratio"] for x in ev if x["dollar_volume_ratio"] is not None and x["dollar_volume_ratio"] < 5],
                               nbinsx=30, marker_color="#D9822B", showlegend=False), 1, 3)
    fig.add_vline(x=0, line=dict(color=INK, dash="dot"), row=1, col=1)
    fig.add_vline(x=1, line=dict(color=INK, dash="dot"), row=1, col=2)
    fig.add_vline(x=1, line=dict(color=INK, dash="dot"), row=1, col=3)
    fig.update_xaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text="Forward splits", row=1, col=1)
    e = M["extra"]
    style(fig, f"After the split: abnormal volatility rises in {e['vol_ratio']['share_above_1']*100:.0f}% of cases (median ratio {e['vol_ratio']['median']:.2f}); "
               f"dollar volume median ratio {e['dollar_volume_ratio']['median']:.2f}", h=480, w=1500)
    save(fig, "06_after_the_split")


def dashboard():
    cfg = {"meta": {k: M["meta"][k] for k in ("pre", "post", "estimation")}, "events": D}
    html = (ROOT / "src" / "dashboard_template.html").read_text().replace("/*CFG*/{}", json.dumps(cfg, separators=(",", ":")))
    (ROOT / "dashboard.html").write_text(html)


if __name__ == "__main__":
    caar_main()
    zoom()
    paths3d()
    windows_chart()
    nominal_price()
    after_effects()
    dashboard()
