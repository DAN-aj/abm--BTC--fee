# -*- coding: utf-8 -*-
"""
app.py - Dashboard Streamlit + Plotly (giao diện tiếng Việt)
Mô phỏng cạnh tranh phí giao dịch & thời gian xác nhận trên mạng Bitcoin (ABM).
Chạy:  streamlit run app.py
"""
import dataclasses
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import simulation as sim

st.set_page_config(page_title="ABM - Phí giao dịch Bitcoin", page_icon="₿", layout="wide")

SCENARIOS = {
    "H1": "H1 – Phí ban đầu & tải mạng",
    "H2": "H2 – RBF vs STATIC & ngân sách",
    "H3": "H3 – Tỷ lệ RBF & kích thước giao dịch",
    "CUSTOM": "Chạy đơn (tuỳ chỉnh)",
}
CAPACITY_OPTIONS = [1_000_000, 500_000, 200_000, 100_000]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

COMMON_DEFAULTS = dict(seed=42, n_seeds=3, ticks=1440, capacity=1_000_000, gamma=1.25,
                       expire=False, scenario="H1")
SCENARIO_DEFAULTS = dict(
    h1_loads=[0.5, 1.0, 1.5, 2.0], h1_fees="2, 10, 30", h1_budget=20_000, h1_metric="censored",
    h2_rho=1.5, h2_f0=10.0, h2_budgets="3000, 8000, 20000", h2_design="mixed", h2_share=0.5,
    h3_rho=1.5, h3_f0=10.0, h3_budget=8_000, h3_ratios="0, 0.3, 0.7",
    h3_sizes="150, 400", h3_budget_b=6_000, h3_rbf_b=0.7,
    c_rho=1.5, c_f0="10", c_sizes="200", c_budget=8_000, c_rbf=0.5, c_mode="experiment", c_deadline=2,
)
PRESET_STATE = {
    "H1": dict(scenario="H1", capacity=1_000_000, ticks=1440, gamma=1.25, expire=False,
               h1_loads=[0.5, 1.0, 1.5, 2.0], h1_fees="2, 10, 30", h1_budget=20_000),
    "H2": dict(scenario="H2", capacity=1_000_000, ticks=1440, gamma=1.25, expire=False,
               h2_rho=1.5, h2_f0=10.0, h2_budgets="3000, 8000, 20000", h2_design="mixed", h2_share=0.5),
    "H3": dict(scenario="H3", capacity=1_000_000, ticks=1440, gamma=1.25, expire=False,
               h3_rho=1.5, h3_f0=10.0, h3_budget=8_000, h3_ratios="0, 0.3, 0.7",
               h3_sizes="150, 400", h3_budget_b=6_000, h3_rbf_b=0.7),
}
for _k, _v in {**COMMON_DEFAULTS, **SCENARIO_DEFAULTS}.items():
    st.session_state.setdefault(_k, _v)


def load_preset(name: str) -> None:
    for k, v in PRESET_STATE[name].items():
        st.session_state[k] = v


def set_custom() -> None:
    st.session_state["scenario"] = "CUSTOM"


def parse_list(text: str, cast=float, label: str = "danh sách"):
    try:
        vals = [cast(x.strip()) for x in str(text).replace(";", ",").split(",") if x.strip()]
    except ValueError:
        st.error(f"Không đọc được {label}: '{text}'. Hãy nhập các số cách nhau bởi dấu phẩy.")
        st.stop()
    if not vals:
        st.error(f"{label} không được để trống.")
        st.stop()
    return vals


def style(fig, title, xt, yt, height=430, legend_title=None):
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, height=height,
                      legend_title_text=legend_title, template="plotly_white",
                      margin=dict(l=60, r=20, t=70, b=60), hovermode="x unified")
    return fig


# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
st.sidebar.title("⚙️ Tham số mô phỏng")
st.sidebar.caption("Preset nạp đúng cấu hình ở Bảng 2.4c của tài liệu.")
c1, c2, c3 = st.sidebar.columns(3)
c1.button("H1", on_click=load_preset, args=("H1",), use_container_width=True)
c2.button("H2", on_click=load_preset, args=("H2",), use_container_width=True)
c3.button("H3", on_click=load_preset, args=("H3",), use_container_width=True)
st.sidebar.radio("Kịch bản / giả thuyết", list(SCENARIOS), format_func=SCENARIOS.get, key="scenario")
scenario = st.session_state["scenario"]

with st.sidebar.expander("Tham số chung", expanded=True):
    st.number_input("Seed gốc", min_value=0, step=1, key="seed",
                    help="Lần lặp k dùng seed = seed gốc + k. Các kịch bản dùng chung seed (Common Random Numbers).")
    st.slider("Số lần lặp độc lập (seed)", 1, 30, key="n_seeds",
              help="Dùng để tính trung bình, độ lệch chuẩn, khoảng tin cậy 95%.")
    st.number_input("Thời lượng mỗi lượt chạy T (phút)", min_value=60, max_value=10_080, step=60, key="ticks")
    st.selectbox("Dung lượng khối C (vB)", CAPACITY_OPTIONS, key="capacity",
                 format_func=lambda v: f"{v:,} vB" + (" (chuẩn tài liệu)" if v == 1_000_000 else " (thu nhỏ, chạy nhanh)"),
                 help="Tốc độ đến λ_tx = ρ·λ_b·C/E[v] tự co giãn theo C nên tải ρ không đổi.")
    st.number_input("Hệ số nâng phí γ", min_value=1.0, max_value=3.0, step=0.05, key="gamma",
                    help="F_mới = min(B, ⌈γ·F⌉). Tài liệu: γ = 1,25.")
    st.checkbox("Loại giao dịch quá hạn (EXPIRED) khỏi Mempool", key="expire",
                help="Tắt (mặc định) theo mục 2.4.3d: giao dịch quá Deadline vẫn chờ và có thể được xác nhận muộn.")

if scenario == "H1":
    with st.sidebar.expander("Tham số H1", expanded=True):
        st.multiselect("Các mức tải ρ (× dung lượng danh định)", [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], key="h1_loads")
        st.text_input("Các mức phí ban đầu f₀ (sat/vB)", key="h1_fees",
                      help="Mỗi giao dịch được gán ngẫu nhiên một mức (chia đều), cùng cạnh tranh trong một thị trường.")
        st.number_input("Ngân sách mỗi giao dịch B (satoshi)", min_value=100, step=1000, key="h1_budget",
                        help="'Đủ lớn' để không chặn phí ban đầu. STATIC, 200 vB, Deadline 2 khối, RBF tắt.")
        st.radio("Cách đo thời gian chờ", ["censored", "doc"], key="h1_metric",
                 format_func=lambda v: "Có kiểm duyệt (tính cả giao dịch chưa xác nhận)" if v == "censored"
                 else "Theo tài liệu (chỉ giao dịch đã xác nhận)")
elif scenario == "H2":
    with st.sidebar.expander("Tham số H2", expanded=True):
        st.number_input("Tải ρ", min_value=0.1, max_value=4.0, step=0.1, key="h2_rho")
        st.number_input("Phí ban đầu f₀ (sat/vB)", min_value=0.5, step=0.5, key="h2_f0")
        st.text_input("Các mức ngân sách B (satoshi)", key="h2_budgets",
                      help="200 vB: 3.000/8.000/20.000 sat tương ứng trần 15/40/100 sat/vB.")
        st.radio("Thiết kế so sánh", ["mixed", "separate"], key="h2_design",
                 format_func=lambda v: "Thị trường hỗn hợp (hai nhóm cùng lượt chạy)" if v == "mixed"
                 else "Hai thị trường riêng (100% STATIC vs 100% RBF)")
        st.slider("Tỷ lệ RBF trong thị trường hỗn hợp", 0.1, 0.9, step=0.1, key="h2_share")
elif scenario == "H3":
    with st.sidebar.expander("Tham số H3 – 3A (tỷ lệ RBF)", expanded=True):
        st.number_input("Tải ρ", min_value=0.1, max_value=4.0, step=0.1, key="h3_rho")
        st.number_input("Phí ban đầu f₀ (sat/vB)", min_value=0.5, step=0.5, key="h3_f0")
        st.number_input("Ngân sách B (satoshi)", min_value=100, step=500, key="h3_budget")
        st.text_input("Các tỷ lệ RBF (0–1)", key="h3_ratios")
    with st.sidebar.expander("Tham số H3 – 3B (kích thước giao dịch)", expanded=True):
        st.text_input("Các kích thước (vB), chia đều", key="h3_sizes")
        st.number_input("Ngân sách tuyệt đối chung B (satoshi)", min_value=100, step=500, key="h3_budget_b")
        st.slider("Tỷ lệ RBF của thị trường 3B", 0.0, 1.0, step=0.1, key="h3_rbf_b",
                  help="Tài liệu không nêu rõ; mặc định 70% để trần feerate (B/s) có tác dụng.")
else:
    with st.sidebar.expander("Tham số chạy đơn", expanded=True):
        st.selectbox("Chế độ quần thể", ["experiment", "urgency"], key="c_mode",
                     format_func=lambda v: "Thí nghiệm (Bảng 2.4c)" if v == "experiment"
                     else "3 nhóm khẩn cấp URGENT/MEDIUM/LOW (mục 2.2.4)")
        st.number_input("Tải ρ", min_value=0.1, max_value=4.0, step=0.1, key="c_rho")
        st.text_input("Các mức phí đầu f₀ (sat/vB)", key="c_f0", help="Chỉ dùng ở chế độ Thí nghiệm.")
        st.text_input("Các kích thước giao dịch (vB), chia đều", key="c_sizes")
        st.number_input("Ngân sách B (satoshi)", min_value=100, step=500, key="c_budget",
                        help="Chỉ dùng ở chế độ Thí nghiệm (chế độ khẩn cấp lấy trần phí từ phân phối đều).")
        st.number_input("Deadline d (khối)", min_value=1, max_value=48, key="c_deadline")
        st.slider("Tỷ lệ tác tử RBF", 0.0, 1.0, step=0.05, key="c_rbf")

with st.sidebar.expander("Nâng cao: lịch khối quan sát (tuỳ chọn)"):
    up = st.file_uploader("CSV cột `blocks` (số khối mỗi phút) hoặc cột `minute` (phút có khối)", type=["csv"])
    st.caption("Không tải lên = khối sinh theo Poisson, P = 1 − e^(−0,1) ≈ 9,516%/phút.")

run_clicked = st.sidebar.button("▶️ Chạy mô phỏng", type="primary", use_container_width=True)


def build_schedule(ticks: int):
    if up is None:
        return None
    try:
        df = pd.read_csv(up)
        if "blocks" in df.columns and len(df) == ticks:
            sched = df["blocks"].astype(int).clip(lower=0).tolist()
        elif "minute" in df.columns:
            m = df["minute"].astype(int)
            m = m[(m >= 0) & (m < ticks)]
            sched = np.bincount(m, minlength=ticks).tolist()
        else:
            raise ValueError("Cần cột `blocks` (đủ T dòng) hoặc cột `minute`.")
        if sum(sched) < 1:
            raise ValueError("Lịch khối phải có ít nhất một khối.")
        return tuple(int(x) for x in sched)
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"Lịch khối không hợp lệ: {e}")
        st.stop()


# ----------------------------------------------------------------------------
# CHẠY MÔ PHỎNG
# ----------------------------------------------------------------------------
def base_config() -> sim.SimConfig:
    ss = st.session_state
    return sim.SimConfig(seed=int(ss["seed"]), ticks=int(ss["ticks"]), block_capacity_vb=int(ss["capacity"]),
                         gamma=float(ss["gamma"]), expire_after_deadline=bool(ss["expire"]),
                         block_schedule=build_schedule(int(ss["ticks"])))


def run_scenario():
    ss = st.session_state
    base, n = base_config(), int(ss["n_seeds"])
    prog = st.progress(0.0, text="Đang khởi tạo…")
    cb = lambda f, msg: prog.progress(float(min(max(f, 0.0), 1.0)), text=msg)
    out = dict(scenario=scenario, created=datetime.now().isoformat(timespec="seconds"), exps={}, params={})
    if scenario == "H1":
        loads = sorted(float(x) for x in ss["h1_loads"]) or [1.0]
        fees = parse_list(ss["h1_fees"], float, "mức phí ban đầu")
        b = dataclasses.replace(base, budget_sat=int(ss["h1_budget"]), tx_sizes=(200,))
        out["params"] = dict(loads=loads, fee_levels=fees, metric=ss["h1_metric"])
        out["exps"]["H1"] = sim.run_h1(b, loads=loads, fee_levels=fees, n_seeds=n, progress=cb)
    elif scenario == "H2":
        budgets = [int(x) for x in parse_list(ss["h2_budgets"], float, "mức ngân sách")]
        b = dataclasses.replace(base, load_rho=float(ss["h2_rho"]), initial_feerates=(float(ss["h2_f0"]),),
                                tx_sizes=(200,))
        out["params"] = dict(budgets=budgets, design=ss["h2_design"], share=float(ss["h2_share"]))
        out["exps"]["H2"] = sim.run_h2(b, budgets=budgets, n_seeds=n, design=ss["h2_design"],
                                       rbf_share=float(ss["h2_share"]), progress=cb)
    elif scenario == "H3":
        ratios = [min(1.0, max(0.0, x)) for x in parse_list(ss["h3_ratios"], float, "tỷ lệ RBF")]
        sizes = [int(x) for x in parse_list(ss["h3_sizes"], float, "kích thước giao dịch")]
        b = dataclasses.replace(base, load_rho=float(ss["h3_rho"]), initial_feerates=(float(ss["h3_f0"]),),
                                budget_sat=int(ss["h3_budget"]), tx_sizes=(200,))
        out["params"] = dict(ratios=ratios, sizes=sizes, budget_b=int(ss["h3_budget_b"]), rbf_b=float(ss["h3_rbf_b"]))
        out["exps"]["H3A"] = sim.run_h3a(b, ratios=ratios, n_seeds=n,
                                         progress=lambda f, m: cb(f * 0.5, "3A – " + m))
        out["exps"]["H3B"] = sim.run_h3b(b, sizes=sizes, budget_sat=int(ss["h3_budget_b"]),
                                         rbf_ratio=float(ss["h3_rbf_b"]), n_seeds=n,
                                         progress=lambda f, m: cb(0.5 + f * 0.5, "3B – " + m))
    else:
        cfg = dataclasses.replace(
            base, load_rho=float(ss["c_rho"]), population_mode=ss["c_mode"],
            initial_feerates=tuple(parse_list(ss["c_f0"], float, "mức phí đầu")),
            tx_sizes=tuple(int(x) for x in parse_list(ss["c_sizes"], float, "kích thước")),
            budget_sat=int(ss["c_budget"]), deadline_blocks=int(ss["c_deadline"]), rbf_ratio=float(ss["c_rbf"]))
        res = sim.run_simulation(cfg, progress=lambda f: cb(f, f"Đang chạy… {f:.0%}"))
        out["params"] = dict(config=cfg.to_dict())
        out["custom"] = dict(
            ticks=res.ticks, blocks=res.blocks, run=sim.run_metrics(res),
            by_strategy=sim.group_metrics(res, "strategy"),
            by_urgency=sim.group_metrics(res, "urgency") if cfg.population_mode == "urgency" else None,
            overall=sim.group_metrics(res, "all"),
            tx_sample=res.transactions_frame(max_rows=20_000), config=cfg.to_dict())
    prog.empty()
    return out


if run_clicked:
    st.session_state["result"] = run_scenario()

# ----------------------------------------------------------------------------
# HIỂN THỊ
# ----------------------------------------------------------------------------
st.title("₿ Cạnh tranh phí giao dịch & thời gian xác nhận trên mạng Bitcoin")
st.caption("Mô hình hóa dựa trên tác tử (ABM): User Agent – Miner Agent – Mempool · Δt = 1 phút · C = 1.000.000 vB · "
           "μ_block = 0,1 khối/phút")

INTRO = {
    "H1": "**H1.** Lợi ích của phí ban đầu cao hơn phụ thuộc vào tải mạng: khi mạng chưa bão hòa, tăng phí ít rút ngắn "
          "thời gian chờ; khi tắc nghẽn, phí cao giúp giảm mạnh thời gian xác nhận.",
    "H2": "**H2.** Khi mạng tắc nghẽn (ρ = 1,5×), RBF có tỷ lệ xác nhận đúng hạn (DSR) cao hơn STATIC với cùng ngân sách "
          "và Deadline; hiệu quả giảm khi ngân sách bị giới hạn.",
    "H3": "**H3.** Tỷ lệ người dùng RBF tăng làm phí biên của khối tăng (ngoại tác); giao dịch lớn cùng ngân sách "
          "tuyệt đối có tỷ lệ tồn đọng và thời gian chờ cao hơn.",
    "CUSTOM": "Chạy một lượt với tham số tự chọn để quan sát Mempool, phí biên và kết quả theo tác tử.",
}
st.info(INTRO[scenario])

res = st.session_state.get("result")
if res is None:
    n_est = {"H1": len(st.session_state["h1_loads"]), "H2": 3 * (2 if st.session_state["h2_design"] == "separate" else 1),
             "H3": 4, "CUSTOM": 1}[scenario] * int(st.session_state["n_seeds"])
    sec = max(0.8, 8.0 * st.session_state["capacity"] / 1_000_000)
    st.write(f"Chọn kịch bản/preset ở thanh bên rồi bấm **▶️ Chạy mô phỏng**. Ước lượng ≈ {n_est} lượt chạy × "
             f"~{sec:.0f} giây (tuỳ cấu hình máy; chọn C nhỏ hơn để chạy nhanh).")
    st.stop()

if res["scenario"] != scenario:
    st.warning(f"Kết quả hiện hiển thị thuộc kịch bản **{SCENARIOS[res['scenario']]}**. "
               "Bấm ▶️ Chạy mô phỏng để chạy kịch bản đang chọn.")
kind = res["scenario"]
P = res["params"]


def downloads(frames: dict, config_payload: dict):
    cols = st.columns(len(frames) + 1)
    for col, (label, df) in zip(cols, frames.items()):
        col.download_button(f"⬇️ {label} (.csv)", df.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"{label.lower().replace(' ', '_')}_{kind}.csv", mime="text/csv",
                            key=f"dl_{label}")
    cols[-1].download_button("⬇️ Cấu hình đã chạy (.json)",
                             json.dumps(config_payload, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
                             file_name=f"cau_hinh_{kind}.json", mime="application/json", key="dl_cfg")


def payload_for(exps: dict) -> dict:
    return dict(scenario=kind, created=res["created"], parameters=P,
                runs={k: e.configs for k, e in exps.items()}, units=dict(
                    feerate="sat/vB", fee="satoshi", size="vB", time="phút", deadline="khối"))


def kpi_row(items):
    cols = st.columns(len(items))
    for c, (lab, val) in zip(cols, items):
        c.metric(lab, val)


def verdict_box(v: dict):
    (st.success if v["supported"] else st.warning)(v["text"])


# -------------------------- H1 --------------------------
if kind == "H1":
    e = res["exps"]["H1"]
    g, metric = e.group_df, ("mean_wait_censored_min" if P["metric"] == "censored" else "mean_conf_min")
    agg = sim.aggregate_runs(g, ["load_rho", "group"], [metric, "confirm_rate"])
    fees = sorted(agg["group"].unique(), key=float)
    ytxt = ("Thời gian chờ trung bình có kiểm duyệt (phút)" if P["metric"] == "censored"
            else "Thời gian xác nhận trung bình W̄ (phút)")

    verdict_box(sim.verdict_h1(g, metric))
    fig = go.Figure()
    for i, f in enumerate(fees):
        d = agg[agg["group"] == f].sort_values("load_rho")
        fig.add_trace(go.Scatter(x=d["load_rho"], y=d[f"{metric}_mean"], mode="lines+markers",
                                 name=f"{float(f):g} sat/vB", line=dict(color=COLORS[i % 6]),
                                 error_y=dict(type="data", array=d[f"{metric}_ci95"].fillna(0), visible=True)))
    style(fig, "H1 – Thời gian chờ theo tải mạng và mức phí ban đầu (đường tương tác)",
          "Tải mạng ρ (× dung lượng khối danh định)", ytxt, legend_title="Phí ban đầu f₀")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Cách đọc: các đường tách xa nhau khi ρ tăng ⇒ phí cao hơn chỉ đáng giá khi mạng tắc nghẽn. "
               "Thanh sai số là khoảng tin cậy 95% qua các seed. Nếu chọn 'theo tài liệu', nhóm phí thấp ở tải cao chỉ "
               "gồm vài giao dịch may mắn được xác nhận sớm nên W̄ có thể thấp giả tạo – xem biểu đồ tỷ lệ xác nhận bên cạnh.")

    left, right = st.columns(2)
    fig2 = go.Figure()
    fnum = sorted(float(f) for f in fees)
    wide = agg.pivot(index="load_rho", columns="group", values=f"{metric}_mean")
    for i in range(len(fnum) - 1):
        lo, hi = fnum[i], fnum[i + 1]
        ys = [sim.mts(wide.loc[r, next(c for c in wide.columns if float(c) == lo)],
                      wide.loc[r, next(c for c in wide.columns if float(c) == hi)], lo, hi) for r in wide.index]
        fig2.add_trace(go.Bar(x=[f"{r:g}×" for r in wide.index], y=ys, name=f"{lo:g} → {hi:g} sat/vB",
                              marker_color=COLORS[i % 6]))
    fig2.update_layout(barmode="group")
    style(fig2, "Lợi ích tiết kiệm thời gian biên (MTS)", "Tải mạng ρ (× dung lượng khối danh định)",
          "MTS (phút tiết kiệm / 1 sat/vB tăng thêm)", legend_title="Nâng phí từ → lên")
    left.plotly_chart(fig2, use_container_width=True)
    left.caption("MTS = [W̄(f_thấp) − W̄(f_cao)] / (f_cao − f_thấp): cột cao = tăng phí hiệu quả hơn.")

    fig3 = go.Figure()
    for i, f in enumerate(fees):
        d = agg[agg["group"] == f].sort_values("load_rho")
        fig3.add_trace(go.Scatter(x=d["load_rho"], y=d["confirm_rate_mean"], mode="lines+markers",
                                  name=f"{float(f):g} sat/vB", line=dict(color=COLORS[i % 6])))
    style(fig3, "Tỷ lệ giao dịch đã được xác nhận cuối kỳ", "Tải mạng ρ (× dung lượng khối danh định)",
          "Tỷ lệ đã xác nhận (% giao dịch)", legend_title="Phí ban đầu f₀")
    right.plotly_chart(fig3, use_container_width=True)
    right.caption("Phí thấp bị bỏ đói (không được xác nhận) khi tải cao.")
    with st.expander("Bảng số liệu tổng hợp (trung bình ± CI95)"):
        st.dataframe(agg.round(2), use_container_width=True)
    downloads({"Ket qua theo nhom": g, "Ket qua theo luot": e.run_df}, payload_for(res["exps"]))

# -------------------------- H2 --------------------------
elif kind == "H2":
    e = res["exps"]["H2"]
    g = e.group_df
    agg = sim.aggregate_runs(g, ["budget_sat", "group"], ["dsr", "aef", "ber", "mean_fee_paid_sat", "confirm_rate"])
    budgets = sorted(agg["budget_sat"].unique())
    size = 200
    cats = [f"{int(b):,} sat\n(trần {b / size:g} sat/vB)" for b in budgets]
    v = sim.verdict_h2(g)
    verdict_box(v)

    fig = go.Figure()
    for i, grp in enumerate(["STATIC", "RBF"]):
        d = agg[agg["group"] == grp].set_index("budget_sat").reindex(budgets)
        fig.add_trace(go.Bar(x=cats, y=d["dsr_mean"], name=grp, marker_color=COLORS[i],
                             error_y=dict(type="data", array=d["dsr_ci95"].fillna(0), visible=True)))
    fig.update_layout(barmode="group")
    style(fig, "H2 – Tỷ lệ xác nhận đúng hạn (DSR) của STATIC và RBF theo ngân sách",
          "Ngân sách tối đa mỗi giao dịch B (satoshi; trần feerate = B/200 vB, sat/vB)",
          "Tỷ lệ xác nhận đúng hạn – DSR (% giao dịch)", legend_title="Chiến lược")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Cách đọc: cột RBF cao hơn STATIC ⇒ RBF giúp kịp Deadline (2 khối ≈ 20 phút) ở cùng ngân sách. "
               "Khoảng cách thu hẹp ở ngân sách thấp ⇒ ít dư địa nâng phí.")

    sub = make_subplots(rows=1, cols=2, subplot_titles=("Hệ số tăng phí trung bình (AEF)",
                                                        "Tỷ lệ cạn ngân sách (BER)"))
    r = agg[agg["group"] == "RBF"].set_index("budget_sat").reindex(budgets)
    sub.add_trace(go.Bar(x=cats, y=r["aef_mean"], marker_color=COLORS[1], name="AEF",
                         error_y=dict(type="data", array=r["aef_ci95"].fillna(0))), row=1, col=1)
    sub.add_trace(go.Bar(x=cats, y=r["ber_mean"], marker_color=COLORS[3], name="BER",
                         error_y=dict(type="data", array=r["ber_ci95"].fillna(0))), row=1, col=2)
    sub.update_xaxes(title_text="Ngân sách B (satoshi)", row=1, col=1)
    sub.update_xaxes(title_text="Ngân sách B (satoshi)", row=1, col=2)
    sub.update_yaxes(title_text="AEF = f̄_cuối / f̄_đầu (lần)", row=1, col=1)
    sub.update_yaxes(title_text="BER (% giao dịch RBF chạm trần, chưa xác nhận)", row=1, col=2)
    sub.update_layout(height=430, template="plotly_white", showlegend=False, margin=dict(l=60, r=20, t=70, b=60))
    st.plotly_chart(sub, use_container_width=True)
    st.caption("AEF cho biết RBF nâng phí bao nhiêu lần; BER cho biết bao nhiêu giao dịch RBF đã hết ngân sách mà vẫn chưa được xác nhận.")
    st.subheader("ΔDSR = DSR_RBF − DSR_STATIC (ghép cặp theo seed)")
    d = v["delta"].rename(columns={"budget_sat": "Ngân sách (sat)", "delta_mean": "ΔDSR TB (điểm %)",
                                   "delta_ci95": "CI95 ±", "n_runs": "Số lần chạy", "significant": "Khác 0 (CI95)"})
    st.dataframe(d.round(2), use_container_width=True)
    with st.expander("Bảng số liệu tổng hợp (trung bình ± CI95)"):
        st.dataframe(agg.round(2), use_container_width=True)
    downloads({"Ket qua theo nhom": g, "Ket qua theo luot": e.run_df}, payload_for(res["exps"]))

# -------------------------- H3 --------------------------
elif kind == "H3":
    a, b = res["exps"]["H3A"], res["exps"]["H3B"]
    for key, vv in sim.verdict_h3(a, b).items():
        st.markdown(f"**Thí nghiệm {key}**")
        verdict_box(vv)

    st.subheader("3A – Tỷ lệ RBF và phí biên của khối")
    bl = a.blocks_df[a.blocks_df["is_full"] & a.blocks_df["cutoff"].notna()].copy()
    bl["gio"] = (bl["minute"] // 60) + 0.5
    ts = bl.groupby(["rbf_ratio", "gio"])["cutoff"].mean().reset_index()
    fig = go.Figure()
    for i, r in enumerate(sorted(ts["rbf_ratio"].unique())):
        d = ts[ts["rbf_ratio"] == r]
        fig.add_trace(go.Scatter(x=d["gio"], y=d["cutoff"], mode="lines+markers", name=f"RBF {r:.0%}",
                                 line=dict(color=COLORS[i % 6])))
    style(fig, "Phí biên của khối đầy theo thời gian và tỷ lệ RBF", "Thời gian mô phỏng (giờ, điểm giữa mỗi giờ)",
          "Phí biên trung bình f_cutoff (sat/vB)", legend_title="Tỷ lệ RBF")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Cách đọc: đường RBF cao hơn nằm trên ⇒ nhiều người nâng phí đẩy phí biên lên (ngoại tác). Mỗi điểm là "
               "trung bình các khối đầy trong giờ đó, qua mọi seed.")
    ra = sim.aggregate_runs(a.run_df, ["rbf_ratio"], ["cutoff_mean", "cutoff_median", "velocity_mean",
                                                      "velocity_abs_mean", "mempool_vb_end"])
    st.dataframe(ra.rename(columns={"rbf_ratio": "Tỷ lệ RBF", "cutoff_mean_mean": "Phí biên TB (sat/vB)",
                                    "velocity_mean_mean": "v_f TB ((sat/vB)/phút)",
                                    "velocity_abs_mean_mean": "|v_f| TB ((sat/vB)/phút)"}).round(3),
                 use_container_width=True)

    st.subheader("3B – Kích thước giao dịch với cùng ngân sách tuyệt đối")
    sizes = P["sizes"]
    ga = sim.aggregate_runs(b.group_df, ["group"], ["unconfirmed_at_deadline", "ur_end", "mean_wait_censored_min",
                                                    "mean_conf_min"])
    ga["size"] = ga["group"].str.split().str[0].astype(int)
    ga = ga.sort_values("size")
    cap_lab = [f"{s} vB\n(trần {P['budget_b'] / s:g} sat/vB)" for s in ga["size"]]
    l, r_ = st.columns(2)
    fb = go.Figure()
    fb.add_trace(go.Bar(x=cap_lab, y=ga["unconfirmed_at_deadline_mean"], name="Chưa xác nhận tại Deadline",
                        marker_color=COLORS[3], error_y=dict(type="data", array=ga["unconfirmed_at_deadline_ci95"].fillna(0))))
    fb.add_trace(go.Bar(x=cap_lab, y=ga["ur_end_mean"], name="Còn trong Mempool cuối kỳ (UR)",
                        marker_color=COLORS[1], error_y=dict(type="data", array=ga["ur_end_ci95"].fillna(0))))
    fb.update_layout(barmode="group")
    style(fb, "Tỷ lệ tồn đọng theo nhóm kích thước", f"Nhóm kích thước giao dịch (vB; ngân sách chung {P['budget_b']:,} sat)",
          "Tỷ lệ tồn đọng (% giao dịch của nhóm)", legend_title="Chỉ tiêu")
    l.plotly_chart(fb, use_container_width=True)
    pts = b.group_df.copy()
    pts["size"] = pts["group"].str.split().str[0].astype(int)
    fs = go.Figure()
    rng = np.random.default_rng(0)
    fs.add_trace(go.Scatter(x=pts["size"] + rng.uniform(-6, 6, len(pts)), y=pts["mean_wait_censored_min"], mode="markers",
                            name="Từng lượt chạy (seed)", marker=dict(color=COLORS[0], opacity=0.6)))
    fs.add_trace(go.Scatter(x=ga["size"], y=ga["mean_wait_censored_min_mean"], mode="lines+markers", name="Trung bình",
                            line=dict(color=COLORS[3]), marker=dict(size=11, symbol="diamond"),
                            error_y=dict(type="data", array=ga["mean_wait_censored_min_ci95"].fillna(0))))
    style(fs, "Kích thước giao dịch và thời gian chờ", "Kích thước giao dịch (vB)",
          "Thời gian chờ trung bình có kiểm duyệt (phút)")
    r_.plotly_chart(fs, use_container_width=True)
    st.caption("Cách đọc: giao dịch lớn (trần feerate thấp hơn, khó lấp chỗ trống cuối khối) có cột tồn đọng cao hơn và "
               "thời gian chờ dài hơn.")
    with st.expander("Bảng số liệu 3B (trung bình ± CI95)"):
        st.dataframe(ga.round(2), use_container_width=True)
    downloads({"Ket qua 3A theo luot": a.run_df, "Ket qua 3B theo nhom": b.group_df, "Phi bien theo khoi 3A": a.blocks_df},
              payload_for(res["exps"]))

# -------------------------- CUSTOM --------------------------
else:
    cu = res["custom"]
    run = cu["run"]
    ov = cu["overall"].iloc[0]
    kpi_row([("Giao dịch phát sinh", f"{run['n_tx']:,}"), ("Số khối", f"{run['n_blocks']}"),
             ("DSR (đúng hạn)", f"{ov['dsr']:.1f}%"), ("Phí biên TB (khối đầy)", f"{run['cutoff_mean']:.2f} sat/vB"),
             ("Tồn đọng cuối kỳ", f"{ov['ur_end']:.1f}%")])
    tk, bl = cu["ticks"], cu["blocks"]
    f1 = go.Figure(go.Scatter(x=tk["minute"], y=tk["mempool_size_vb"], mode="lines", line=dict(color=COLORS[0])))
    style(f1, "Quy mô Mempool theo thời gian", "Thời gian mô phỏng (phút)", "Tổng dung lượng Mempool (vB)")
    st.plotly_chart(f1, use_container_width=True)
    f2 = go.Figure(go.Scatter(x=bl["minute"], y=bl["cutoff"], mode="lines+markers", line=dict(color=COLORS[3])))
    style(f2, "Phí biên của từng khối", "Thời gian mô phỏng (phút)", "Phí biên f_cutoff (sat/vB)")
    st.plotly_chart(f2, use_container_width=True)
    st.subheader("Chỉ tiêu theo chiến lược")
    st.dataframe(cu["by_strategy"].round(2), use_container_width=True)
    if cu["by_urgency"] is not None:
        st.subheader("Chỉ tiêu theo nhóm khẩn cấp")
        st.dataframe(cu["by_urgency"].round(2), use_container_width=True)
    with st.expander("Chỉ tiêu cấp lượt chạy"):
        st.json({k: (round(v, 4) if isinstance(v, float) else v) for k, v in run.items()})
    downloads({"Mau giao dich (toi da 20000 dong)": cu["tx_sample"], "Ket qua theo khoi": bl, "Ket qua theo phut": tk},
              dict(scenario="CUSTOM", created=res["created"], config=cu["config"]))
