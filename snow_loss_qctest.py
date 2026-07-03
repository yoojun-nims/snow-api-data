# =============================================================================
#  snow_loss_qctest.py — SWE 밀도 역산 기반 자동 QC 테스트
#
#  목적: snow_loss.py의 수동 QC_FLAG_STNS 대체 가능성 검토
#
#  방법: 적설 기간 중 SWE_cum / HS_board × 1000 = rho_est (역산 밀도) 계산
#        rho_est가 물리적으로 납득 불가한 수준으로 낮으면 SWE 과소 추정으로 판정
#
#  판정 기준 (3단계):
#    1. rho_est_mean < RHO_QC_LOW  (예: 40 kg/m³) → 심각 (HIGH 플래그)
#    2. rho_est_mean < RHO_QC_MID  (예: 60 kg/m³) → 주의 (MED 플래그)
#    3. rho_est_mean < RHO_QC_HIGH (예: 80 kg/m³) → 경미 (LOW 플래그)
#
#  출력:
#    - 지점별 역산 밀도 통계 테이블
#    - 플래그 등급별 지점 목록
#    - 시계열 산점도 (rho_est vs 시각, 지점별)
# =============================================================================

import pandas as pd
import numpy as np
import glob
import os
import warnings
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
warnings.filterwarnings("ignore")

matplotlib.rc("font", family="Malgun Gothic")
matplotlib.rc("axes", unicode_minus=False)

# =============================================================================
#  설정
# =============================================================================

START_DATE = "202411260000"
END_DATE   = "202411292300"
BASE_DIR   = r"E:\SNOW\API_DATA\HOUR"
FIG_DIR    = r"E:\SNOW\OUTPUT\figures_qctest"
os.makedirs(FIG_DIR, exist_ok=True)

BOARD_STNS = {
    93, 102, 104, 108, 112, 115, 119, 131, 133, 136,
   138, 143, 146, 152, 155, 156, 159, 165, 168, 169,
   177, 184, 189, 298
}
MISSING_VALUES = [-9, -9.0, -99.0, -999.0]

T_SNOW_THRESHOLD = 1.5   # 눈/비 판별 기온 (°C)

# ── QC 역산 밀도 임계값 (kg/m³) ───────────────────────────────────────────
# 물리적 근거:
#   신적설 밀도 하한 = 50 kg/m³ (일본·SNOWPACK 기준)
#   적설 평균밀도가 50 kg/m³ 미만 → SWE가 HS 대비 비정상적으로 낮음
#   → 강수 누락(미계측)으로 인한 SWE 과소 추정 가능성 높음
RHO_QC_HIGH = 80    # kg/m³ 미만: 경미 주의 (LOW)
RHO_QC_MID  = 60    # kg/m³ 미만: 주의     (MED)
RHO_QC_LOW  = 40    # kg/m³ 미만: 심각     (HIGH)

# =============================================================================
#  데이터 로딩
# =============================================================================

start_dt = pd.to_datetime(START_DATE, format="%Y%m%d%H%M")
end_dt   = pd.to_datetime(END_DATE,   format="%Y%m%d%H%M")
date_range = pd.date_range(start=start_dt.date(), end=end_dt.date(), freq="D")

all_files = []
for dt in date_range:
    folder = os.path.join(BASE_DIR, dt.strftime("%Y%m"), dt.strftime("%d"))
    all_files.extend(sorted(glob.glob(os.path.join(folder, "*.csv"))))

dfs = []
for f in all_files:
    try:
        dfs.append(pd.read_csv(f, encoding="cp949"))
    except Exception as e:
        print(f"  [오류] {os.path.basename(f)}: {e}")

df_raw = pd.concat(dfs, ignore_index=True)
df_raw["TM"] = pd.to_datetime(df_raw["TM"].astype(str), format="%Y%m%d%H%M", errors="coerce")
df_raw = df_raw[(df_raw["TM"] >= start_dt) & (df_raw["TM"] <= end_dt)].copy()

num_cols = [c for c in df_raw.columns if c not in ["TM", "WW", "CT"]]
for col in num_cols:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
df_raw.replace(MISSING_VALUES, float("nan"), inplace=True)
df_raw = df_raw[df_raw["STN"].isin(BOARD_STNS)].sort_values(["STN","TM"]).reset_index(drop=True)

# IR=3(강수없음 확정) → RN=0
df_raw.loc[df_raw["IR"] == 3, "RN"] = 0.0

# 눈 여부 판별 (TA ≤ 1.5°C)
df_raw["RN_snow"] = df_raw["RN"].where(df_raw["TA"] <= T_SNOW_THRESHOLD, other=0.0).fillna(0)
df_raw["SWE_cum"] = df_raw.groupby("STN")["RN_snow"].transform("cumsum")
df_raw["HS_board"] = df_raw["SD_TOT"] * 10   # cm → mm

# =============================================================================
#  SWE 밀도 역산 (rho_est)
# =============================================================================

mask = (df_raw["SWE_cum"] > 0) & (df_raw["HS_board"] > 0)
df_raw["rho_est"] = float("nan")
df_raw.loc[mask, "rho_est"] = (
    df_raw.loc[mask, "SWE_cum"] / df_raw.loc[mask, "HS_board"] * 1000
).clip(0, 700)   # 물리적 상한 700 kg/m³

# =============================================================================
#  지점별 QC 통계 산출
# =============================================================================

records = []
for stn, g in df_raw.groupby("STN"):
    snow_g = g[g["HS_board"] > 0]
    if len(snow_g) == 0:
        records.append({"STN": stn, "n_snow": 0, "n_valid_rho": 0,
                        "rho_mean": float("nan"), "rho_min": float("nan"),
                        "rho_p25": float("nan"), "flag": "N/A (무적설)"})
        continue

    rho_vals = snow_g["rho_est"].dropna()
    if len(rho_vals) == 0:
        records.append({"STN": stn, "n_snow": len(snow_g), "n_valid_rho": 0,
                        "rho_mean": float("nan"), "rho_min": float("nan"),
                        "rho_p25": float("nan"), "flag": "N/A (SWE=0)"})
        continue

    rho_mean = rho_vals.mean()
    rho_min  = rho_vals.min()
    rho_p25  = rho_vals.quantile(0.25)   # 하위 25% (낮은 밀도 구간 대표)

    # 판정: 하위 25% 기준 사용 (순간 최솟값보다 안정적)
    if rho_p25 < RHO_QC_LOW:
        flag = "HIGH  ← SWE 심각 과소 추정"
    elif rho_p25 < RHO_QC_MID:
        flag = "MED   ← SWE 과소 추정 주의"
    elif rho_p25 < RHO_QC_HIGH:
        flag = "LOW   ← 경미 주의"
    else:
        flag = "OK"

    records.append({"STN": stn, "n_snow": len(snow_g), "n_valid_rho": len(rho_vals),
                    "rho_mean": rho_mean, "rho_min": rho_min,
                    "rho_p25": rho_p25, "flag": flag})

qc_df = pd.DataFrame(records).sort_values("rho_p25")

# =============================================================================
#  결과 출력
# =============================================================================

print("=" * 75)
print("  SWE 밀도 역산 기반 자동 QC 결과")
print(f"  분석 기간: {start_dt} ~ {end_dt}")
print(f"  QC 임계값: HIGH < {RHO_QC_LOW} / MED < {RHO_QC_MID} / LOW < {RHO_QC_HIGH} kg/m³")
print("=" * 75)
print(f"  {'STN':>5}  {'적설시각':>8}  {'유효rho':>7}  "
      f"{'rho_mean':>9}  {'rho_min':>8}  {'rho_p25':>8}  판정")
print("  " + "-" * 73)

for _, row in qc_df.iterrows():
    if row["n_snow"] == 0:
        print(f"  {int(row['STN']):>5}  {'0':>8}  {'-':>7}  "
              f"{'N/A':>9}  {'N/A':>8}  {'N/A':>8}  {row['flag']}")
        continue
    print(f"  {int(row['STN']):>5}  {int(row['n_snow']):>8}  {int(row['n_valid_rho']):>7}  "
          f"{row['rho_mean']:>9.1f}  {row['rho_min']:>8.1f}  {row['rho_p25']:>8.1f}  {row['flag']}")

# 플래그 지점 요약
print()
for level in ["HIGH", "MED", "LOW"]:
    stns = qc_df[qc_df["flag"].str.startswith(level)]["STN"].astype(int).tolist()
    if stns:
        print(f"  [{level}] 플래그 지점: {stns}")

# snow_loss.py 적용 시 권장 설정 출력
high_stns = qc_df[qc_df["flag"].str.startswith("HIGH")]["STN"].astype(int).tolist()
med_stns  = qc_df[qc_df["flag"].str.startswith("MED")]["STN"].astype(int).tolist()
suggest   = set(high_stns + med_stns)
print()
print(f"  ※ snow_loss.py 적용 권장 (HIGH+MED):")
print(f"     QC_FLAG_STNS = {suggest if suggest else 'set()  # 플래그 지점 없음'}")

# =============================================================================
#  시각화 1: 지점별 rho_est 시계열 (적설 있는 지점만)
# =============================================================================

active_stns = qc_df[qc_df["n_valid_rho"] > 0]["STN"].astype(int).tolist()
ncols = 3
nrows = int(np.ceil(len(active_stns) / ncols))

fig1, axes = plt.subplots(nrows, ncols,
                           figsize=(15, 3.5 * nrows),
                           sharex=False, constrained_layout=True)
axes_flat = np.array(axes).flatten() if nrows > 1 else np.array(axes).flatten()

for ax, stn in zip(axes_flat, active_stns):
    sub = df_raw[(df_raw["STN"] == stn) & (df_raw["HS_board"] > 0)].sort_values("TM")
    row_qc = qc_df[qc_df["STN"] == stn].iloc[0]
    flag_str = row_qc["flag"]

    color = ("crimson"  if flag_str.startswith("HIGH") else
             "darkorange" if flag_str.startswith("MED") else
             "goldenrod"  if flag_str.startswith("LOW") else
             "steelblue")

    ax.plot(sub["TM"], sub["rho_est"], color=color, lw=1.5,
            marker="o", ms=3, label="rho_est")
    ax.axhline(RHO_QC_LOW,  color="crimson",    ls="--", lw=0.9,
               label=f"HIGH 기준 ({RHO_QC_LOW})")
    ax.axhline(RHO_QC_MID,  color="darkorange", ls="--", lw=0.9,
               label=f"MED 기준  ({RHO_QC_MID})")
    ax.axhline(RHO_QC_HIGH, color="goldenrod",  ls="--", lw=0.9,
               label=f"LOW 기준  ({RHO_QC_HIGH})")
    ax.set_title(f"STN {stn}  [{flag_str.split()[0]}]",
                 fontsize=9, fontweight="bold", color=color)
    ax.set_ylabel("역산 밀도 (kg/m³)", fontsize=8)
    ax.set_ylim(0, 300)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", ls="--", alpha=0.3)

# 빈 축 숨기기
for ax in axes_flat[len(active_stns):]:
    ax.set_visible(False)

# 공통 범례
handles, labels = axes_flat[0].get_legend_handles_labels()
fig1.legend(handles, labels, loc="lower right", fontsize=8, ncol=2)

fig1.suptitle(
    f"SWE 역산 밀도 (rho_est = SWE_cum / HS_board)  ·  "
    f"{start_dt.strftime('%Y-%m-%d')} ~ {end_dt.strftime('%Y-%m-%d')}",
    fontsize=11, fontweight="bold"
)
fig1_path = os.path.join(FIG_DIR, "qc_rho_est_timeseries.png")
fig1.savefig(fig1_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n  [저장] {fig1_path}")

# =============================================================================
#  시각화 2: rho_p25 막대 차트 (지점별 비교)
# =============================================================================

plot_df = qc_df[qc_df["n_valid_rho"] > 0].copy().sort_values("rho_p25")

colors_bar = []
for _, row in plot_df.iterrows():
    f = row["flag"]
    colors_bar.append(
        "crimson"    if f.startswith("HIGH") else
        "darkorange" if f.startswith("MED")  else
        "goldenrod"  if f.startswith("LOW")  else
        "steelblue"
    )

fig2, ax2 = plt.subplots(figsize=(12, 5), dpi=120)
bars = ax2.bar(plot_df["STN"].astype(int).astype(str), plot_df["rho_p25"],
               color=colors_bar, edgecolor="gray", linewidth=0.5, alpha=0.85)
ax2.errorbar(range(len(plot_df)),
             plot_df["rho_mean"],
             fmt="D", color="black", ms=5, lw=1.2, label="rho_mean", zorder=5)

ax2.axhline(RHO_QC_LOW,  color="crimson",    ls="--", lw=1.2,
            label=f"HIGH 기준: {RHO_QC_LOW} kg/m³")
ax2.axhline(RHO_QC_MID,  color="darkorange", ls="--", lw=1.2,
            label=f"MED 기준: {RHO_QC_MID} kg/m³")
ax2.axhline(RHO_QC_HIGH, color="goldenrod",  ls="--", lw=1.2,
            label=f"LOW 기준: {RHO_QC_HIGH} kg/m³")

ax2.set_xlabel("STN", fontsize=10)
ax2.set_ylabel("역산 밀도 하위 25% (kg/m³)", fontsize=10)
ax2.set_title("지점별 SWE 역산 밀도 하위 25% — QC 판정", fontsize=11, fontweight="bold")
ax2.legend(fontsize=9, loc="upper left")
ax2.grid(axis="y", ls="--", alpha=0.3)
ax2.tick_params(axis="x", rotation=45, labelsize=8)

fig2_path = os.path.join(FIG_DIR, "qc_rho_p25_bar.png")
fig2.savefig(fig2_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  [저장] {fig2_path}")

print("\n  QC 테스트 완료!")
print(f"  결과 저장 위치: {FIG_DIR}")
