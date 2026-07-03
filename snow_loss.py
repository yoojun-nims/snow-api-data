# =============================================================================
#  snow_loss.py — 눈 무게 지도: 융해·승화·유출 손실량 추정
#  기반자료: 기상청 ASOS 시간자료 (24개소 적설판 관측소)
#
#  ■ 산출 구조 (경로 A + B 이중화)
#    [경로 A] 실측 역산  : L_실측 = (SWE_cum / HS_board) × HS_board × g  [검증 기준]
#    [경로 B] 간소화 SNOWPACK 물리모델
#              M_melt    : 융해 손실량 (에너지수지 기반, W/m²)
#              M_subl    : 승화 손실량 (벌크 공기역학식)
#              M_runoff  : 유출 손실량 (융해수 보유용량 초과분)
#              ΔHS_comp  : 압밀침하 (점성 압축 모델)
#    [보정]   통계적 보정: Bias = L_model − L_실측 → 선형회귀 (α, β)
#             조건부 보정: 기온 구간별 (TA > -3°C 습설 / TA ≤ -3°C 건설)
#
#  ■ 신적설 밀도 적용 기준: 일본 기준 (50~150 kg/m³)  ← 기존 코드(50~300)와 다름
#    근거: SNOWPACK 모델 신설(新雪) 표준 범위와 일치
#          압밀 시뮬레이션 시작값으로 정합; 기존 50~300은 관측 역산용 혼합 범위
#          동해안 습설(150~300) 특성은 물리 파라미터 보정(중장기) 단계에서 별도 보정
#
#  ■ SNOWPACK 입력 기상변수 (8종)
#    WS(풍속), TA(기온), TD(이슬점온도), HM(상대습도),
#    RN(강수량), SI(일사량), TS(지면온도), CA_TOT(전운량)
#
#  ■ 대상: 24개소 적설판 관측소 (BOARD_STNS, 97개소 중 부분집합)
#  ■ 분석 기간: 2024-11-26 ~ 2024-11-29 (기존 snow_load.py 동일)
#  ■ 산출 주기: 3시간 간격 출력 (물리모델 내부: 1시간 시간스텝)
#
#  참고:
#    Lehning et al. (1999, 2002) SNOWPACK model
#    Anderson (1976) snow compaction / fresh snow density
#    Hedstrom & Pomeroy (1998) fresh snow density formula
#    일본 방재과학기술연구소(NIED) 유키오로시그널 시스템
#    이영규 외 (2015) 한국방재학회논문집 Vol.15 No.1 (경로 A 참고)
# =============================================================================

import pandas as pd
import numpy as np
import glob
import os
import warnings
from scipy import stats
warnings.filterwarnings("ignore")

# =============================================================================
#  분석 설정
# =============================================================================

START_DATE = "202411260000"
END_DATE   = "202411292300"

BASE_DIR    = r"E:\SNOW\API_DATA\HOUR"
OUTPUT_DIR  = r"E:\SNOW\OUTPUT"
FIG_DIR     = os.path.join(OUTPUT_DIR, "figures_loss")
STATIONS_CSV = r"E:\SNOW\API_DATA\station_inform.csv"
SHAPEFILE    = r"E:\SNOW\API_DATA\BND_SIDO_PG\BND_SIDO_PG.shp"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ── 적설판식 관측 지점 목록 (24개소) ──────────────────────────────────────
BOARD_STNS = {
    93, 102, 104, 108, 112, 115, 119, 131, 133, 136,
   138, 143, 146, 152, 155, 156, 159, 165, 168, 169,
   177, 184, 189, 298
}

MISSING_VALUES = [-9, -9.0, -99.0, -999.0]


# =============================================================================
#  물리 상수
# =============================================================================

G       = 9.81          # 중력가속도 (m/s²)
RHO_W   = 1000.0        # 물 밀도 (kg/m³)
L_F     = 334000.0      # 융해 잠열 (J/kg)
L_S     = 2.835e6       # 승화 잠열 (J/kg, 0°C 기준)
CP_AIR  = 1005.0        # 공기 비열 (J/kg/K)
RHO_AIR = 1.29          # 공기 밀도 (kg/m³)
SIGMA   = 5.67e-8       # Stefan-Boltzmann 상수 (W/m²/K⁴)
EPSILON_SNOW = 0.97     # 적설 방사율

# ── 신적설 밀도: 일본 기준 적용 ───────────────────────────────────────────
RHO_NEW_MIN = 50        # kg/m³ (건조 신설 하한)
RHO_NEW_MAX = 150       # kg/m³ (일본·SNOWPACK 표준 신설 상한)

# 기존적설 밀도 범위 (압밀된 눈까지 포함)
RHO_MIN = 50            # kg/m³
RHO_MAX = 500           # kg/m³

# ── 에너지수지 파라미터 ────────────────────────────────────────────────────
ALBEDO_FRESH = 0.85     # 신설 알베도
ALBEDO_OLD   = 0.40     # 노화 적설 알베도 (하한)
ALBEDO_TAU_H = 36.0     # 알베도 노화 시상수 (시간) [건설: 36~72h, 습설: 12~24h]

C_H = 0.002             # 감열 벌크 전달계수 (풍속 10m 기준)
C_E = 0.002             # 승화 벌크 전달계수

K_GRND = 0.02           # 지면-적설 경계 열전도율 (W/m²/°C, 단순화)

T_SNOW_THRESHOLD = 1.5  # 눈/비 판별 기온 임계값 (°C)

# ── 압밀(Compaction) 파라미터 (Anderson 1976) ─────────────────────────────
ETA0  = 3.6e6           # 기준 점성계수 (Pa·s)
C_RHO = 0.023           # 밀도 항 계수 (m³/kg)
C_TEM = 0.04            # 온도 항 계수 (1/°C)

# ── 유출 파라미터 ─────────────────────────────────────────────────────────
THETA_RET = 0.05        # 적설 내 액체수 보유율 (SWE 대비)

DT    = 3600.0          # 물리모델 시간스텝 (초, 1시간)
P_ATM = 101325.0        # 표준 대기압 (Pa)

# ── 통계적 보정 기온 구간 ─────────────────────────────────────────────────
TA_WET_DRY_THRESH = -3.0   # 습설/건설 구분 기온 (°C)


# =============================================================================
#  STEP 1. 데이터 로딩 및 전처리
# =============================================================================

start_dt   = pd.to_datetime(START_DATE, format="%Y%m%d%H%M")
end_dt     = pd.to_datetime(END_DATE,   format="%Y%m%d%H%M")
date_range = pd.date_range(start=start_dt.date(), end=end_dt.date(), freq="D")

print("=" * 65)
print("  STEP 1. 데이터 로딩 및 전처리")
print("=" * 65)
print(f"  분석 기간 : {start_dt} ~ {end_dt}")
print(f"  대상 지점 : 24개소 적설판 관측소 (BOARD_STNS)")
print(f"  물리모델  : 간소화 SNOWPACK (1h 시간스텝, 3h 출력)")
print("=" * 65)

all_files = []
for dt in date_range:
    folder = os.path.join(BASE_DIR, dt.strftime("%Y%m"), dt.strftime("%d"))
    if not os.path.exists(folder):
        print(f"  [경고] 폴더 없음: {folder}")
        continue
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    print(f"  [{dt.strftime('%Y.%m.%d')}] 파일 수: {len(files)}개")
    all_files.extend(files)

print(f"\n  총 파일 수: {len(all_files)}개")

all_dfs = []
for f in all_files:
    try:
        all_dfs.append(pd.read_csv(f, encoding="cp949"))
    except Exception as e:
        print(f"  [오류] {os.path.basename(f)}: {e}")

if not all_dfs:
    raise SystemExit(f"파일 로딩 실패: {BASE_DIR}")

df_raw = pd.concat(all_dfs, ignore_index=True)

# ── 기본 전처리 ───────────────────────────────────────────────────────────
df_raw["TM"] = pd.to_datetime(
    df_raw["TM"].astype(str), format="%Y%m%d%H%M", errors="coerce"
)
df_raw = df_raw[(df_raw["TM"] >= start_dt) & (df_raw["TM"] <= end_dt)].copy()

str_cols = ["WW", "CT"]
num_cols = [c for c in df_raw.columns if c not in ["TM"] + str_cols]
for col in num_cols:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

df_raw.replace(MISSING_VALUES, float("nan"), inplace=True)
df_raw = df_raw.sort_values(["TM", "STN"]).reset_index(drop=True)

# ── 24개소 필터링 ─────────────────────────────────────────────────────────
df_raw = df_raw[df_raw["STN"].isin(BOARD_STNS)].copy()

# ── 누락 시간 자동 생성 ───────────────────────────────────────────────────
full_time = pd.date_range(start=start_dt, end=end_dt, freq="h")
all_stns  = sorted(df_raw["STN"].dropna().unique().astype(int))

grid = pd.MultiIndex.from_product([full_time, all_stns], names=["TM", "STN"])
df_all = pd.merge(
    pd.DataFrame(index=grid).reset_index(),
    df_raw, on=["TM", "STN"], how="left"
)

df_all.loc[df_all["IR"] == 3, "RN"] = 0.0
df_all.loc[(df_all["RN"] > 0) & (df_all["SD_HR3"].isna()), "SD_HR3"] = 0.0

print(f"\n  데이터 크기: {len(df_all):,}행 × {len(df_all.columns)}열")
print(f"  관측 지점 : {df_all['STN'].nunique()}개")
print(f"  시각 범위 : {df_all['TM'].min()} ~ {df_all['TM'].max()}")
print("\n  STEP 1 완료!")


# =============================================================================
#  STEP 2. 변수 준비
#  - SNOWPACK 입력 8종: WS, TA, TD, HM, RN, SI, TS, CA_TOT
#  - 실측 역산(경로 A)용: SWE_gauge(RN 누적), HS_board(SD_TOT)
# =============================================================================

print("\n" + "=" * 65)
print("  STEP 2. 변수 준비")
print("=" * 65)

# ── 2-1. 단위 변환 및 변수명 매핑 ────────────────────────────────────────
#   SNOWPACK 기상강제력 (8종)
#     RN  (mm/h)   → RN_h    : 시간 강수량 (SNOWPACK 강수 입력)
#     TA  (°C)     → TA      : 기온
#     TD  (°C)     → TD      : 이슬점온도
#     HM  (%)      → HM      : 상대습도
#     WS  (m/s)    → WS      : 풍속
#     SI  (MJ/m²)  → SI_Wm2 : 일사량 → W/m² 변환 (÷ 3600 × 1e6)
#     TS  (°C)     → TS      : 지면온도
#     CA_TOT(1/10) → CA_TOT  : 전운량 → 장파복사 대기 방사율 보정 (Q_lw 개선)
#
#   실측 역산용
#     SD_HR3 (cm) → HN_3h  (mm) : 3시간 신적설 (적설판, ×10)
#     SD_DAY (cm) → HN_day (mm) : 일 신적설   (적설판, ×10)
#     SD_TOT (cm) → HS_board(mm): 전체 적설깊이 (×10) = HS_laser 대용
#     RN     (mm) → SWE_3h (mm) : 1h 강수 누적으로 SWE_gauge 근사

df_all["RN_h"]    = df_all["RN"].fillna(0)              # 시간 강수량 (mm)
df_all["SI_Wm2"]  = df_all["SI"].clip(lower=0) * 1e6 / 3600  # MJ/m²/h → W/m²
df_all["HN_3h"]   = df_all["SD_HR3"] * 10              # cm → mm
df_all["HN_day"]  = df_all["SD_DAY"]  * 10             # cm → mm
df_all["HS_board"]= df_all["SD_TOT"]  * 10             # cm → mm (HS_board 대용)
# CA_TOT: 전운량 (1/10 단위, 0~10) → 장파복사 대기 방사율 보정용
# 결측 시 5 (중간값, 반흐림 상태) 대입
df_all["CA_TOT"]  = pd.to_numeric(df_all["CA_TOT"], errors="coerce").clip(0, 10)
df_all["CA_TOT"]  = df_all["CA_TOT"].fillna(5.0)

# ── 2-2. SWE_gauge 누적 (경로 A) ──────────────────────────────────────────
# 강우 제외: TA ≤ T_SNOW_THRESHOLD(1.5°C) 조건 적용 (Dai 2008, J. Geophys. Res.)
# 강우(TA > 1.5°C) 시각의 RN은 적설 SWE에 포함하지 않음
df_all = df_all.sort_values(["STN", "TM"]).reset_index(drop=True)
df_all["RN_snow"] = df_all["RN_h"].where(
    df_all["TA"] <= T_SNOW_THRESHOLD, other=0.0
).fillna(0)
df_all["SWE_cum"] = (
    df_all.groupby("STN")["RN_snow"]
    .transform(lambda x: x.cumsum())
)

# ── 2-3. 결과 확인 ────────────────────────────────────────────────────────
snow_vars = {
    "RN_h   (시간 강수량, mm)"          : "RN_h",
    "TA     (기온, °C)"                  : "TA",
    "TD     (이슬점온도, °C)"            : "TD",
    "HM     (상대습도, %)"               : "HM",
    "WS     (풍속, m/s)"                 : "WS",
    "SI_Wm2 (일사량, W/m²)"             : "SI_Wm2",
    "TS     (지면온도, °C)"              : "TS",
    "CA_TOT (전운량, 1/10)"             : "CA_TOT",
    "HS_board (전체 적설깊이, mm)"       : "HS_board",
    "HN_3h  (3h 신적설, mm)"            : "HN_3h",
    "SWE_cum(누적 SWE, mm)"             : "SWE_cum",
}
print("\n── SNOWPACK 입력변수 유효값 현황 ──────────────────────────────")
for lbl, col in snow_vars.items():
    n = df_all[col].notna().sum()
    print(f"  {lbl:<42} 유효: {n:,}행")

print("\n  STEP 2 완료!")


# =============================================================================
#  STEP 3. 경로 A: 실측 역산 L_실측 (검증 기준값)
#
#  snow_load.py 와 동일한 적설판 기반 밀도 우선순위 체인 적용:
#    1순위: rho_new_board_3h   = SWE_3h / HN_3h × 1000       (3시간 신적설 직접 관측)
#    2순위: rho_new_event_board = SWE_event / HN_3h_event_cum × 1000 (이벤트 누적)
#    3순위: rho_exist           = SWE_cum / HS_board × 1000   (현재 적설 평균밀도)
#
#  L_실측(kN/m²) = ρ_for_board × HS_board × 9.81 × 10⁻⁶
#
#  ※ 손실(융해·승화·유출)이 이미 결과(HS_board)에 암묵적으로 반영된 값
#     손실 성분 분리 불가 → 경로 B 모델과 비교하여 Bias 진단에 사용
# =============================================================================

print("\n" + "=" * 65)
print("  STEP 3. 경로 A: 실측 역산 L_실측")
print("=" * 65)
print("  밀도 우선순위: rho_new_board_3h → rho_new_event_board → rho_exist")

GAP_HOURS_BOARD = 9   # 이벤트 간격 기준 (snow_load.py 동일)
MIN_HN_3H       = 10.0  # 유효 신적설 최소값 (mm) — snow_load.py 동일 (WMO 기준)

# ── 3-1. 1순위: rho_new_board_3h (3시간 신적설 직접 관측) ────────────────
df_all["SWE_3h"] = df_all["RN_snow"]   # 강우 제외된 눈만의 시간 강수량 (STEP 2에서 산출)

mask_board_3h = (
    df_all["SWE_3h"] > 0
) & (
    df_all["HN_3h"].fillna(0) >= MIN_HN_3H
)
df_all["rho_new_board_3h"] = float("nan")
df_all.loc[mask_board_3h, "rho_new_board_3h"] = (
    df_all.loc[mask_board_3h, "SWE_3h"]
    / df_all.loc[mask_board_3h, "HN_3h"]
) * 1000
df_all["rho_new_board_3h"] = df_all["rho_new_board_3h"].clip(RHO_MIN, RHO_MAX)

# ── 3-2. 2순위: rho_new_event_board (이벤트 누적 기반) ───────────────────
def assign_event_id(series, gap_hours):
    """
    시계열 series > 0 을 트리거로 이벤트 ID 부여 (snow_load.py 동일)
    gap_hours 시간 이상 연속 비발생 → 새 이벤트, 비발생 구간은 0
    """
    active = (series > 0).fillna(False)
    past_all_inactive = (
        (~active).shift(1)
        .rolling(gap_hours, min_periods=gap_hours)
        .min().fillna(1).astype(bool)
    )
    new_event = active & past_all_inactive
    return new_event.cumsum().where(active, 0)

df_all["event_id_board"] = (
    df_all.groupby("STN")["HN_3h"]
    .transform(lambda x: assign_event_id(x.fillna(0), GAP_HOURS_BOARD))
    .astype(int)
)

# 이벤트 시작 시점의 누적 SWE 기준값
board_event_rows = df_all[df_all["event_id_board"] > 0]
board_ref = (
    board_event_rows
    .groupby(["STN", "event_id_board"])
    .first()[["SWE_cum", "SWE_3h"]]
)
board_ref["swe_at_estart"] = board_ref["SWE_cum"] - board_ref["SWE_3h"].fillna(0)
board_ref = board_ref[["swe_at_estart"]]
df_all = df_all.join(board_ref, on=["STN", "event_id_board"])

# 이벤트 누적 SWE
df_all["SWE_event_board"] = df_all["SWE_cum"] - df_all["swe_at_estart"]
df_all.loc[df_all["event_id_board"] == 0, "SWE_event_board"] = float("nan")

# 이벤트 내 HN_3h 누적합
board_mask_event = df_all["event_id_board"] > 0
df_all["HN_3h_event_cum"] = float("nan")
df_all.loc[board_mask_event, "HN_3h_event_cum"] = (
    df_all[board_mask_event]
    .groupby(["STN", "event_id_board"])["HN_3h"]
    .transform(lambda x: x.fillna(0).cumsum())
)

# rho_new_event_board 산출
mask_event_board = (
    (df_all["event_id_board"] > 0)
    & (df_all["SWE_event_board"] > 0)
    & (df_all["HN_3h_event_cum"] > 0)
)
df_all["rho_new_event_board"] = float("nan")
df_all.loc[mask_event_board, "rho_new_event_board"] = (
    df_all.loc[mask_event_board, "SWE_event_board"]
    / df_all.loc[mask_event_board, "HN_3h_event_cum"]
) * 1000
df_all["rho_new_event_board"] = df_all["rho_new_event_board"].clip(RHO_MIN, RHO_MAX)

# ── 3-3. 3순위: rho_exist (현재 적설 평균밀도) ───────────────────────────
mask_exist = (df_all["SWE_cum"] > 0) & (df_all["HS_board"] > 0)
df_all["rho_exist"] = float("nan")
df_all.loc[mask_exist, "rho_exist"] = (
    df_all.loc[mask_exist, "SWE_cum"]
    / df_all.loc[mask_exist, "HS_board"]
) * 1000
df_all["rho_exist"] = df_all["rho_exist"].clip(RHO_MIN, RHO_MAX)

# ── 3-4. 우선순위 combine ────────────────────────────────────────────────
df_all["rho_for_board"] = (
    df_all["rho_new_board_3h"]
    .combine_first(df_all["rho_new_event_board"])
    .combine_first(df_all["rho_exist"])
)

# ── 3-5. L_실측 산출 ─────────────────────────────────────────────────────
mask_load_a = (
    df_all["rho_for_board"].notna()
    & df_all["HS_board"].notna()
    & (df_all["HS_board"] > 0)
)
df_all["L_obs"] = float("nan")
df_all.loc[mask_load_a, "L_obs"] = (
    df_all.loc[mask_load_a, "rho_for_board"]
    * df_all.loc[mask_load_a, "HS_board"]
    * G * 1e-6
)

# ── 3-6. 밀도 우선순위 현황 출력 ─────────────────────────────────────────
n_3h    = df_all["rho_new_board_3h"].notna().sum()
n_event = (df_all["rho_new_board_3h"].isna() & df_all["rho_new_event_board"].notna()).sum()
n_exist = (df_all["rho_for_board"].notna()
           & df_all["rho_new_board_3h"].isna()
           & df_all["rho_new_event_board"].isna()).sum()
n_obs   = df_all["L_obs"].notna().sum()

print(f"\n  밀도 적용 현황:")
print(f"    1순위 rho_new_board_3h    (3시간 신적설): {n_3h:>5}행")
print(f"    2순위 rho_new_event_board (이벤트 누적): {n_event:>5}행")
print(f"    3순위 rho_exist           (현재 평균밀도): {n_exist:>5}행")
print(f"\n  L_실측 유효값: {n_obs:,}행")
if n_obs > 0:
    print(f"  범위: {df_all['L_obs'].min():.3f} ~ {df_all['L_obs'].max():.3f} kN/m²")
    print(f"  평균: {df_all['L_obs'].mean():.3f} kN/m²")

print("\n  STEP 3 완료!")


# =============================================================================
#  STEP 4. 경로 B: 간소화 SNOWPACK 물리모델
#
#  지점별 1시간 시간스텝으로 적설 상태 변수 시뮬레이션:
#    HS    : 적설 깊이 (mm)
#    rho   : 적설 밀도 (kg/m³)
#    SWE   : 수분당량 (mm)
#    albedo: 표면 알베도
#
#  손실항 별도 계산:
#    M_melt   : 융해 손실 (에너지수지, kg/m²)
#    M_subl   : 승화 손실 (벌크 공기역학식, kg/m²)
#    M_runoff : 유출 손실 (융해수 보유 한계 초과분, kg/m²)
#    ΔHS_comp : 압밀침하 (점성 압축 모델, mm)
# =============================================================================

print("\n" + "=" * 65)
print("  STEP 4. 경로 B: 간소화 SNOWPACK 물리모델")
print("=" * 65)


# ── 4-0. 물리 함수 정의 ───────────────────────────────────────────────────

def sat_vapor_pressure(T_C):
    """
    포화 수증기압 (Pa), T in °C
    WMO/Buck 공식 (0°C 이하는 얼음 위 기준)
    """
    T = np.atleast_1d(np.asarray(T_C, dtype=float))
    es = np.where(
        T >= 0,
        611.2 * np.exp(17.67 * T / (T + 243.5)),   # 물 위
        611.2 * np.exp(22.46 * T / (T + 272.6))    # 얼음 위
    )
    return float(es)


def specific_humidity(e_Pa, P_Pa=P_ATM):
    """비습 (kg/kg)"""
    return 0.622 * e_Pa / (P_Pa - 0.378 * e_Pa)


def new_snow_density(TA_C, WS_ms):
    """
    신적설 밀도 (kg/m³), 일본 기준 50~150 kg/m³ 적용
    Hedstrom & Pomeroy (1998) 온도 의존식 + 풍속 보정
    """
    rho = 67.92 + 51.25 * np.exp(max(TA_C, -15.0) / 2.59)
    # 풍속에 의한 밀도 증가 (바람에 날린 눈은 더 촘촘히 쌓임)
    rho += 0.5 * min(WS_ms, 10.0) ** 2
    return float(np.clip(rho, RHO_NEW_MIN, RHO_NEW_MAX))


def compute_albedo_decay(albedo_prev, TA_C, dt_h):
    """
    알베도 노화: 지수 감쇠
    시상수: 건설(TA ≤ -3°C) 36h, 습설(TA > -3°C) 12h
    """
    tau = 12.0 if TA_C > TA_WET_DRY_THRESH else ALBEDO_TAU_H
    return ALBEDO_OLD + (albedo_prev - ALBEDO_OLD) * np.exp(-dt_h / tau)


def compute_longwave_net(TA_C, T_snow_C, CA_TOT_tenth=5.0):
    """
    순 장파복사 (W/m²)
    대기 방출률: Unsworth & Monteith (1975) 운량 보정식
      n       = CA_TOT / 10          (0=맑음, 1=흐림)
      eps_clr = 0.72                 (맑은 하늘 방사율, 겨울철 기준)
      eps_atm = eps_clr × (1 + 0.26 × n)
    CA_TOT 결측 시 기본값 5.0 (반흐림, 0.72×1.13 ≈ 0.81) 사용
    """
    TA_K = TA_C + 273.15
    Ts_K = T_snow_C + 273.15
    n       = np.clip(CA_TOT_tenth, 0.0, 10.0) / 10.0   # 0~1
    eps_atm = 0.72 * (1.0 + 0.26 * n)                   # 0.72(맑음)~0.91(흐림)
    Q_lw_down = eps_atm * SIGMA * TA_K ** 4
    Q_lw_up   = EPSILON_SNOW * SIGMA * Ts_K ** 4
    return float(Q_lw_down - Q_lw_up)


def compute_melt(SI_Wm2, TA_C, WS_ms, TD_C, TS_C, albedo, T_snow_C, CA_TOT_tenth=5.0):
    """
    융해량 산출 (kg/m² per 1h timestep)
    에너지수지: Q_net = Q_sw + Q_lw + Q_sens + Q_grnd
    M_melt = max(0, Q_net) / L_F × DT

    ※ T_snow_C = 0°C 가정 (등온 융해 조건)
    ※ 잠열 항(Q_lat)은 승화 계산에서 별도 처리 (이중계산 방지)
    ※ CA_TOT_tenth: 전운량(1/10) → 장파복사 대기 방사율 보정에 사용
    """
    # 단파복사 (일사 흡수)
    Q_sw = SI_Wm2 * (1.0 - albedo)

    # 순 장파복사 (CA_TOT 운량 보정 적용)
    Q_lw = compute_longwave_net(TA_C, T_snow_C, CA_TOT_tenth)

    # 감열 (공기↔적설 표면 온도차 × 풍속)
    Q_sens = RHO_AIR * CP_AIR * C_H * max(WS_ms, 0.5) * (TA_C - T_snow_C)

    # 지중열전도 (지면온도 → 적설 하면)
    Q_grnd = K_GRND * (TS_C - T_snow_C) if not np.isnan(TS_C) else 0.0

    Q_net = Q_sw + Q_lw + Q_sens + Q_grnd
    M_melt_kgm2 = max(0.0, Q_net) / L_F * DT
    return float(M_melt_kgm2)


def compute_sublimation(TA_C, WS_ms, TD_C, HM, T_snow_C):
    """
    승화량 산출 (kg/m² per 1h timestep)
    벌크 공기역학식:
      E = ρ_air × C_E × WS × (q_sat(T_snow) − q_air(TD))
      M_subl = max(0, E) × DT   [양수 = 승화(질량 손실)]
      M_subl < 0 → 응결(질량 증가, 서리 생성) → 반환값 0 (질량 손실만 산출)

    비습 계산:
      TD 우선 사용, 결측 시 HM으로 대체
    """
    # 적설 표면 포화비습
    e_snow = sat_vapor_pressure(T_snow_C)
    q_snow = specific_humidity(e_snow)

    # 대기 실제 비습 (TD 우선, HM 대체)
    if not np.isnan(TD_C):
        e_air = sat_vapor_pressure(TD_C)
    elif not np.isnan(HM):
        e_air = HM / 100.0 * sat_vapor_pressure(TA_C)
    else:
        return 0.0

    q_air = specific_humidity(e_air)

    # 승화 플럭스 (양수: 표면 건조 → 승화 발생)
    E_kg_m2_s = RHO_AIR * C_E * max(WS_ms, 0.5) * (q_snow - q_air)
    M_subl = max(0.0, E_kg_m2_s) * DT
    return float(M_subl)


def compute_compaction(HS_mm, rho_kgm3, T_snow_C):
    """
    압밀침하량 (mm, 음수 = 침하)
    Anderson (1976) 점성 압축 모델:
      변형률 = 과부하응력 / 점성계수
      점성계수 = ETA0 × exp(C_RHO × rho + C_TEM × |T_snow|)
      ΔHS_comp = -HS × 변형률 × DT

    ※ 상부 적설하중에 의한 자체 압축만 반영
       (소결에 의한 시간경과 압축은 단순화 생략)
    """
    if HS_mm <= 0:
        return 0.0
    SWE_mm = HS_mm * rho_kgm3 / 1000.0
    sigma  = SWE_mm * 1e-3 * RHO_W * G   # 과부하응력 (N/m²)
    T_abs  = abs(min(T_snow_C, 0.0))      # |T_snow| (°C)
    eta    = ETA0 * np.exp(C_RHO * rho_kgm3 + C_TEM * T_abs)
    strain_rate = sigma / eta              # 1/s
    dHS_comp = -HS_mm * strain_rate * DT  # mm (음수)
    return float(max(dHS_comp, -HS_mm))   # 최대 침하 = 현 깊이까지


def compute_runoff(M_melt_kgm2, SWE_mm):
    """
    유출량 (kg/m²): 융해수 중 적설 내 보유용량 초과분
    M_retained = SWE × THETA_RET
    M_runoff   = max(0, M_melt − M_retained)
    """
    M_retained = SWE_mm * THETA_RET
    M_runoff   = max(0.0, M_melt_kgm2 - M_retained)
    return float(M_runoff)


def compute_refreeze(w_liq_mm, Q_net_neg_Wm2):
    """
    재동결량 산출 (kg/m² per 1h timestep)
    조건: TA < 0°C (T_snow < 0) AND w_liq > 0 (액체수 존재)
    에너지 제한: Q_net < 0 (에너지 부족 → 냉각)
      M_refreeze = min(w_liq, |Q_net| × DT / L_F)
    효과:
      - w_liq 감소 (액체수 → 얼음 전환)
      - rho_sim 증가 (얼음 충진 → 밀도 상승)
      - M_runoff 감소 (재동결된 만큼 유출 차단)
    참고: Lehning et al. (2002) SNOWPACK model
    """
    if w_liq_mm <= 0 or Q_net_neg_Wm2 >= 0:
        return 0.0
    Q_refreeze   = abs(Q_net_neg_Wm2) * DT        # J/m²
    M_refreeze   = min(w_liq_mm, Q_refreeze / L_F) # kg/m² (= mm)
    return float(max(0.0, M_refreeze))


# ── 4-1. 지점별 SNOWPACK 시뮬레이션 루프 ─────────────────────────────────

result_rows = []

for stn in sorted(BOARD_STNS):
    df_stn = df_all[df_all["STN"] == stn].sort_values("TM").reset_index(drop=True)
    if len(df_stn) == 0:
        continue

    # ── 초기 상태: 분석 시작 시점의 관측값으로 초기화 ──────────────────
    HS0   = df_stn["HS_board"].iloc[0]
    HS0   = HS0 if pd.notna(HS0) and HS0 > 0 else 0.0
    SWE0  = df_stn["SWE_cum"].iloc[0]
    SWE0  = SWE0 if pd.notna(SWE0) and SWE0 > 0 else 0.0

    if HS0 > 0 and SWE0 > 0:
        rho0 = np.clip(SWE0 / HS0 * 1000, RHO_MIN, RHO_MAX)
    elif HS0 > 0:
        rho0 = 200.0    # 초기 밀도 기본값 (kg/m³)
    else:
        rho0 = 100.0

    # ── 상태 변수 초기화 ────────────────────────────────────────────────
    HS_sim    = HS0         # 시뮬레이션 적설 깊이 (mm)
    rho_sim   = rho0        # 시뮬레이션 밀도 (kg/m³)
    SWE_sim   = SWE0        # 시뮬레이션 SWE (mm)
    albedo    = ALBEDO_FRESH if HS0 > 0 else ALBEDO_OLD
    w_liq     = 0.0         # 적설 내 액체수 (mm)

    # ── 누적 손실량 (분석 기간 누적) ────────────────────────────────────
    M_melt_cum     = 0.0
    M_subl_cum     = 0.0
    M_runoff_cum   = 0.0
    M_refreeze_cum = 0.0
    HS_comp_cum    = 0.0

    for idx, row in df_stn.iterrows():
        # 기상 강제력 (결측 시 안전한 기본값 사용)
        TA   = row["TA"]     if pd.notna(row["TA"])     else 0.0
        WS   = row["WS"]     if pd.notna(row["WS"])     else 0.0
        TD   = row["TD"]     if pd.notna(row["TD"])     else float("nan")
        HM   = row["HM"]     if pd.notna(row["HM"])     else float("nan")
        RN   = row["RN_snow"] if pd.notna(row["RN_snow"]) else 0.0  # 강우 제외
        SI   = row["SI_Wm2"] if pd.notna(row["SI_Wm2"]) else 0.0
        TS   = row["TS"]     if pd.notna(row["TS"])     else TA   # 지면온도 결측 → 기온 대체
        CA   = row["CA_TOT"] if pd.notna(row["CA_TOT"]) else 5.0  # 전운량 결측 → 중간값

        # ── 1. 신적설 적층 ───────────────────────────────────────────────
        is_snow = (TA <= T_SNOW_THRESHOLD) and (RN > 0)
        if is_snow:
            rho_new = new_snow_density(TA, WS)
            dHS_new = RN / rho_new * 1000.0   # SWE(mm) → 깊이(mm)
            # 가중 평균 밀도 업데이트
            if HS_sim + dHS_new > 0:
                rho_sim = (rho_sim * HS_sim + rho_new * dHS_new) / (HS_sim + dHS_new)
            HS_sim  += dHS_new
            SWE_sim += RN
            albedo   = ALBEDO_FRESH    # 신적설 후 알베도 리셋

        # ── 2. 알베도 노화 ───────────────────────────────────────────────
        albedo = compute_albedo_decay(albedo, TA, dt_h=1.0)
        albedo = max(albedo, ALBEDO_OLD)

        # ── 눈이 없으면 손실 계산 불필요 ────────────────────────────────
        if HS_sim <= 0 or SWE_sim <= 0:
            HS_sim = 0.0; SWE_sim = 0.0; w_liq = 0.0
            result_rows.append({
                "TM": row["TM"], "STN": stn,
                "HS_model": 0.0, "rho_model": float("nan"),
                "SWE_model": 0.0, "L_model": 0.0,
                "M_melt": 0.0, "M_subl": 0.0, "M_runoff": 0.0,
                "M_refreeze": 0.0, "dHS_comp": 0.0,
                "M_melt_cum": M_melt_cum, "M_subl_cum": M_subl_cum,
                "M_runoff_cum": M_runoff_cum, "M_refreeze_cum": M_refreeze_cum,
                "HS_comp_cum": HS_comp_cum,
                "albedo": albedo, "TA": TA, "WS": WS,
                "L_obs": row.get("L_obs", float("nan")),
            })
            continue

        # ── 3. 눈 표면온도 (단순화: min(0, TA)) ─────────────────────────
        T_snow = min(0.0, TA)

        # ── 4. 융해 / 승화 / 재동결 분기 계산 ──────────────────────────
        #   TA ≤ 0°C: 승화 + 재동결 (w_liq > 0 시)
        #   TA >  0°C: 융해 + 유출 (승화 무시)
        M_refreeze_t = 0.0

        if TA <= 0.0:
            M_melt_t   = 0.0
            M_subl_t   = compute_sublimation(TA, WS, TD, HM, T_snow)
            M_subl_t   = min(M_subl_t, SWE_sim)   # SWE 이상 승화 불가
            M_runoff_t = 0.0

            # ── 재동결: w_liq > 0 이고 TA < 0°C ─────────────────────────
            if w_liq > 0 and TA < 0.0:
                # 에너지수지 (음수 = 냉각 에너지)
                Q_lw_rf  = compute_longwave_net(TA, T_snow, CA)
                Q_sens_rf = RHO_AIR * CP_AIR * C_H * max(WS, 0.5) * (TA - T_snow)
                Q_net_rf  = Q_lw_rf + Q_sens_rf   # SI=0 (야간/음의 에너지 조건)
                M_refreeze_t = compute_refreeze(w_liq, Q_net_rf)
                # 재동결 → 액체수 감소, 밀도 증가
                w_liq   = max(0.0, w_liq - M_refreeze_t)
                if HS_sim > 0:
                    rho_sim = np.clip(
                        rho_sim + M_refreeze_t / (HS_sim * 1e-3),
                        RHO_MIN, RHO_MAX
                    )
        else:
            M_melt_t   = compute_melt(SI, TA, WS, TD, TS, albedo, T_snow, CA)
            M_melt_t   = min(M_melt_t, SWE_sim)   # SWE 이상 융해 불가
            M_subl_t   = 0.0
            # 융해수 → 액체수 보유 후 초과분 유출
            w_liq     += M_melt_t
            M_runoff_t = compute_runoff(w_liq, SWE_sim)
            w_liq      = max(0.0, w_liq - M_runoff_t)

        # ── 5. 압밀침하 ─────────────────────────────────────────────────
        dHS_comp  = compute_compaction(HS_sim, rho_sim, T_snow)

        # ── 6. 상태 업데이트 ─────────────────────────────────────────────
        SWE_sim = max(0.0, SWE_sim - M_melt_t - M_subl_t)
        HS_sim  = max(0.0, HS_sim  + dHS_comp)

        # 밀도 재계산 (SWE/HS 일관성 유지)
        if HS_sim > 0 and SWE_sim > 0:
            rho_sim = np.clip(SWE_sim / HS_sim * 1000.0, RHO_MIN, RHO_MAX)
        elif SWE_sim == 0:
            HS_sim = 0.0; w_liq = 0.0

        # ── 7. 현 적설하중 (L_model) ─────────────────────────────────────
        L_model_t = rho_sim * HS_sim * G * 1e-6 if HS_sim > 0 else 0.0

        # ── 8. 누적 손실 ─────────────────────────────────────────────────
        M_melt_cum     += M_melt_t
        M_subl_cum     += M_subl_t
        M_runoff_cum   += M_runoff_t
        M_refreeze_cum += M_refreeze_t
        HS_comp_cum    += abs(dHS_comp)

        result_rows.append({
            "TM": row["TM"], "STN": stn,
            "HS_model": HS_sim,
            "rho_model": rho_sim if HS_sim > 0 else float("nan"),
            "SWE_model": SWE_sim,
            "L_model": L_model_t,
            "M_melt": M_melt_t, "M_subl": M_subl_t, "M_runoff": M_runoff_t,
            "M_refreeze": M_refreeze_t,
            "dHS_comp": dHS_comp,
            "M_melt_cum": M_melt_cum, "M_subl_cum": M_subl_cum,
            "M_runoff_cum": M_runoff_cum, "M_refreeze_cum": M_refreeze_cum,
            "HS_comp_cum": HS_comp_cum,
            "albedo": albedo, "TA": TA, "WS": WS,
            "L_obs": row["L_obs"] if "L_obs" in row.index else float("nan"),
        })

df_model = pd.DataFrame(result_rows)
df_model = df_model.merge(
    df_all[["TM", "STN", "L_obs", "HS_board", "SWE_cum", "rho_for_board",
            "TA", "WS", "HM", "TD", "SI_Wm2", "TS"]],
    on=["TM", "STN"], how="left", suffixes=("", "_raw")
)
# L_obs 중복 해결: merge 전에 result_rows에 이미 포함 → _raw 컬럼 정리
if "L_obs_raw" in df_model.columns:
    df_model["L_obs"] = df_model["L_obs"].combine_first(df_model["L_obs_raw"])
    df_model.drop(columns=["L_obs_raw"], inplace=True)
for sfx_col in [c for c in df_model.columns if c.endswith("_raw")]:
    df_model.drop(columns=[sfx_col], inplace=True)

n_model = (df_model["L_model"] > 0).sum()
n_obs_v = df_model["L_obs"].notna().sum()
print(f"\n  L_model 유효값 (>0): {n_model:,}행")
print(f"  L_실측  유효값     : {n_obs_v:,}행")
print(f"\n── 손실량 누적 요약 (전 지점 평균) ──────────────────────────────")
for col, lbl, unit in [
    ("M_melt_cum",     "융해 누적",       "kg/m²"),
    ("M_subl_cum",     "승화 누적",       "kg/m²"),
    ("M_runoff_cum",   "유출 누적",       "kg/m²"),
    ("M_refreeze_cum", "재동결 누적",     "kg/m²"),
    ("HS_comp_cum",    "압밀침하 누적",   "mm   "),
]:
    last_vals = df_model.groupby("STN")[col].last()
    print(f"  {lbl:<16}({unit}): 평균={last_vals.mean():.2f}  최대={last_vals.max():.2f}  최소={last_vals.min():.2f}")

print("\n  STEP 4 완료!")


# =============================================================================
#  STEP 5. 통계적 보정 (Bias Correction)
#
#  Bias = L_model − L_실측  (두 값 모두 현재 시점의 실제 적설하중 추정값)
#
#  방법 A: 전체 선형 회귀 보정
#    L_보정 = α × L_model + β   (최소제곱법으로 α, β 추정)
#
#  방법 B: 조건부 보정 (기온 구간별)
#    TA > -3°C (습설): L_보정 = α_wet × L_model + β_wet
#    TA ≤ -3°C (건설): L_보정 = α_dry × L_model + β_dry
#
#  ※ 현 단계(단기 분석)에서는 방법 A 우선 적용
#     축적 자료(2~3 winter season) 확보 후 방법 B로 전환 권장
# =============================================================================

print("\n" + "=" * 65)
print("  STEP 5. 통계적 보정 (Bias Correction)")
print("=" * 65)

# 3시간 간격 필터
df_3h = df_model[df_model["TM"].dt.hour % 3 == 0].copy()

# 비교 가능 쌍 (L_model > 0 & L_obs notna)
pair_mask = df_3h["L_model"].notna() & (df_3h["L_model"] > 0) & df_3h["L_obs"].notna()
df_pair = df_3h[pair_mask].copy()

print(f"\n  비교 가능 쌍: {len(df_pair)}행 ({df_pair['STN'].nunique()}개 지점)")

BC_PARAMS = {}   # 보정 파라미터 저장

if len(df_pair) >= 10:
    # ── 방법 A: 전체 선형 회귀 ──────────────────────────────────────────
    slope_a, intercept_a, r_a, _, _ = stats.linregress(
        df_pair["L_model"], df_pair["L_obs"]
    )
    # L_보정 = α × L_model + β
    # → linregress: L_obs = slope × L_model + intercept
    alpha_a, beta_a = slope_a, intercept_a
    BC_PARAMS["all"] = (alpha_a, beta_a)

    bias_a = df_pair["L_model"] - df_pair["L_obs"]
    rmse_before = np.sqrt((bias_a ** 2).mean())

    df_3h["L_corrected_A"] = float("nan")
    df_3h.loc[df_3h["L_model"] > 0, "L_corrected_A"] = (
        alpha_a * df_3h.loc[df_3h["L_model"] > 0, "L_model"] + beta_a
    ).clip(lower=0)

    L_corr_pair = alpha_a * df_pair["L_model"] + beta_a
    rmse_after  = np.sqrt(((L_corr_pair - df_pair["L_obs"]) ** 2).mean())

    print(f"\n── 방법 A: 전체 선형 회귀 보정 ──────────────────────────────")
    print(f"  α (slope)    = {alpha_a:.4f}")
    print(f"  β (intercept)= {beta_a:.4f}  kN/m²")
    print(f"  R²           = {r_a**2:.4f}")
    print(f"  RMSE 보정 전 : {rmse_before:.4f} kN/m²")
    print(f"  RMSE 보정 후 : {rmse_after:.4f} kN/m²")

    # ── 방법 B: 기온 구간별 조건부 보정 ────────────────────────────────
    print(f"\n── 방법 B: 조건부 보정 (TA > {TA_WET_DRY_THRESH}°C 습설 / 건설 구분) ──")

    df_3h["L_corrected_B"] = float("nan")

    for label, cond in [("습설 (TA > -3°C)", df_pair["TA_raw"] > TA_WET_DRY_THRESH
                          if "TA_raw" in df_pair.columns else df_pair["TA"] > TA_WET_DRY_THRESH),
                         ("건설 (TA ≤ -3°C)", ~(df_pair["TA_raw"] > TA_WET_DRY_THRESH
                          if "TA_raw" in df_pair.columns else df_pair["TA"] > TA_WET_DRY_THRESH))]:
        sub = df_pair[cond]
        if len(sub) < 5:
            print(f"  {label}: 표본 부족 ({len(sub)}행), 전체 보정(A) 대체")
            continue
        sl, ic, r, _, _ = stats.linregress(sub["L_model"], sub["L_obs"])
        BC_PARAMS[label] = (sl, ic)
        print(f"  {label}: α={sl:.4f}  β={ic:.4f}  R²={r**2:.4f}  n={len(sub)}")

    # TA 컬럼 통일 (suffix 확인)
    ta_col = "TA_raw" if "TA_raw" in df_3h.columns else "TA"
    wet_mask = (df_3h["L_model"] > 0) & (df_3h[ta_col] > TA_WET_DRY_THRESH)
    dry_mask = (df_3h["L_model"] > 0) & (df_3h[ta_col] <= TA_WET_DRY_THRESH)

    if "습설 (TA > -3°C)" in BC_PARAMS:
        aw, bw = BC_PARAMS["습설 (TA > -3°C)"]
        df_3h.loc[wet_mask, "L_corrected_B"] = (
            aw * df_3h.loc[wet_mask, "L_model"] + bw
        ).clip(lower=0)
    if "건설 (TA ≤ -3°C)" in BC_PARAMS:
        ad, bd = BC_PARAMS["건설 (TA ≤ -3°C)"]
        df_3h.loc[dry_mask, "L_corrected_B"] = (
            ad * df_3h.loc[dry_mask, "L_model"] + bd
        ).clip(lower=0)

    # 미충족 구간은 방법 A로 대체
    need_A = (df_3h["L_model"] > 0) & df_3h["L_corrected_B"].isna()
    df_3h.loc[need_A, "L_corrected_B"] = df_3h.loc[need_A, "L_corrected_A"]

    # ── Bias 진단 요약 ───────────────────────────────────────────────────
    print(f"\n── Bias 진단 요약 (비교 가능 쌍 기준) ───────────────────────")
    bias_vals = df_pair["L_model"] - df_pair["L_obs"]
    print(f"  평균 Bias (L_model − L_실측): {bias_vals.mean():.4f} kN/m²")
    print(f"  {'Bias > 0 (모델 과대추정)' if bias_vals.mean() > 0 else 'Bias < 0 (모델 과소추정)'}")
    print(f"  → 손실항(융해/승화/유출)을 실제보다 {'적게' if bias_vals.mean() > 0 else '많이'} 계산")
    pos_pct = (bias_vals > 0).mean() * 100
    print(f"  Bias > 0 비율: {pos_pct:.1f}%")
else:
    print(f"\n  [경고] 비교 가능 쌍 부족 ({len(df_pair)}행) — 보정 생략")
    df_3h["L_corrected_A"] = df_3h["L_model"]
    df_3h["L_corrected_B"] = df_3h["L_model"]
    BC_PARAMS["all"] = (1.0, 0.0)

print("\n  STEP 5 완료!")


# =============================================================================
#  STEP 6. 결과 정리 및 CSV 저장
#
#  최종 출력 (3시간 간격):
#    L_현재 (kN/m²)  : L_obs (24개소, 실측 우선) or L_corrected_A (모델 보정)
#    M_melt_cum      : 누적 융해 손실량 (kg/m²)
#    M_subl_cum      : 누적 승화 손실량 (kg/m²)
#    M_runoff_cum    : 누적 유출 손실량 (kg/m²)
#    HS_comp_cum     : 누적 압밀침하량 (mm)
# =============================================================================

print("\n" + "=" * 65)
print("  STEP 6. 결과 정리 및 저장")
print("=" * 65)

# ── 최종 L_현재: 실측 우선, 결측 시 보정 모델값 ──────────────────────────
df_3h["L_final"] = df_3h["L_obs"].combine_first(df_3h["L_corrected_A"])

# ── 출력 컬럼 선정 ────────────────────────────────────────────────────────
ta_col = "TA_raw" if "TA_raw" in df_3h.columns else "TA"
ws_col = "WS_raw" if "WS_raw" in df_3h.columns else "WS"

out_cols = [
    "TM", "STN",
    "HS_board", "SWE_cum", "rho_for_board", # 실측 역산 기반
    "L_obs",                                # 경로 A 결과
    "HS_model", "rho_model", "SWE_model",  # 경로 B 상태 변수
    "L_model",                              # 경로 B 결과 (보정 전)
    "L_corrected_A", "L_corrected_B",      # 보정 결과
    "L_final",                              # 최종 현 적설하중
    "M_melt", "M_subl", "M_runoff", "M_refreeze", "dHS_comp",        # 시각별 손실항
    "M_melt_cum", "M_subl_cum", "M_runoff_cum", "M_refreeze_cum",  # 누적 손실 (kg/m²)
    "HS_comp_cum",                                                  # 누적 압밀침하 (mm)
    ta_col, ws_col,
]
out_cols_exist = [c for c in out_cols if c in df_3h.columns]

df_out = df_3h[out_cols_exist].copy()

out_csv = os.path.join(OUTPUT_DIR, "snow_loss_3h.csv")
df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"\n  [저장] {out_csv}")
print(f"  행수: {len(df_out):,}  /  열수: {len(df_out.columns)}")

# ── 지점별 손실량 요약 출력 ──────────────────────────────────────────────
print(f"\n── 지점별 최종 손실량 요약 (분석기간 누적) ─────────────────────")

stn_summary = df_out.groupby("STN").agg(
    L_obs_max       = ("L_obs",           "max"),
    L_model_max     = ("L_model",         "max"),
    M_melt_max      = ("M_melt_cum",      "last"),
    M_subl_max      = ("M_subl_cum",      "last"),
    M_runoff_max    = ("M_runoff_cum",    "last"),
    M_refreeze_max  = ("M_refreeze_cum",  "last"),
    HS_comp_max     = ("HS_comp_cum",     "last"),
).reset_index()
stn_summary["net_loss"] = (
    stn_summary["M_melt_max"] + stn_summary["M_subl_max"]
    + stn_summary["M_runoff_max"] - stn_summary["M_refreeze_max"]
).clip(lower=0)

print(f"  {'STN':>5}  {'L_obs':>8}  {'L_model':>9}  "
      f"{'M_melt':>8}  {'M_subl':>8}  {'M_runoff':>9}  "
      f"{'M_refz':>8}  {'ΔHS_comp':>9}  {'net_loss':>9}")
print(f"  {'':>5}  {'(kN/m²)':>8}  {'(kN/m²)':>9}  "
      f"{'(kg/m²)':>8}  {'(kg/m²)':>8}  {'(kg/m²)':>9}  "
      f"{'(kg/m²)':>8}  {'(mm)':>9}  {'(kg/m²)':>9}")
print("  " + "-" * 95)

for _, row in stn_summary.iterrows():
    print(f"  {int(row['STN']):>5}   {row['L_obs_max']:>8.4f}  "
          f"{row['L_model_max']:>9.4f}  "
          f"{row['M_melt_max']:>8.2f}  {row['M_subl_max']:>8.2f}  "
          f"{row['M_runoff_max']:>9.2f}  {row['M_refreeze_max']:>8.2f}  "
          f"{row['HS_comp_max']:>9.2f}  {row['net_loss']:>9.2f}")

print("\n  STEP 6 완료!")


# =============================================================================
#  STEP 7. 시각화
#  그림 1: 시계열 — L_obs vs L_model vs L_corrected (top3 지점)
#  그림 2: 손실 성분 시계열 — M_melt_cum / M_subl_cum / M_runoff_cum (top3)
#  그림 3: 공간 분포 — L_final + 손실량 버블 맵 (Basemap)
# =============================================================================

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
import numpy as np

matplotlib.rc("font", family="Malgun Gothic")
matplotlib.rc("axes", unicode_minus=False)

# ── 기존 Basemap dashes 호환 패치 (snow_load.py 동일) ────────────────────
import matplotlib.backend_bases as _mbb
from matplotlib.backend_bases import GraphicsContextBase as _GCB
if not hasattr(_mbb, "_snow_orig_set_dashes"):
    _mbb._snow_orig_set_dashes = _GCB.set_dashes

def _patched_set_dashes(self, dash_offset, dash_list):
    if dash_list is not None:
        dl = np.asarray(dash_list)
        if dl.size > 0 and not np.any(dl > 0):
            dash_list = None
    _mbb._snow_orig_set_dashes(self, dash_offset, dash_list)

_GCB.set_dashes = _patched_set_dashes
from mpl_toolkits.basemap import Basemap

print("\n" + "=" * 65)
print("  STEP 7. 시각화")
print("=" * 65)

# ── 지점 정보 로딩 ────────────────────────────────────────────────────────
st_info = pd.read_csv(STATIONS_CSV)
st_info["lat"] = pd.to_numeric(st_info["lat"], errors="coerce")
st_info["lon"] = pd.to_numeric(st_info["lon"], errors="coerce")
st_info = st_info.dropna(subset=["lat", "lon"])
st_info["STN"] = st_info["stn_id"].astype(int)
st_info = st_info[st_info["STN"].isin(BOARD_STNS)]
print(f"  지점 정보: {len(st_info)}개소")

# ── Top 3 지점 (L_obs 최대값 기준) ──────────────────────────────────────
top3 = (
    df_out.groupby("STN")["L_obs"].max()
    .dropna().sort_values(ascending=False)
    .head(3).index.tolist()
)
if not top3:
    top3 = (
        df_out.groupby("STN")["L_model"].max()
        .dropna().sort_values(ascending=False).head(3).index.tolist()
    )
print(f"  Top 3 지점 (L 최대 기준): {top3}")

COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
period_str = (f"{start_dt.strftime('%Y년 %m월 %d일')} ~ "
              f"{end_dt.strftime('%Y년 %m월 %d일')}")


# ─────────────────────────────────────────────────────────────────────────────
#  그림 1. L_obs vs L_model vs L_corrected_A 시계열 비교 (Top 3, 3패널)
# ─────────────────────────────────────────────────────────────────────────────

fig1, axes1 = plt.subplots(len(top3), 1, figsize=(13, 3 * len(top3)),
                            sharex=True, constrained_layout=True)
if len(top3) == 1:
    axes1 = [axes1]

for ax, stn in zip(axes1, top3):
    sub = df_out[df_out["STN"] == stn].sort_values("TM")
    sname = st_info.loc[st_info["STN"] == stn, "name"].values
    sname = sname[0] if len(sname) > 0 else str(stn)

    ax.plot(sub["TM"], sub["L_obs"], "k-o", ms=3, lw=1.8,
            label="L_실측 (경로 A)")
    ax.plot(sub["TM"], sub["L_model"], "b--s", ms=3, lw=1.4,
            alpha=0.75, label="L_model (경로 B, 보정 전)")
    ax.plot(sub["TM"], sub["L_corrected_A"], "r-^", ms=3, lw=1.4,
            alpha=0.85, label="L_보정 (선형회귀 보정)")

    # Bias 음영
    bias_s = sub["L_model"] - sub["L_obs"]
    ax.fill_between(sub["TM"], sub["L_obs"], sub["L_model"],
                    where=(sub["L_model"].notna() & sub["L_obs"].notna()),
                    alpha=0.12, color="blue", label="Bias 영역")

    ax.set_ylabel("적설하중 (kN/m²)", fontsize=9)
    ax.set_title(f"STN {stn}  {sname}", fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=8, ncol=2, loc="upper right", framealpha=0.85)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_ylim(bottom=0)

axes1[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
axes1[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H시"))
axes1[-1].set_xlabel("시각 (KST)", fontsize=10)
fig1.suptitle(f"현 적설하중 실측 vs 모델 vs 보정 비교  ·  {period_str}",
              fontsize=12, fontweight="bold")
fig1_path = os.path.join(FIG_DIR, "fig1_Lmodel_vs_Lobs.png")
fig1.savefig(fig1_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  [저장] {fig1_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  그림 2. 손실 성분 누적 시계열 (Top 3 지점, 6패널)
#  패널 1: 융해 누적   (M_melt_cum,     kg/m²)
#  패널 2: 승화 누적   (M_subl_cum,     kg/m²)
#  패널 3: 유출 누적   (M_runoff_cum,   kg/m²)
#  패널 4: 재동결 누적 (M_refreeze_cum, kg/m²)
#  패널 5: 순 손실 통합 (net_loss_cum = melt+subl+runoff−refreeze, kg/m²)
#  패널 6: 압밀침하 누적 (HS_comp_cum,  mm)
# ─────────────────────────────────────────────────────────────────────────────

# 순 손실 누적 컬럼 생성 (행별)
df_out["net_loss_cum"] = (
    df_out["M_melt_cum"] + df_out["M_subl_cum"]
    + df_out["M_runoff_cum"] - df_out["M_refreeze_cum"]
).clip(lower=0)

loss_panels = [
    ("(1) 융해 누적 (M_melt_cum)",           "M_melt_cum",     "kg/m²", "#d62728"),
    ("(2) 승화 누적 (M_subl_cum)",           "M_subl_cum",     "kg/m²", "#1f77b4"),
    ("(3) 유출 누적 (M_runoff_cum)",         "M_runoff_cum",   "kg/m²", "#2ca02c"),
    ("(4) 재동결 누적 (M_refreeze_cum)",     "M_refreeze_cum", "kg/m²", "#9467bd"),
    ("(5) 순 손실 통합 (M_net = melt+subl+runoff-refreeze)", "net_loss_cum", "kg/m²", "#8c564b"),
    ("(6) 압밀침하 누적 (HS_comp_cum)",      "HS_comp_cum",    "mm",    "#ff7f0e"),
]

fig2, axes2 = plt.subplots(6, 1, figsize=(13, 18), sharex=True,
                            constrained_layout=True)

for ax, (title, col, unit, _color) in zip(axes2, loss_panels):
    for i, stn in enumerate(top3):
        sub = df_out[df_out["STN"] == stn].sort_values("TM")
        sname = st_info.loc[st_info["STN"] == stn, "name"].values
        sname = sname[0] if len(sname) > 0 else str(stn)
        ax.plot(sub["TM"], sub[col], color=COLORS[i], lw=1.6,
                marker="o", ms=2.5, label=f"STN {stn} {sname}")
    ax.set_ylabel(f"누적량 ({unit})", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper left", framealpha=0.85)
    ax.grid(axis="y", ls="--", alpha=0.3)
    ax.set_ylim(bottom=0)

axes2[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
axes2[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H시"))
axes2[-1].set_xlabel("시각 (KST)", fontsize=10)
fig2.suptitle(f"손실 성분별 누적 시계열 (Top 3 지점)  ·  {period_str}",
              fontsize=12, fontweight="bold")
fig2_path = os.path.join(FIG_DIR, "fig2_loss_components.png")
fig2.savefig(fig2_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  [저장] {fig2_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  그림 3. 공간 분포 버블 맵 A — 1×3
#  (1열) 현 적설하중 L_final   (YlOrRd, kN/m²)
#  (2열) 순 손실 통합 ΔL_net  (viridis, kg/m²)
#  (3열) 압밀침하 누적         (copper,  mm)
#
#  그림 4. 공간 분포 버블 맵 B — 2×2
#  (1행,1열) 융해 누적 M_melt       (cool,   kg/m²)
#  (1행,2열) 승화 누적 M_subl       (plasma, kg/m²)
#  (2행,1열) 유출 누적 M_runoff     (Greens, kg/m²)
#  (2행,2열) 재동결 누적 M_refreeze (Blues,  kg/m²)
# ─────────────────────────────────────────────────────────────────────────────

gdf = gpd.read_file(SHAPEFILE)
if gdf.crs is None or gdf.crs.to_epsg() != 4326:
    gdf = gdf.to_crs(epsg=4326)

def draw_sido_boundary(gdf, m, ax, lw=0.7):
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        def _plot_ring(ring):
            lon = np.asarray(ring.coords.xy[0])
            lat = np.asarray(ring.coords.xy[1])
            x, y = m(lon, lat)
            ax.plot(x, y, color="black", linewidth=lw, zorder=4)
        if isinstance(geom, Polygon):
            _plot_ring(geom.exterior)
        elif isinstance(geom, MultiPolygon):
            for p in geom.geoms:
                _plot_ring(p.exterior)

# ── 지점별 최종 손실량 집계 ───────────────────────────────────────────────
sp_agg = df_out.groupby("STN").agg(
    L_final_max    = ("L_final",        "max"),
    M_melt_end     = ("M_melt_cum",     "last"),
    M_subl_end     = ("M_subl_cum",     "last"),
    M_runoff_end   = ("M_runoff_cum",   "last"),
    M_refreeze_end = ("M_refreeze_cum", "last"),   # 재동결 누적합
    HS_comp_end    = ("HS_comp_cum",    "last"),   # 압밀침하 누적 (mm)
).reset_index()

# 순 손실 통합: ΔL_net = M_melt + M_subl + M_runoff − M_refreeze (kg/m²)
sp_agg["net_loss_end"] = (
    sp_agg["M_melt_end"]
    + sp_agg["M_subl_end"]
    + sp_agg["M_runoff_end"]
    - sp_agg["M_refreeze_end"]
).clip(lower=0)

sp_agg = sp_agg.merge(st_info[["STN", "lat", "lon", "name"]], on="STN", how="inner")

MAP_CFG = dict(
    llcrnrlon=124.0, urcrnrlon=132.0,
    llcrnrlat=33.0,  urcrnrlat=39.001,
    resolution="h", projection="merc", lat_ts=36.0
)
LABEL_DX, LABEL_DY = 4000, 4000

def _draw_bubble_map(fig, ax, sp_agg, col, title, cmap_name, unit):
    """공통 버블 맵 드로잉 함수"""
    vals = sp_agg[col].dropna()
    vmax = vals.max() if len(vals) > 0 else 1.0
    vmax = max(vmax, 1e-6)
    norm = Normalize(vmin=0, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)

    m = Basemap(ax=ax, **MAP_CFG)
    m.drawmapboundary(fill_color="lightblue")
    m.fillcontinents(color="lightgray", lake_color="lightblue")
    m.drawcoastlines(linewidth=0.5, color="black")
    m.drawparallels(np.arange(34, 39, 2), labels=[1,0,0,0], fontsize=7, linewidth=0)
    m.drawmeridians(np.arange(126, 131, 2), labels=[0,0,0,1], fontsize=7, linewidth=0)
    draw_sido_boundary(gdf, m, ax, lw=0.6)

    if len(sp_agg) > 0:
        bx, by = m(sp_agg["lon"].values, sp_agg["lat"].values)
        sizes = np.clip(sp_agg[col].fillna(0) / vmax * 400 + 30, 30, 500)
        sc = ax.scatter(bx, by, c=sp_agg[col].fillna(0),
                        cmap=cmap, norm=norm, s=sizes,
                        alpha=0.88, edgecolors="dimgray",
                        linewidths=0.5, zorder=7)
        for _, row in sp_agg.iterrows():
            xx, yy = m(row["lon"], row["lat"])
            ax.text(xx + LABEL_DX, yy + LABEL_DY, str(row["name"]),
                    fontsize=5, zorder=8,
                    path_effects=[pe.withStroke(linewidth=0.7, foreground="white")])
        cbar = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.04)
        cbar.ax.tick_params(labelsize=7)
        cbar.ax.set_title(unit, fontsize=8, pad=4)

    ax.set_title(title, fontsize=9, fontweight="bold", pad=6)


# ── 그림 3: 1×3 (현 적설하중 / 순 손실 통합 / 압밀침하) ─────────────────
panels_fig3 = [
    ("(a) 현 적설하중 L_final 최대값", "L_final_max",  "YlOrRd", "kN/m²"),
    ("(b) 순 손실 통합 ΔL_net",        "net_loss_end", "viridis","kg/m²"),
    ("(c) 압밀침하 누적 ΔHS_comp",     "HS_comp_end",  "copper", "mm"),
]

fig3, axes3 = plt.subplots(1, 3, figsize=(24, 9), dpi=120)
for ax, (title, col, cmap_name, unit) in zip(axes3, panels_fig3):
    _draw_bubble_map(fig3, ax, sp_agg, col, title, cmap_name, unit)

fig3.suptitle(f"눈 무게 지도 — 현 적설하중·순 손실·압밀침하 공간 분포  ·  {period_str}",
              fontsize=12, fontweight="bold")
fig3.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.04, wspace=0.15)
fig3_path = os.path.join(FIG_DIR, "fig3_spatial_overview.png")
fig3.savefig(fig3_path, dpi=120, bbox_inches="tight")
plt.show()
print(f"  [저장] {fig3_path}")


# ── 그림 4: 2×2 (융해 / 승화 / 유출 / 재동결) ───────────────────────────
panels_fig4 = [
    ("(a) 융해 누적 M_melt",       "M_melt_end",     "cool",   "kg/m²"),
    ("(b) 승화 누적 M_subl",       "M_subl_end",     "plasma", "kg/m²"),
    ("(c) 유출 누적 M_runoff",     "M_runoff_end",   "Greens", "kg/m²"),
    ("(d) 재동결 누적 M_refreeze", "M_refreeze_end", "Blues",  "kg/m²"),
]

fig4, axes4 = plt.subplots(2, 2, figsize=(18, 14), dpi=120)
for ax, (title, col, cmap_name, unit) in zip(axes4.flatten(), panels_fig4):
    _draw_bubble_map(fig4, ax, sp_agg, col, title, cmap_name, unit)

fig4.suptitle(f"눈 무게 지도 — 손실 성분별 공간 분포  ·  {period_str}",
              fontsize=12, fontweight="bold")
fig4.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.04,
                     hspace=0.18, wspace=0.15)
fig4_path = os.path.join(FIG_DIR, "fig4_spatial_loss_components.png")
fig4.savefig(fig4_path, dpi=120, bbox_inches="tight")
plt.show()
print(f"  [저장] {fig4_path}")

print(f"\n  저장 위치: {FIG_DIR}")
print("\n  STEP 7 완료!")


# =============================================================================
#  최종 요약
# =============================================================================

print("\n" + "=" * 65)
print("  최종 요약")
print("=" * 65)
print(f"""
  ■ 대상: 24개소 적설판 관측소 ({START_DATE[:8]} ~ {END_DATE[:8]})
  ■ 신적설 밀도 적용: 일본 기준 {RHO_NEW_MIN}~{RHO_NEW_MAX} kg/m³
     (SNOWPACK 표준 신설 밀도 범위, 경로 B 물리모델 적용)
     경로 A(실측 역산)는 기존과 동일하게 {RHO_MIN}~{RHO_MAX} kg/m³ 사용

  ■ 경로 A (L_실측): 실측 역산 — ρ_eff × HS_board × g
     → L_model 검증 기준값, 24개소에서 최종 표출값 우선 사용

  ■ 경로 B (L_model): 간소화 SNOWPACK 물리모델 (1h 시간스텝)
     → 손실 성분 명시적 분리:
        M_melt     (융해)  : 에너지수지 (일사+감열+장파+지중전도)   [kg/m²]
        M_subl     (승화)  : 벌크 공기역학식 (풍속×비습차)          [kg/m²]
        M_runoff   (유출)  : 융해수 보유용량(SWE×5%) 초과분         [kg/m²]
        M_refreeze (재동결): 액체수 재동결 — 손실 감소 성분         [kg/m²]
        ΔHS_comp   (압밀)  : Anderson(1976) 점성 압축 모델          [mm]
                             ※ 질량 손실 없음 (단위 상이), 손실항과 별도 제공

  ■ 통계적 보정 적용
     방법 A: 전체 선형회귀 (α={BC_PARAMS.get('all', (1.0, 0.0))[0]:.4f},
             β={BC_PARAMS.get('all', (1.0, 0.0))[1]:.4f} kN/m²)
     방법 B: 기온 구간별 조건부 보정 (TA > -3°C / TA ≤ -3°C)

  ■ 산출물
     CSV : {out_csv}
     그림1: L_obs vs L_model vs L_보정 시계열 (Top 3 지점)
     그림2: 손실 성분별 누적 시계열 (6패널: 융해·승화·유출·재동결·순손실·압밀침하)
     그림3: 공간 분포 1×3 (현 적설하중 / 순 손실 통합 / 압밀침하)
     그림4: 공간 분포 2×2 (융해 / 승화 / 유출 / 재동결)

  ■ 향후 과제 (73개소 확장 시)
     - HS_laser ↔ HS_board 1차 센서 보정
     - 물리 파라미터 보정 (ρ_new식, 알베도, 압밀계수, 승화계수)
       지역군별(영동/영서/수도권) 재추정 (2~3 winter season 축적 후)
     - 공간 내삽 (IDW/크리깅 + DEM 고도 보정) → 격자 지도
""")
