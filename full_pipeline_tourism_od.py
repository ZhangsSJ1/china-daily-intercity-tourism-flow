#!/usr/bin/env python3
"""
中国城市间逐日旅游流数据集（2012-2021）构建代码
====================================================================
研究单元：中国大陆（不含港澳台）全部地级及以上城市，共 337 个
          （4 个直辖市 + 333 个地级单元：地级市、自治州、地区、盟；莱芜并入济南）
          城市维表.csv 中的港澳（行政区划代码前两位 >= 71）在读入时剔除，不参与任何步骤

输出：
  - 337 城市 x 3653 天的城市逐日旅游人数
  - 337 x 336 个 OD 对的逐日旅游流（万人次）

处理流程
  Step 0  旅游资源禀赋：2023 年全国 A 级景区点落入市级行政区面，
          得分 = 5*5A + 4*4A + 3*3A + 2*2A + 1*1A
  Step 1  年度旅游人数：ln(人数_it) = beta*ln(1+景区得分_i) + 省 x 年固定效应 + epsilon（OLS），
          补全缺失的城市-年份，Duan (1983) smearing 偏差修正；有官方数据的年份保留官方值
  Step 2  迁徙波动：高德迁徙城市逐日迁入强度的对数，对 年x月效应、春运逐日效应、日历波动变量回归，
          得到各城市日历波动形态 g_jt；2020-2021 年叠加疫情冲击（实测 - 无疫情基准）
  Step 3  城市逐日分配：LightGBM 以游记逐日出行计数为目标学习逐日权重（气候、日历、城市属性、季节形态），
          w_jt = 预测值_jt * exp(lambda * g_jt)，lambda 由游记计数的多项分布最大似然估计
          （城市自助法给出 95% 区间），再按年度总量归一化：
          daily_jt = annual_jy * w_jt / sum_t w_jt
  Step 4  OD 分配：LightGBM 推-拉-阻力模型（距离、目的地吸引力、出发地推力、气候、日历；1:5 负采样）
          预测 OD 相对强度，按目的地缩放到 Step 3 的逐日到达量

运行：输入数据放在项目文件夹的"研究数据"子文件夹中；本脚本放在项目文件夹或其任一子文件夹均可，
      结果输出到项目文件夹下的"旅游流结果_337城市"；所有路径均为相对路径
依赖：Python >= 3.9，pandas，numpy，scipy，statsmodels，lightgbm，openpyxl
"""
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from scipy.optimize import minimize_scalar
import lightgbm as lgb
from pathlib import Path
import time
import warnings
import gc

warnings.filterwarnings('ignore')

# ---------- 路径（相对路径，自动定位项目文件夹） ----------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = next(
    (d for d in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (d / "研究数据").is_dir()),
    SCRIPT_DIR
)
DATA_DIR = PROJECT_DIR / "研究数据" if (PROJECT_DIR / "研究数据").is_dir() else SCRIPT_DIR
OUTPUT_DIR = PROJECT_DIR / "旅游流结果_337城市"
OUTPUT_DIR.mkdir(exist_ok=True)

FILE_CITY_DIM     = DATA_DIR / "城市维表.csv"
FILE_TOURISM_RAW  = DATA_DIR / "国内旅游人数.xlsx"
SCENIC_DIR        = DATA_DIR / "全国A级景区数据2023矢量版"
FILE_SCENIC_POINTS= SCENIC_DIR / "2023年全国A级景区数据"
FILE_CITY_POLYGONS= SCENIC_DIR / "市"
FILE_EDGES        = DATA_DIR / "Edges_City_By_Departure_Date.csv"
FILE_CALENDAR     = DATA_DIR / "逐日日历_2012-2021.csv"
FILE_DISTANCE     = DATA_DIR / "city_distance_matrix_339.csv"
FILE_CITY_PANEL   = DATA_DIR / "中国城市数据面板数据（2000-2024年）.xlsx"
CLIMATE_DIR       = DATA_DIR
MIGRATION_DIR     = DATA_DIR

# ---------- 参数 ----------
YEARS = list(range(2012, 2022))
FLUCT_WINDOW = ("2018-06-01", "2019-12-31")
SKIP_PREDICT_IF_EXISTS = False

_missing = [p.name for p in [
    FILE_CITY_DIM, FILE_TOURISM_RAW, FILE_EDGES, FILE_CALENDAR, FILE_DISTANCE,
    FILE_CITY_PANEL, FILE_SCENIC_POINTS.with_suffix(".shp"),
    FILE_CITY_POLYGONS.with_suffix(".shp")
] if not p.exists()]
if _missing:
    raise FileNotFoundError(f"在 {DATA_DIR} 中缺少以下文件: {_missing}")

# ---------- 研究单元：中国大陆地级及以上城市（剔除港澳台，行政区划代码前两位 >= 71） ----------
_dim_all = pd.read_csv(FILE_CITY_DIM, encoding="utf-8-sig")
_dim_all["city_name"] = _dim_all["city_name"].str.strip()
CITY_DIM = _dim_all[_dim_all["city_code_ref"] // 10000 < 71].reset_index(drop=True)
CITY_NAMES = CITY_DIM["city_name"].tolist()
CITY_SET = set(CITY_NAMES)
N_CITIES = len(CITY_NAMES)

print("=" * 70)
print("中国城市间逐日旅游流数据集（2012-2021）构建")
print(f"数据目录: {DATA_DIR}")
print(f"年份范围: {YEARS[0]}-{YEARS[-1]}")
print(f"研究单元: {N_CITIES} 个城市（已剔除 {len(_dim_all) - N_CITIES} 个港澳台单元）")
print("=" * 70)


# ==================================================================
# STEP 0: A 级景区旅游资源禀赋
#   各市 1A-5A 景区数量（景区点落入市级行政区面即计入该市；
#   面外的点归入 0.2 度范围内最近的市）
#   旅游资源禀赋得分 = 5*5A + 4*4A + 3*3A + 2*2A + 1*1A
#   2023 年截面数据，在 2012-2021 各年取相同值
# ==================================================================
import struct

GRADE_SCORE = {"5A": 5, "4A": 4, "3A": 3, "2A": 2, "1A": 1}
SCENIC_COLS = ["n_5A", "n_4A", "n_3A", "n_12A", "scenic_score"]


def _read_dbf(path, encoding):
    with open(path, "rb") as f:
        h = f.read(32)
        n = struct.unpack("<I", h[4:8])[0]
        hl, rl = struct.unpack("<HH", h[8:12])
        fields = []
        while True:
            b = f.read(32)
            if b[0] == 0x0D:
                break
            fields.append((b[:11].split(b"\0")[0].decode(encoding, "replace"), b[16]))
        f.seek(hl)
        rows = []
        for _ in range(n):
            r = f.read(rl)
            pos, row = 1, {}
            for name, ln in fields:
                row[name] = r[pos:pos + ln].decode(encoding, "replace").strip()
                pos += ln
            rows.append(row)
    return pd.DataFrame(rows)


def _read_polygons(path):
    polys = []
    with open(path, "rb") as f:
        f.seek(100)
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            rec = f.read(struct.unpack(">i", hdr[4:8])[0] * 2)
            if struct.unpack("<i", rec[:4])[0] == 0:
                polys.append((None, []))
                continue
            bbox = struct.unpack("<4d", rec[4:36])
            nparts, npts = struct.unpack("<2i", rec[36:44])
            parts = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts]))
            xy = np.frombuffer(
                rec[44 + 4 * nparts:44 + 4 * nparts + 16 * npts], dtype="<f8"
            ).reshape(-1, 2)
            polys.append((bbox, [xy[s:e] for s, e in zip(parts, parts[1:] + [npts])]))
    return polys


def _points_in_polygon(px, py, rings):
    inside = np.zeros(len(px), bool)
    for r in rings:
        x1, y1, x2, y2 = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        for k in range(0, len(x1), 4000):
            a = slice(k, k + 4000)
            X1, Y1, X2, Y2 = x1[a][None], y1[a][None], x2[a][None], y2[a][None]
            cond = (Y1 > py[:, None]) != (Y2 > py[:, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = X1 + (py[:, None] - Y1) * (X2 - X1) / (Y2 - Y1)
            inside ^= ((cond & (px[:, None] < xint)).sum(axis=1) % 2).astype(bool)
    return inside


def build_scenic_table():
    """返回 DataFrame[city, year, n_5A, n_4A, n_3A, n_12A, scenic_score]（研究单元 x 10 年）。"""
    cache = OUTPUT_DIR / "city_scenic_A_2023.csv"
    dim0 = CITY_DIM[["city_name", "city_code_ref"]].copy()
    if not cache.exists():
        pts = _read_dbf(FILE_SCENIC_POINTS.with_suffix(".dbf"), "gbk")
        col = {c.lower(): c for c in pts.columns}
        pts["lng"] = pd.to_numeric(pts[col["lng_wgs84"]], errors="coerce")
        pts["lat"] = pd.to_numeric(pts[col["lat_wgs84"]], errors="coerce")
        pts["grade"] = pts["等级"].str.upper().str.strip()
        pts = pts[pts.grade.isin(GRADE_SCORE)
                  & pts.lng.between(70, 140)
                  & pts.lat.between(0, 60)].reset_index(drop=True)
        attr = _read_dbf(FILE_CITY_POLYGONS.with_suffix(".dbf"), "utf-8")
        attr["code"] = attr["市代码"].str[-6:].astype(int).replace({371200: 370100})  # 莱芜并入济南
        polys = _read_polygons(FILE_CITY_POLYGONS.with_suffix(".shp"))
        px, py = pts.lng.values, pts.lat.values
        owner = np.full(len(pts), -1)
        for k, (bbox, rings) in enumerate(polys):
            if bbox is None:
                continue
            cand = np.where((owner < 0) & (px >= bbox[0]) & (px <= bbox[2])
                            & (py >= bbox[1]) & (py <= bbox[3]))[0]
            if len(cand):
                owner[cand[_points_in_polygon(px[cand], py[cand], rings)]] = k
        miss = np.where(owner < 0)[0]
        if len(miss):
            verts = np.vstack([
                np.c_[r, np.full(len(r), k)]
                for k, (_, rings) in enumerate(polys) for r in rings
            ])
            for i in miss:
                d2 = (verts[:, 0] - px[i]) ** 2 + (verts[:, 1] - py[i]) ** 2
                if d2.min() <= 0.04:
                    owner[i] = int(verts[d2.argmin(), 2])
        pts["code"] = np.where(owner >= 0, attr.code.values[np.maximum(owner, 0)], -1)
        cnt = pts.pivot_table(index="code", columns="grade",
                              values="lng", aggfunc="size", fill_value=0)
        cnt = cnt.reindex(columns=list(GRADE_SCORE), fill_value=0)
        tab = dim0.merge(cnt, left_on="city_code_ref", right_index=True, how="left").fillna(0)
        tab["n_5A"], tab["n_4A"], tab["n_3A"] = tab["5A"], tab["4A"], tab["3A"]
        tab["n_12A"] = tab["2A"] + tab["1A"]
        tab["scenic_score"] = sum(tab[g] * s for g, s in GRADE_SCORE.items())
        tab = tab.rename(columns={"city_name": "city"})[["city"] + SCENIC_COLS]
        tab.to_csv(cache, index=False, encoding="utf-8-sig")
        n_out = int((pts["code"] < 0).sum())
        print(f"  A级景区: 有效景区点 {len(pts):,} 个，落入行政区面外 {len(miss)} 个"
              f"（其中未归入任何城市 {n_out} 个）；"
              f"无 A 级景区的城市 {tab.loc[tab.scenic_score == 0, 'city'].tolist()}")
    tab = pd.read_csv(cache, encoding="utf-8-sig")
    tab = tab[tab["city"].isin(CITY_SET)]
    out = tab.merge(pd.DataFrame({"year": YEARS}), how="cross")
    return out[["city", "year"] + SCENIC_COLS]


print("\n[Step0] A级景区旅游资源禀赋...")
scenic_cy = build_scenic_table()
print(f"  {scenic_cy.city.nunique()} 城市 x {len(YEARS)} 年；得分中位数 "
      f"{scenic_cy.scenic_score.median():.0f}，最高 "
      f"{scenic_cy.loc[scenic_cy.scenic_score.idxmax(), 'city']} "
      f"{scenic_cy.scenic_score.max():.0f}")


print("\n\n" + "-" * 70)
print("STEP 1: 年度旅游人数补全 (Log-linear OLS)")
print("-" * 70)
print("""
模型: ln(Tourist_it) = beta*ln(1 + A级景区得分_i) + delta_{province(i), t} + epsilon
  - delta_{province, year} 吸收省级年度共同变化
  - beta 刻画A级景区资源禀赋对旅游人数的边际贡献
    （得分 = 5*5A + 4*4A + 3*3A + 2*2A + 1*1A）
  - Duan (1983) smearing estimator 偏差修正
""")

t0 = time.time()
OUTLIER_THRESHOLD = np.log(10)


print("[Step1] 1/6 读取数据...")
dim = CITY_DIM[["city_name", "city_code_ref"]].copy()

tourism_wide = pd.read_excel(FILE_TOURISM_RAW, sheet_name="Sheet2")
tourism_wide["城市"] = tourism_wide["城市"].str.strip()
tourism_wide["省份"] = tourism_wide["省份"].str.strip()

year_cols = {f"{y}年": y for y in YEARS}
tourism_long = tourism_wide.melt(
    id_vars=["省份", "城市"],
    value_vars=list(year_cols.keys()),
    var_name="year_str",
    value_name="tourists_10k",
)
tourism_long["year"] = tourism_long["year_str"].map(year_cols)
tourism_long = tourism_long.dropna(subset=["year"])
tourism_long = tourism_long[["省份", "城市", "year", "tourists_10k"]].rename(
    columns={"城市": "city_name", "省份": "province"}
)

print(f"  城市维表: {len(dim)} 城市")
print(f"  旅游人数: {len(tourism_long)} 条")
print(f"  A级景区数据: {len(scenic_cy)} 条")


print("[Step1] 2/6 异常值清洗...")


def detect_extreme_outliers(group):
    vals = group["tourists_10k"].dropna()
    if len(vals) < 3:
        group["is_outlier"] = False
        return group
    log_median = np.log(vals).median()
    group["is_outlier"] = False
    mask = group["tourists_10k"].notna()
    log_all = np.log(group.loc[mask, "tourists_10k"])
    group.loc[mask, "is_outlier"] = np.abs(log_all - log_median) > OUTLIER_THRESHOLD
    return group


tourism_long = tourism_long.groupby("city_name", group_keys=False).apply(
    detect_extreme_outliers
)
n_outliers = tourism_long["is_outlier"].sum()
print(f"  剔除极端异常值: {n_outliers} 条")
tourism_long.loc[tourism_long["is_outlier"], "tourists_10k"] = np.nan


print("[Step1] 3/6 构建面板...")

province_map_step1 = dict(zip(dim["city_name"], (dim["city_code_ref"] // 10000).astype(str)))

panel_step1 = pd.MultiIndex.from_product(
    [dim["city_name"], YEARS], names=["city_name", "year"]
).to_frame(index=False)
panel_step1["province"] = panel_step1["city_name"].map(province_map_step1)

scenic_subset = scenic_cy[["city", "year", "scenic_score"]].rename(columns={"city": "city_name"})
panel_step1 = panel_step1.merge(scenic_subset, on=["city_name", "year"], how="left")
panel_step1 = panel_step1.merge(
    tourism_long[["city_name", "year", "tourists_10k"]],
    on=["city_name", "year"], how="left",
)

panel_step1["ln_scenic"] = np.log1p(panel_step1["scenic_score"])
panel_step1["ln_tourists"] = np.log(panel_step1["tourists_10k"])
panel_step1["has_obs"] = panel_step1["tourists_10k"].notna()
panel_step1["prov_year"] = panel_step1["province"] + "_" + panel_step1["year"].astype(str)

print(f"  面板: {len(panel_step1)} 行 | 有观测: {panel_step1['has_obs'].sum()} | "
      f"需预测: {(~panel_step1['has_obs']).sum()}")


print("[Step1] 4/6 Log-linear OLS...")

train_step1 = panel_step1[panel_step1["has_obs"]].copy()
train_prov_years = set(train_step1["prov_year"].unique())

model_step1 = smf.ols("ln_tourists ~ ln_scenic + C(prov_year)", data=train_step1).fit()

print(f"  R2 = {model_step1.rsquared:.4f} | Adj R2 = {model_step1.rsquared_adj:.4f} | "
      f"N = {model_step1.nobs:.0f}")
print(f"  A级景区得分弹性 beta = {model_step1.params['ln_scenic']:.4f} "
      f"(p = {model_step1.pvalues['ln_scenic']:.2e})")


print("[Step1] 5/6 预测缺失值...")

mask_known = panel_step1["prov_year"].isin(train_prov_years)
panel_step1.loc[mask_known, "ln_pred"] = model_step1.predict(panel_step1[mask_known])

unseen_mask = ~mask_known
n_unseen = unseen_mask.sum()
if n_unseen > 0:
    unseen_rows = panel_step1[unseen_mask].copy()
    print(f"  未见省 x 年组合: {n_unseen} 行")

    train_prov_year_map = train_step1.groupby("province")["year"].apply(set).to_dict()

    def find_nearest_prov_year(row):
        prov = row["province"]
        yr = row["year"]
        if prov not in train_prov_year_map:
            return None
        available = sorted(train_prov_year_map[prov])
        nearest = min(available, key=lambda y: abs(y - yr))
        return f"{prov}_{nearest}"

    unseen_rows["prov_year"] = unseen_rows.apply(find_nearest_prov_year, axis=1)

    no_proxy = unseen_rows["prov_year"].isna()
    if no_proxy.any():
        ref_prov_year = sorted(train_prov_years)[0]
        unseen_rows.loc[no_proxy, "prov_year"] = ref_prov_year

    panel_step1.loc[unseen_mask, "ln_pred"] = model_step1.predict(unseen_rows)

panel_step1["pred_10k"] = np.exp(panel_step1["ln_pred"])

smearing_factor = np.exp(model_step1.resid).mean()
panel_step1["pred_adj_10k"] = panel_step1["pred_10k"] * smearing_factor
print(f"  Smearing factor: {smearing_factor:.4f}")

panel_step1["tourists_final_10k"] = np.where(
    panel_step1["has_obs"], panel_step1["tourists_10k"], panel_step1["pred_adj_10k"]
)


print("[Step1] 6/6 评估与输出...")

both = panel_step1[panel_step1["has_obs"]].copy()
both["ratio"] = both["pred_adj_10k"] / both["tourists_10k"]
print(f"  中位 ratio: {both['ratio'].median():.3f}")
print(f"  ratio 在 [0.5, 2]: {((both['ratio'] >= 0.5) & (both['ratio'] <= 2)).mean() * 100:.1f}%")
print(f"  MAPE: {(both['ratio'] - 1).abs().mean() * 100:.1f}%")

output_step1 = panel_step1[[
    "city_name", "year", "province", "scenic_score",
    "tourists_10k", "pred_adj_10k", "tourists_final_10k", "has_obs"
]].copy()
print("  各年官方观测城市数 / 模型插补城市数: "
      + ", ".join(f"{y} {int(g.has_obs.sum())}/{int((~g.has_obs).sum())}"
                  for y, g in output_step1.groupby("year")))
print(f"  其中省 x 年组合无任何观测、借用最近年份效应的城市-年份: {int(n_unseen)} 个")
output_step1 = output_step1.rename(columns={
    "tourists_10k": "tourists_official_10k",
    "pred_adj_10k": "tourists_model_10k",
})
output_step1 = output_step1.sort_values(["city_name", "year"]).reset_index(drop=True)

step1_path = OUTPUT_DIR / "annual_tourism_panel.csv"
output_step1.to_csv(step1_path, index=False, encoding="utf-8-sig")
print(f"  输出: {step1_path}")
print(f"  {output_step1['city_name'].nunique()} 城市 x {len(YEARS)} 年 = {len(output_step1)} 行")

summary_path = OUTPUT_DIR / "ols_model_summary.txt"
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(str(model_step1.summary()))
    f.write(f"\n\nSmearing factor: {smearing_factor:.4f}")
    f.write(f"\nOutliers removed: {n_outliers}")

print(f"\n  Step 1 完成, 耗时 {time.time() - t0:.1f}s")

del train_step1, tourism_long, tourism_wide, both
gc.collect()


# ==================================================================
# STEP 2: 迁徙波动特征
#   ln 迁入_jt = 年x月效应_j + 春运逐日效应_j + sum 日历波动效应_jk * x_tk + epsilon
#   日历波动 x_t：星期几、调休工作日、各节假日休息日（春节除外）、
#                 假期首/末日、节前/节后 1-3、4-7 天
#   波动形态 g_jt = sum 日历波动效应_jk * x_tk，按日历应用到 2012-2021 全部日期
#   2020-2021 年再叠加疫情冲击：实测 ln 迁入 - 无疫情基准（同一回归的预测值）
#   Step 3 中：逐日分配正比于 LightGBM 预测 * exp(lambda * g_jt)，lambda 由游记逐日计数估计
# ==================================================================
FLUCT_HOLIDAY_GROUPS = {
    "h_newyear":   ["元旦"],
    "h_qingming":  ["清明节"],
    "h_labor":     ["劳动节"],
    "h_dragon":    ["端午节"],
    "h_midautumn": ["中秋节"],
    "h_national":  ["国庆节", "中秋节+国庆节", "国庆节+中秋节"],
    "h_other":     ["抗战胜利70周年纪念日"],
}


def fluct_design(c):
    """日历波动特征（不含季节、不含春节）。c: 以日期为索引的日历表。"""
    ds, hn, st = c["day_status"], c["holiday_name"].fillna(""), c["holiday_stage"]
    rest = ds.eq("节假日休息日")
    f = {f"wd{k}": c["weekday_num"].eq(k) for k in range(2, 8)}
    f["adj_workday"] = ds.eq("调休工作日")
    for k, v in FLUCT_HOLIDAY_GROUPS.items():
        f[k] = rest & hn.isin(v)
    f["hol_first"] = rest & st.eq("假期开始") & ~hn.eq("春节")
    f["hol_last"]  = rest & st.eq("假期结束") & ~hn.eq("春节")
    not_cny = c["cny_40d_window_proxy"].ne(1)
    for k, v in [("pre_1_3", "节前1-3天"), ("pre_4_7", "节前4-7天"),
                 ("post_1_3", "节后1-3天"), ("post_4_7", "节后4-7天")]:
        f[k] = st.eq(v) & not_cny
    return pd.DataFrame(f, index=c.index).astype(float)


def load_migration_inflow(city_names):
    """城市逐日迁入强度（高德迁徙，只用实际迁徙指数 realIdx），缓存到输出文件夹。
    只统计研究单元之间的迁徙：出发地或目的地为港澳台的记录不计入。"""
    cache = OUTPUT_DIR / "mig_city_inflow_daily.csv"
    if cache.exists():
        x = pd.read_csv(cache, index_col=0, encoding="utf-8-sig")
        x.index = pd.to_datetime(x.index)
        return x.reindex(columns=city_names).fillna(0.0)
    dim0 = CITY_DIM
    code2idx = {int(c): i for i, c in enumerate(dim0["city_code_ref"])}
    name_pos = {n: i for i, n in enumerate(city_names)}
    code2idx = {c: name_pos.get(str(dim0["city_name"].iloc[i]).strip())
                for c, i in code2idx.items()}
    code2idx = {c: i for c, i in code2idx.items() if i is not None}
    if 370100 in code2idx:
        code2idx[371200] = code2idx[370100]
    years = sorted(int(p.name) for p in MIGRATION_DIR.iterdir()
                   if p.is_dir() and p.name.isdigit() and len(p.name) == 4)
    if not years:
        raise FileNotFoundError(
            f"在 {MIGRATION_DIR} 下没有找到迁徙数据年份文件夹（如 2018/）"
        )
    mdates = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31")
    dpos = pd.Series(np.arange(len(mdates)), index=mdates)
    acc = np.zeros((len(mdates), len(city_names)))
    seen = np.zeros(len(mdates), bool)
    for y in years:
        files = sorted((MIGRATION_DIR / str(y)).glob("*.csv"))
        for f in files:
            try:
                o = code2idx.get(int(f.stem))
            except ValueError:
                continue
            if o is None:
                continue
            d = pd.read_csv(f, usecols=["date", "adcode", "realIdx"],
                            encoding="utf-8-sig").dropna(subset=["realIdx"])
            d["date"] = pd.to_datetime(d["date"])
            d["j"] = d["adcode"].astype(int).map(code2idx)
            d = d[d["j"].notna() & d["date"].isin(mdates)]
            d = d[d["j"] != o]
            t = dpos.reindex(d["date"]).values
            np.add.at(acc, (t, d["j"].astype(int).values), d["realIdx"].values)
            seen[np.unique(t)] = True
        print(f"  迁徙数据 {y}: {len(files)} 个出发城市文件")
    x = pd.DataFrame(acc[seen], index=mdates[seen], columns=city_names)
    x.to_csv(cache, encoding="utf-8-sig")
    return x


def build_fluctuation(city_names):
    """返回 DataFrame（2012-2021 每天 x 城市）：对数波动形态 g_jt。"""
    q = 1.0 / 3600.0
    calm = pd.read_csv(FILE_CALENDAR, encoding="utf-8-sig")
    calm["flow_date"] = pd.to_datetime(calm["flow_date"])
    calm = calm.set_index("flow_date")
    inflow = load_migration_inflow(city_names)
    Y = np.log(inflow.values + q)
    cm = calm.reindex(inflow.index)
    F = fluct_design(cm)
    ym = pd.get_dummies(cm.index.to_period("M").astype(str),
                        prefix="ym").astype(float).values
    moy = pd.get_dummies(cm["flow_month"].astype(int).astype(str),
                         prefix="m").astype(float).values
    cny = pd.get_dummies(cm["days_from_cny"].clip(-25, 26).astype(int).astype(str),
                         prefix="c").astype(float)
    cny = cny.drop(columns=["c_26"], errors="ignore").values
    w0, w1 = (pd.Timestamp(x) for x in FLUCT_WINDOW)
    win = (inflow.index >= w0) & (inflow.index <= w1)
    # (1) 日历波动效应：年x月效应 + 春运逐日效应 + 日历波动
    X1 = np.hstack([F.values, ym, cny])[win]
    b1 = np.linalg.solve(X1.T @ X1 + 1e-4 * np.eye(X1.shape[1]), X1.T @ Y[win])
    coef = b1[:F.shape[1]]
    # (2) 疫情冲击：无疫情基准 = 月份效应 + 春运逐日效应 + 日历波动（窗口期估计），
    #     2020-2021 实测减基准
    X2 = np.hstack([F.values, moy, cny])
    b2 = np.linalg.solve(X2[win].T @ X2[win] + 1e-4 * np.eye(X2.shape[1]),
                         X2[win].T @ Y[win])
    covid = inflow.index >= pd.Timestamp("2020-01-01")
    S = pd.DataFrame(0.0, index=inflow.index, columns=city_names)
    if covid.any():
        S.loc[covid] = np.clip(Y[covid] - X2[covid] @ b2, -5, 2)
    all_dates = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31")
    G = pd.DataFrame(fluct_design(calm.reindex(all_dates)).values @ coef,
                     index=all_dates, columns=city_names)
    G = G.add(S.reindex(all_dates).fillna(0.0), fill_value=0.0)
    eff = pd.DataFrame(coef, index=F.columns, columns=city_names).median(axis=1)
    print("  日历波动效应（全国城市中位数，ln 迁入）: "
          + ", ".join(f"{k} {v:+.2f}" for k, v in eff.items()))
    if covid.any():
        print(f"  疫情冲击（全国城市平均）: 2020-02 "
              f"{S.loc['2020-02'].mean().mean():+.2f}，"
              f"2021 全年 {S.loc['2021'].mean().mean():+.2f}")
    return G


print("\n[Step2] 迁徙波动特征...")
fluct_log = build_fluctuation(CITY_NAMES)
print(f"  波动形态: {fluct_log.shape[0]} 天 x {fluct_log.shape[1]} 城市")


print("\n\n" + "-" * 70)
print("STEP 3: 逐日旅游人数分配 (LightGBM + 环境/日历/城市特征)")
print("-" * 70)
print("""
模型: LightGBM 梯度提升决策树
      目标: 城市级逐日旅游出行量 (ln(1+y))
      特征: 气候 + 日历结构 + 城市属性(A级景区 + 社会经济)
            + 城市月度季节形态(仅训练集城市)
      缺失: 气候按城市-月气候态填补, 其余保留 NaN 交 LightGBM 原生处理
      约束: daily(i,d) = annual(i,y) * w(i,d) / sum_d w(i,d')
      w(i,d) = pred(i,d) * exp(lambda * 迁徙波动(i,d))，lambda 由游记逐日计数估计
""")

t1 = time.time()


print("[Step3] PART 1: 加载基础数据...")

panel_s3 = pd.read_csv(step1_path)
panel_cities = sorted(panel_s3["city_name"].unique())
province_map = panel_s3.groupby("city_name")["province"].first().to_dict()
print(f"  年度面板: {len(panel_cities)} 城市")

edges = pd.read_csv(FILE_EDGES,
                    usecols=["Flow_Date", "Source_City_ZH", "Target_City_ZH", "Trip_Count"])
edges['date'] = pd.to_datetime(edges['Flow_Date'])
edges = edges[(edges.date.dt.year >= 2012) & (edges.date.dt.year <= 2021)]
_n_edges = len(edges)
edges = edges[edges['Source_City_ZH'].isin(CITY_SET)
              & edges['Target_City_ZH'].isin(CITY_SET)]
print(f"  游记出行记录: {len(edges):,} 条"
      f"（剔除出发地或目的地不在研究单元内的 {_n_edges - len(edges):,} 条）")

city_daily_trips = (edges.groupby(['Target_City_ZH', 'date'])['Trip_Count']
                    .sum().reset_index())
city_daily_trips.columns = ['city_name', 'date', 'trips']
city_daily_trips['year'] = city_daily_trips['date'].dt.year
print(f"  城市日度训练样本: {len(city_daily_trips):,} 条, "
      f"{city_daily_trips.city_name.nunique()} 城市")

all_train_cities = city_daily_trips['city_name'].unique().copy()
np.random.seed(42)
np.random.shuffle(all_train_cities)
n_train_cities = int(len(all_train_cities) * 0.8)
train_city_set = set(all_train_cities[:n_train_cities])
val_city_set = set(all_train_cities[n_train_cities:])
print(f"  城市划分: 训练 {len(train_city_set)} 城市 / 验证 {len(val_city_set)} 城市")


print("  计算城市月度季节形态 (仅训练集城市)...")
edges_seasonal = edges[edges['Target_City_ZH'].isin(train_city_set)].copy()
edges_seasonal['month'] = edges_seasonal['date'].dt.month

city_month_agg = (edges_seasonal.groupby(['Target_City_ZH', 'month'])['Trip_Count']
                  .sum().reset_index())
city_month_agg.columns = ['city_name', 'month', 'month_trips']

city_total_diary = city_month_agg.groupby('city_name')['month_trips'].sum().reset_index()
city_total_diary.columns = ['city_name', 'total_trips']
city_month_agg = city_month_agg.merge(city_total_diary, on='city_name')
city_month_agg['month_ratio'] = (city_month_agg['month_trips']
                                 / city_month_agg['total_trips'])

seasonal_wide = city_month_agg.pivot(index='city_name', columns='month',
                                     values='month_ratio').fillna(0)
seasonal_wide.columns = [f'seasonal_m{int(m):02d}' for m in seasonal_wide.columns]
seasonal_wide = seasonal_wide.reset_index()

all_cities = list(province_map.keys())
seasonal_wide = (pd.DataFrame({'city_name': all_cities})
                 .merge(seasonal_wide, on='city_name', how='left'))
seasonal_cols_12 = [f'seasonal_m{m:02d}' for m in range(1, 13)]
for col in seasonal_cols_12:
    if col not in seasonal_wide.columns:
        seasonal_wide[col] = np.nan

city_total_map = city_total_diary.set_index('city_name')['total_trips'].to_dict()
fallback_cities_set = set(c for c in all_cities
                          if c not in train_city_set
                          or city_total_map.get(c, 0) < 30)
n_val_fallback = len(fallback_cities_set & val_city_set)

seasonal_wide['province'] = seasonal_wide['city_name'].map(province_map)

donor_mask = ~seasonal_wide['city_name'].isin(fallback_cities_set)
prov_seasonal_mean = (seasonal_wide[donor_mask]
                      .groupby('province')[seasonal_cols_12].mean())
natl_seasonal_mean = seasonal_wide.loc[donor_mask, seasonal_cols_12].mean()

for idx in seasonal_wide.index:
    if seasonal_wide.loc[idx, 'city_name'] in fallback_cities_set:
        prov = seasonal_wide.loc[idx, 'province']
        if prov in prov_seasonal_mean.index:
            seasonal_wide.loc[idx, seasonal_cols_12] = prov_seasonal_mean.loc[prov].values
        else:
            seasonal_wide.loc[idx, seasonal_cols_12] = natl_seasonal_mean.values

seasonal_wide[seasonal_cols_12] = seasonal_wide[seasonal_cols_12].fillna(natl_seasonal_mean)

seasonal_wide.drop(columns=['seasonal_m01', 'province'], inplace=True)
seasonal_cols_s3 = [c for c in seasonal_wide.columns if c.startswith('seasonal_m')]
print(f"  城市季节形态: {seasonal_wide.city_name.nunique()} 城市, "
      f"{len(seasonal_cols_s3)} 维特征, "
      f"回退城市 {len(fallback_cities_set)} 个 (其中验证集城市 {n_val_fallback} 个)")
del edges_seasonal, city_month_agg, city_total_diary

cal = pd.read_csv(FILE_CALENDAR)
cal["flow_date"] = pd.to_datetime(cal["flow_date"])
cal_features_s3 = [
    'weekday_num', 'flow_month', 'is_weekend', 'is_adjusted_workday',
    'is_official_holiday_period', 'holiday_length', 'holiday_day_index',
    'is_golden_week', 'rest_streak_length', 'rest_streak_position',
    'preholiday_1d', 'preholiday_3d', 'postholiday_1d', 'postholiday_3d',
    'days_to_next_holiday_start'
]
for col in cal_features_s3:
    if col in cal.columns:
        cal[col] = cal[col].fillna(0)
print(f"  日历: {len(cal)} 天")

climate_frames_s3 = []
for year in YEARS:
    fpath = CLIMATE_DIR / f"城市逐日气候_{year}.csv"
    if fpath.exists():
        clim = pd.read_csv(fpath)
        clim['flow_date'] = pd.to_datetime(clim['flow_date'])
        climate_frames_s3.append(clim[['flow_date', 'city_name', 'tmean_c',
                                       'precip_mm']])
climate_all_s3 = pd.concat(climate_frames_s3, ignore_index=True)
print(f"  气候数据: {len(climate_all_s3):,} 条")

_clim_tmp = climate_all_s3[['city_name', 'flow_date', 'tmean_c', 'precip_mm']].copy()
_clim_tmp['month'] = _clim_tmp['flow_date'].dt.month
climate_norm = (_clim_tmp.groupby(['city_name', 'month'])[['tmean_c', 'precip_mm']]
                .mean().reset_index()
                .rename(columns={'tmean_c': 'tmean_clim',
                                 'precip_mm': 'precip_clim'}))
print(f"  气候态表: {climate_norm.city_name.nunique()} 城市 x 12 月 "
      f"({len(climate_norm)} 条)")
del _clim_tmp

scenic_s3 = scenic_cy.copy()
scenic_cols_s3 = SCENIC_COLS
print(f"  A级景区数据: {scenic_s3.shape[0]} 条")

city_panel_s3 = pd.read_excel(FILE_CITY_PANEL, sheet_name='线性插值')
panel_features_raw_s3 = {
    '地区生产总值(万元)': 'gdp',
    '第三产业增加值(万元)': 'tertiary_industry',
    '户籍人口(万人)': 'huji_pop',
    '人均地区生产总值(元)': 'gdp_per_capita'
}
panel_cols_keep_s3 = ['年份', '城市'] + list(panel_features_raw_s3.keys())
city_panel_s3 = city_panel_s3[[c for c in panel_cols_keep_s3
                               if c in city_panel_s3.columns]].copy()
city_panel_s3.rename(columns={'年份': 'year', '城市': 'city_name'}, inplace=True)
city_panel_s3.rename(columns=panel_features_raw_s3, inplace=True)
panel_feats_s3 = list(panel_features_raw_s3.values())

city_panel_s3['province'] = city_panel_s3['city_name'].map(province_map)
prov_means_s3 = city_panel_s3.groupby(['year', 'province'])[panel_feats_s3].transform('mean')
for col in panel_feats_s3:
    city_panel_s3[col] = city_panel_s3[col].fillna(prov_means_s3[col])
print(f"  城市面板: {city_panel_s3.city_name.nunique()} 城市")


print("\n[Step3] PART 2: 特征工程...")

cal_features_zero_fill = [
    'is_weekend', 'is_adjusted_workday', 'is_official_holiday_period',
    'holiday_length', 'holiday_day_index', 'is_golden_week',
    'rest_streak_length', 'rest_streak_position',
    'preholiday_1d', 'preholiday_3d', 'postholiday_1d', 'postholiday_3d',
    'days_to_next_holiday',
]


def build_features_s3(df, climate_all_s3, cal, scenic_s3, city_panel_s3, seasonal_wide):

    feats = pd.DataFrame(index=df.index)
    df_year = df['year'] if 'year' in df.columns else df['date'].dt.year

    clim_merge = df[['city_name', 'date']].merge(
        climate_all_s3.rename(columns={'flow_date': 'date'}),
        on=['city_name', 'date'], how='left')
    clim_merge['month'] = clim_merge['date'].dt.month
    clim_merge = clim_merge.merge(climate_norm, on=['city_name', 'month'], how='left')
    feats['tmean_c'] = clim_merge['tmean_c'].fillna(clim_merge['tmean_clim']).values
    feats['precip_mm'] = clim_merge['precip_mm'].fillna(clim_merge['precip_clim']).values

    cal_merge = df[['date']].merge(
        cal.rename(columns={'flow_date': 'date'}),
        on='date', how='left')
    feats['day_of_week'] = cal_merge['weekday_num'].values
    feats['month'] = cal_merge['flow_month'].values
    feats['is_weekend'] = cal_merge['is_weekend'].values
    feats['is_adjusted_workday'] = cal_merge['is_adjusted_workday'].values
    feats['is_official_holiday_period'] = cal_merge['is_official_holiday_period'].values
    feats['holiday_length'] = cal_merge['holiday_length'].values
    feats['holiday_day_index'] = cal_merge['holiday_day_index'].values
    feats['is_golden_week'] = cal_merge['is_golden_week'].values
    feats['rest_streak_length'] = cal_merge['rest_streak_length'].values
    feats['rest_streak_position'] = cal_merge['rest_streak_position'].values
    feats['preholiday_1d'] = cal_merge['preholiday_1d'].values
    feats['preholiday_3d'] = cal_merge['preholiday_3d'].values
    feats['postholiday_1d'] = cal_merge['postholiday_1d'].values
    feats['postholiday_3d'] = cal_merge['postholiday_3d'].values
    feats['days_to_next_holiday'] = cal_merge['days_to_next_holiday_start'].values

    scenic_merge = df[['city_name']].copy()
    scenic_merge['year'] = df_year.values
    scenic_merge = scenic_merge.merge(
        scenic_s3.rename(columns={'city': 'city_name'}),
        on=['city_name', 'year'], how='left')
    for col in scenic_cols_s3:
        feats[col] = scenic_merge[col].values if col in scenic_merge.columns else np.nan

    panel_merge = df[['city_name']].copy()
    panel_merge['year'] = df_year.values
    panel_merge = panel_merge.merge(
        city_panel_s3[['city_name', 'year'] + panel_feats_s3],
        on=['city_name', 'year'], how='left')
    for col in panel_feats_s3:
        feats[col] = panel_merge[col].values if col in panel_merge.columns else np.nan

    season_merge = df[['city_name']].merge(
        seasonal_wide, on='city_name', how='left')
    for col in seasonal_cols_s3:
        feats[col] = season_merge[col].values if col in season_merge.columns else np.nan

    feats[cal_features_zero_fill] = feats[cal_features_zero_fill].fillna(0)
    return feats


print("  构建训练集特征...")
city_daily_trips = city_daily_trips.merge(
    cal[['flow_date', 'flow_month']].rename(columns={'flow_date': 'date'}),
    on='date', how='left')

train_features_s3 = build_features_s3(city_daily_trips, climate_all_s3,
                                      cal, scenic_s3, city_panel_s3, seasonal_wide)
feature_cols_s3 = list(train_features_s3.columns)
print(f"  特征维度: {len(feature_cols_s3)}")
print(f"  特征列表: {feature_cols_s3}")


print("\n[Step3] PART 3: 训练LightGBM模型...")

X_s3 = train_features_s3.values.astype(np.float32)
y_s3 = city_daily_trips['trips'].values.astype(np.float32)
y_s3_log = np.log1p(y_s3)

train_mask_s3 = city_daily_trips['city_name'].isin(train_city_set)
val_mask_s3 = ~train_mask_s3

X_train_s3 = X_s3[train_mask_s3.values]
X_val_s3 = X_s3[val_mask_s3.values]
y_train_s3 = y_s3_log[train_mask_s3.values]
y_val_s3 = y_s3_log[val_mask_s3.values]
print(f"  训练集: {len(X_train_s3):,} 条 ({n_train_cities} 城市)")
print(f"  验证集: {len(X_val_s3):,} 条 ({len(all_train_cities) - n_train_cities} 城市)")

params_s3 = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 63,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_child_samples': 30,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'verbose': -1,
    'n_jobs': -1
}

dtrain_s3 = lgb.Dataset(X_train_s3, label=y_train_s3, feature_name=feature_cols_s3)
dval_s3 = lgb.Dataset(X_val_s3, label=y_val_s3, feature_name=feature_cols_s3,
                      reference=dtrain_s3)

lgb_model_s3 = lgb.train(
    params_s3, dtrain_s3,
    num_boost_round=2000,
    valid_sets=[dtrain_s3, dval_s3],
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(200)
    ]
)

print(f"\n  最佳迭代: {lgb_model_s3.best_iteration}")
print(f"  验证 RMSE: {lgb_model_s3.best_score['valid_1']['rmse']:.4f}")

step3_metrics = {
    'best_iteration': lgb_model_s3.best_iteration,
    'max_rounds': 2000,
    'train_rmse': lgb_model_s3.best_score['training']['rmse'],
    'val_rmse': lgb_model_s3.best_score['valid_1']['rmse'],
    'n_train': len(X_train_s3),
    'n_val': len(X_val_s3),
    'n_features': len(feature_cols_s3),
    'note': 'RMSE on log1p-transformed target'
}
pd.DataFrame([step3_metrics]).to_csv(
    OUTPUT_DIR / "step3_model_metrics.csv", index=False, encoding='utf-8-sig')

importance_s3 = pd.DataFrame({
    'feature': feature_cols_s3,
    'importance': lgb_model_s3.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)
print("  Top-10 特征重要性 (gain):")
for _, row in importance_s3.head(10).iterrows():
    print(f"    {row['feature']:<25s} {row['importance']:.0f}")
importance_s3.to_csv(OUTPUT_DIR / "step3_feature_importance.csv",
                     index=False, encoding='utf-8-sig')


print("\n[Step3] PART 4: 全量预测并约束归一化...")

results_s3 = []
pred_store = {}

# 第一遍：LightGBM 逐日预测
for year in YEARS:
    cal_year = cal[cal["flow_year"] == year].copy()
    dates_year = cal_year["flow_date"].values
    n_days = len(dates_year)

    panel_year = panel_s3[panel_s3["year"] == year][["city_name", "tourists_final_10k"]].copy()
    panel_year = panel_year[panel_year["tourists_final_10k"].notna()
                            & (panel_year["tourists_final_10k"] > 0)]
    year_cities = panel_year["city_name"].tolist()

    if len(year_cities) == 0:
        continue

    pred_df = pd.DataFrame({
        'city_name': np.repeat(year_cities, n_days),
        'date': np.tile(dates_year, len(year_cities)),
    })
    pred_df['year'] = year

    pred_feats = build_features_s3(pred_df, climate_all_s3, cal,
                                   scenic_s3, city_panel_s3, seasonal_wide)
    X_pred = pred_feats.values.astype(np.float32)

    y_pred_log = lgb_model_s3.predict(X_pred, num_iteration=lgb_model_s3.best_iteration)
    y_pred = np.maximum(np.expm1(y_pred_log), 0.0)

    annual_totals = (panel_year.set_index('city_name')['tourists_final_10k']
                     .reindex(year_cities).to_numpy(dtype=np.float64))
    pred_store[year] = (year_cities, dates_year,
                        y_pred.reshape(len(year_cities), n_days), annual_totals)
    del pred_df, pred_feats, X_pred, y_pred_log, y_pred
    gc.collect()

# 迁徙波动强度 lambda：用游记城市逐日计数做最大似然估计（每个城市-年内的多项分布）
blog = city_daily_trips.pivot_table(index='date', columns='city_name',
                                    values='trips', aggfunc='sum')
G_y, N_y, P_y = [], [], []
for year, (yc, dts, pm, _) in pred_store.items():
    idx = pd.DatetimeIndex(dts)
    G_y.append(fluct_log.reindex(index=idx, columns=yc).fillna(0.0).to_numpy().T)
    N_y.append(blog.reindex(index=idx, columns=yc).fillna(0.0).to_numpy().T)
    P_y.append(np.log(np.maximum(pm, 1e-12)))


def loglik(lam_val, w=None):
    ll = 0.0
    for G, N, LP in zip(G_y, N_y, P_y):
        if w is not None:
            N = N * w[:len(N), None]
        U = LP + lam_val * G
        U = U - U.max(axis=1, keepdims=True)
        logp = U - np.log(np.exp(U).sum(axis=1, keepdims=True))
        ll += float((N * logp).sum())
    return ll


def fit_lambda(w=None):
    return minimize_scalar(lambda l: -loglik(l, w), bounds=(0.0, 3.0),
                           method="bounded").x


lam_hat = fit_lambda()
rng = np.random.default_rng(42)
n_max = max(len(g) for g in G_y)
boots = []
for _ in range(30):
    boots.append(fit_lambda(np.bincount(rng.integers(0, n_max, n_max),
                                        minlength=n_max).astype(float)))
lo, hi = np.percentile(boots, [2.5, 97.5])
gain = loglik(lam_hat) - loglik(0.0)
print(f"  迁徙波动强度 lambda = {lam_hat:.3f}"
      f"（城市自助法 95% 区间 {lo:.3f}-{hi:.3f}）；"
      f"相对 lambda=0 对数似然提高 {gain:.1f}")
lam = lam_hat
with open(OUTPUT_DIR / "migration_fluctuation_lambda.txt", "w", encoding="utf-8") as f:
    f.write(f"lambda_hat={lam_hat}\nci95=({lo},{hi})\n"
            f"loglik_gain_vs_0={gain}\nlambda_used={lam}\n")

# 第二遍：叠加迁徙波动并约束到年度总量
for year, (year_cities, dates_year, pred_mat, annual_totals) in pred_store.items():
    n_cities_year, n_days = pred_mat.shape
    if lam > 0:
        G = fluct_log.reindex(index=pd.DatetimeIndex(dates_year),
                              columns=year_cities).fillna(0.0).to_numpy().T
        pred_mat = pred_mat * np.exp(lam * (G - G.mean(axis=1, keepdims=True)))
    row_sums = pred_mat.sum(axis=1)

    ok = row_sums > 0
    ratio = np.zeros(n_cities_year, dtype=np.float64)
    ratio[ok] = annual_totals[ok] / row_sums[ok]

    scaled = np.where(ok[:, None],
                      pred_mat * ratio[:, None],
                      (annual_totals / n_days)[:, None])

    results_s3.append(pd.DataFrame({
        'city_name': np.repeat(np.asarray(year_cities, dtype=object), n_days),
        'date': np.tile(dates_year, n_cities_year),
        'tourists_10k': scaled.ravel(),
    }))
    nat = scaled.sum(axis=0)
    print(f"    {year}: {n_cities_year} 城市 x {n_days} 天；"
          f"全国逐日总量 变异系数 {nat.std() / nat.mean():.3f}")
    gc.collect()
del pred_store


print("\n[Step3] PART 5: 合并输出")

daily_panel = pd.concat(results_s3, ignore_index=True)
daily_panel["date"] = pd.to_datetime(daily_panel["date"])
daily_panel["year"] = daily_panel["date"].dt.year
daily_panel["month"] = daily_panel["date"].dt.month
daily_panel["day"] = daily_panel["date"].dt.day

cal_merge_s3 = cal[["flow_date", "day_status", "holiday_name",
                    "is_golden_week", "rest_streak_length",
                    "rest_streak_position"]].rename(columns={"flow_date": "date"})
daily_panel = daily_panel.merge(cal_merge_s3, on="date", how="left")
daily_panel["province"] = daily_panel["city_name"].map(province_map)

daily_panel = daily_panel[[
    "city_name", "province", "date", "year", "month", "day",
    "tourists_10k", "day_status", "holiday_name",
    "is_golden_week", "rest_streak_length", "rest_streak_position"
]].sort_values(["city_name", "date"]).reset_index(drop=True)

print(f"  最终面板: {len(daily_panel):,} 行")
print(f"  城市数: {daily_panel.city_name.nunique()}")

agg = daily_panel.groupby(["city_name", "year"])["tourists_10k"].sum().reset_index()
agg = agg.merge(panel_s3[["city_name", "year", "tourists_final_10k"]],
                on=["city_name", "year"], how="left")
agg["ratio"] = agg["tourists_10k"] / agg["tourists_final_10k"]
print(f"  年度一致性 ratio: mean={agg.ratio.mean():.6f}, "
      f"min={agg.ratio.min():.6f}, max={agg.ratio.max():.6f}")

step3_path = OUTPUT_DIR / "daily_tourism_panel.csv"
daily_panel.to_csv(step3_path, index=False, encoding="utf-8-sig")
print(f"  输出: {step3_path}")
print(f"  Step 3 完成, 耗时 {time.time() - t1:.1f}s")

del results_s3, city_daily_trips, climate_all_s3, climate_frames_s3
del train_features_s3, X_s3, y_s3, y_s3_log, edges
del scenic_s3, city_panel_s3, daily_panel
gc.collect()


print("\n\n" + "-" * 70)
print("STEP 4: OD 流预测 (LightGBM + 推-拉-阻力特征体系)")
print("-" * 70)
print("""
特征体系 (5 组, 29 特征):
  [1] 空间阻力: distance_km
  [2] 目的地拉力: A级景区 + 经济 + 年度游客 + 气候(tmean, precip)
  [3] 出发地推力: 人口 + 消费力 + 气候(tmean, precip_heavy)
  [4] 时间调节: 月份 + 星期 + 日历特征
  [5] 气候交互: temp_diff
""")

t2 = time.time()


print("[Step4] 1/8 加载基础数据...")

dist_df = pd.read_csv(FILE_DISTANCE, index_col=0)
dist_df.index = dist_df.index.str.strip()
dist_df.columns = dist_df.columns.str.strip()
_lost = [c for c in CITY_NAMES if c not in dist_df.index or c not in dist_df.columns]
if _lost:
    raise RuntimeError(f"距离矩阵缺少研究单元: {_lost}")
dist_df = dist_df.loc[CITY_NAMES, CITY_NAMES]
cities_list = list(dist_df.index)
city_to_idx = {c: i for i, c in enumerate(cities_list)}
dist_matrix = dist_df.values
print(f"  距离矩阵: {dist_matrix.shape}")

scenic_df = scenic_cy.copy()
DEST_SCENIC_COLS = ['n_5A', 'n_4A', 'n_3A', 'scenic_score']
print(f"  A级景区数据: {scenic_df.shape[0]} 条")

calendar_df = pd.read_csv(FILE_CALENDAR)
calendar_df['flow_date'] = pd.to_datetime(calendar_df['flow_date'])
cal_features_s4 = ['is_weekend', 'is_adjusted_workday',
                   'is_official_holiday_period', 'holiday_length', 'holiday_day_index',
                   'is_golden_week', 'rest_streak_length',
                   'rest_streak_position',
                   'preholiday_1d', 'preholiday_3d', 'postholiday_1d', 'postholiday_3d']
for col in cal_features_s4:
    if col in calendar_df.columns:
        calendar_df[col] = calendar_df[col].fillna(0)
print(f"  日历: {len(calendar_df)} 天")

annual_df = pd.read_csv(step1_path)
print(f"  年度面板: {annual_df.shape}")

print("  加载城市面板数据...")
city_panel = pd.read_excel(FILE_CITY_PANEL, sheet_name='线性插值')
panel_features_raw = {
    '地区生产总值(万元)': 'gdp',
    '第三产业增加值(万元)': 'tertiary_industry',
    '户籍人口(万人)': 'huji_pop',
    '人均地区生产总值(元)': 'gdp_per_capita'
}
panel_cols_keep = ['年份', '省份', '城市'] + list(panel_features_raw.keys())
city_panel = city_panel[[c for c in panel_cols_keep if c in city_panel.columns]].copy()
city_panel.rename(columns={'年份': 'year', '省份': 'province',
                           '城市': 'city_name'}, inplace=True)
city_panel.rename(columns=panel_features_raw, inplace=True)
panel_features = list(panel_features_raw.values())

province_means = city_panel.groupby(['year', 'province'])[panel_features].transform('mean')
for col in panel_features:
    city_panel[col] = city_panel[col].fillna(province_means[col])
print(f"  城市面板: {city_panel.city_name.nunique()} 城市")


print("\n[Step4] 2/8 计算气候特征...")

climate_all = []
for year in YEARS:
    fpath = CLIMATE_DIR / f"城市逐日气候_{year}.csv"
    if fpath.exists():
        clim = pd.read_csv(fpath)
        clim['flow_date'] = pd.to_datetime(clim['flow_date'])
        climate_all.append(clim[['flow_date', 'city_name', 'tmean_c', 'precip_mm']])
climate_all = pd.concat(climate_all, ignore_index=True)

climate_all['month'] = climate_all['flow_date'].dt.month
climate_norm_s4 = (climate_all.groupby(['city_name', 'month'])[['tmean_c', 'precip_mm']]
                   .mean().reset_index()
                   .rename(columns={'tmean_c': 'tmean_clim',
                                    'precip_mm': 'precip_clim'}))
climate_all = climate_all.merge(climate_norm_s4, on=['city_name', 'month'], how='left')
climate_all['tmean_c'] = climate_all['tmean_c'].fillna(climate_all['tmean_clim'])
climate_all['precip_mm'] = climate_all['precip_mm'].fillna(climate_all['precip_clim'])

climate_all['precip_heavy'] = np.where(
    climate_all['precip_mm'].notna(),
    (climate_all['precip_mm'] > 10).astype(float),
    np.nan)
climate_all = climate_all[['flow_date', 'city_name', 'tmean_c', 'precip_mm',
                           'precip_heavy']]
del climate_norm_s4
print(f"  气候数据: {len(climate_all)} 条")


print("\n[Step4] 3/8 准备训练数据...")

edges_s4 = pd.read_csv(FILE_EDGES)
edges_s4['Flow_Date'] = pd.to_datetime(edges_s4['Flow_Date'])
edges_s4 = edges_s4[(edges_s4['Flow_Date'].dt.year >= 2012)
                    & (edges_s4['Flow_Date'].dt.year <= 2021)]
edges_s4 = edges_s4[edges_s4['Source_City_ZH'].isin(cities_list)
                    & edges_s4['Target_City_ZH'].isin(cities_list)]

train_pos = edges_s4.groupby(['Source_City_ZH', 'Target_City_ZH', 'Flow_Date']).agg(
    trip_count=('Trip_Count', 'sum'),
    trip_weight=('Trip_Normalized_Weight', 'sum')
).reset_index()
train_pos.rename(columns={'Source_City_ZH': 'origin', 'Target_City_ZH': 'dest',
                          'Flow_Date': 'date'}, inplace=True)
train_pos['label'] = train_pos['trip_weight']
train_pos['is_positive'] = 1
print(f"  正样本: {len(train_pos)} 条")


print("  负采样中...")
np.random.seed(42)
NEG_RATIO = 5

neg_samples = []
grouped = train_pos.groupby(['origin', 'date'])['dest'].apply(set).to_dict()
for (origin, date), pos_dests in grouped.items():
    candidates = [c for c in cities_list if c != origin and c not in pos_dests]
    n_neg = min(NEG_RATIO * len(pos_dests), len(candidates))
    if n_neg > 0:
        neg_dests = np.random.choice(candidates, size=n_neg, replace=False)
        for d in neg_dests:
            neg_samples.append({'origin': origin, 'dest': d, 'date': date,
                                'trip_count': 0, 'trip_weight': 0,
                                'label': 0, 'is_positive': 0})

train_neg = pd.DataFrame(neg_samples)
print(f"  负样本: {len(train_neg)} 条")

train_data = pd.concat([train_pos, train_neg], ignore_index=True)
train_data['year'] = train_data['date'].dt.year
train_data['month'] = train_data['date'].dt.month
print(f"  总训练集: {len(train_data)} 条 (正负比 1:{NEG_RATIO})")
del neg_samples, train_neg, edges_s4
gc.collect()


print("\n[Step4] 4/8 特征工程...")


def build_features(df, dist_matrix, city_to_idx, scenic_df, city_panel,
                   climate_all, calendar_df, annual_df):

    feats = pd.DataFrame(index=df.index)
    df_year = df['year'] if 'year' in df.columns else df['date'].dt.year

    origin_idx = df['origin'].map(city_to_idx)
    dest_idx = df['dest'].map(city_to_idx)
    valid_mask = origin_idx.notna() & dest_idx.notna()

    distances = np.full(len(df), np.nan)
    valid_o = origin_idx[valid_mask].astype(int).values
    valid_d = dest_idx[valid_mask].astype(int).values
    distances[valid_mask.values] = dist_matrix[valid_o, valid_d]
    feats['distance_km'] = distances

    dest_scenic = df[['dest']].copy()
    dest_scenic['year'] = df_year.values
    dest_scenic = dest_scenic.merge(scenic_df.rename(columns={'city': 'dest'}),
                                    on=['dest', 'year'], how='left')
    for col in DEST_SCENIC_COLS:
        feats[f'dest_{col}'] = dest_scenic[col].values if col in dest_scenic.columns else np.nan

    dest_panel = df[['dest']].copy()
    dest_panel['year'] = df_year.values
    dest_panel = dest_panel.merge(
        city_panel.rename(columns={'city_name': 'dest'}),
        on=['dest', 'year'], how='left')
    for col in ['gdp', 'tertiary_industry']:
        feats[f'dest_{col}'] = dest_panel[col].values if col in dest_panel.columns else np.nan

    dest_annual = df[['dest']].copy()
    dest_annual['year'] = df_year.values
    dest_annual = dest_annual.merge(
        annual_df.rename(columns={'city_name': 'dest'})[['dest', 'year', 'tourists_final_10k']],
        on=['dest', 'year'], how='left')
    feats['dest_annual_tourists'] = dest_annual['tourists_final_10k'].values

    dest_clim = df[['dest', 'date']].merge(
        climate_all.rename(columns={'city_name': 'dest', 'flow_date': 'date'}),
        on=['dest', 'date'], how='left')
    feats['dest_tmean'] = dest_clim['tmean_c'].values
    feats['dest_precip'] = dest_clim['precip_mm'].values

    orig_panel = df[['origin']].copy()
    orig_panel['year'] = df_year.values
    orig_panel = orig_panel.merge(
        city_panel.rename(columns={'city_name': 'origin'}),
        on=['origin', 'year'], how='left')
    feats['orig_huji_pop'] = orig_panel['huji_pop'].values if 'huji_pop' in orig_panel.columns else np.nan
    feats['orig_gdp_per_capita'] = orig_panel['gdp_per_capita'].values if 'gdp_per_capita' in orig_panel.columns else np.nan

    orig_clim = df[['origin', 'date']].merge(
        climate_all.rename(columns={'city_name': 'origin', 'flow_date': 'date'}),
        on=['origin', 'date'], how='left')
    feats['orig_tmean'] = orig_clim['tmean_c'].values
    feats['orig_precip_heavy'] = orig_clim['precip_heavy'].values

    cal_merge = df[['date']].merge(
        calendar_df.rename(columns={'flow_date': 'date'}),
        on='date', how='left')
    for col in cal_features_s4:
        if col in cal_merge.columns:
            feats[col] = cal_merge[col].values

    feats['month'] = df['date'].dt.month
    feats['day_of_week'] = df['date'].dt.dayofweek

    feats['temp_diff'] = feats['orig_tmean'] - feats['dest_tmean']

    _cal_fill = [c for c in cal_features_s4 if c in feats.columns]
    if _cal_fill:
        feats[_cal_fill] = feats[_cal_fill].fillna(0)
    return feats


print("  构建训练集特征...")
train_features = build_features(train_data, dist_matrix, city_to_idx,
                                scenic_df, city_panel, climate_all,
                                calendar_df, annual_df)
feature_cols = list(train_features.columns)
print(f"  特征维度: {len(feature_cols)}")


print("\n[Step4] 5/8 训练LightGBM模型...")

X = train_features.values.astype(np.float32)
y = train_data['label'].values.astype(np.float32)
y_log = np.log1p(y)

train_data['od_pair'] = train_data['origin'] + '_' + train_data['dest']
od_pairs = train_data['od_pair'].unique()
np.random.seed(42)
np.random.shuffle(od_pairs)
n_train = int(len(od_pairs) * 0.8)
train_pairs = set(od_pairs[:n_train])
train_mask = train_data['od_pair'].isin(train_pairs)
val_mask = ~train_mask

X_train, X_val = X[train_mask.values], X[val_mask.values]
y_train, y_val = y_log[train_mask.values], y_log[val_mask.values]
print(f"  训练集: {len(X_train)}, 验证集: {len(X_val)}")

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 127,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'min_child_samples': 50,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'verbose': -1,
    'n_jobs': -1
}

dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
dval = lgb.Dataset(X_val, label=y_val, feature_name=feature_cols, reference=dtrain)

lgb_model = lgb.train(
    params, dtrain,
    num_boost_round=2000,
    valid_sets=[dtrain, dval],
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(200)
    ]
)

print(f"\n  最佳迭代: {lgb_model.best_iteration}")
print(f"  验证 RMSE: {lgb_model.best_score['valid_1']['rmse']:.4f}")

step4_metrics = {
    'best_iteration': lgb_model.best_iteration,
    'max_rounds': 2000,
    'train_rmse': lgb_model.best_score['training']['rmse'],
    'val_rmse': lgb_model.best_score['valid_1']['rmse'],
    'n_train': len(X_train),
    'n_val': len(X_val),
    'n_features': len(feature_cols),
    'note': 'RMSE on log1p-transformed target'
}
pd.DataFrame([step4_metrics]).to_csv(
    OUTPUT_DIR / "step4_model_metrics.csv", index=False, encoding='utf-8-sig')

importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': lgb_model.feature_importance(importance_type='gain')
}).sort_values('importance', ascending=False)
print("\n  Top 15 特征重要性:")
print(importance.head(15).to_string(index=False))

del X, X_train, X_val, y_train, y_val, train_features, train_data
gc.collect()


print("\n[Step4] 6/8 全量 OD 流预测...")

daily_tourism = pd.read_csv(step3_path, usecols=['city_name', 'date', 'tourists_10k'])
daily_tourism['date'] = pd.to_datetime(daily_tourism['date'])
daily_arrivals = (daily_tourism.groupby(['city_name', 'date'])['tourists_10k']
                  .sum().to_dict())
del daily_tourism
gc.collect()

print("  预构建 OD 对与静态特征...")
n_cities = len(cities_list)

_o_grid = np.repeat(np.arange(n_cities, dtype=np.int32), n_cities)
_d_grid = np.tile(np.arange(n_cities, dtype=np.int32), n_cities)
_off_diag = _o_grid != _d_grid
origin_codes = _o_grid[_off_diag]
dest_codes = _d_grid[_off_diag]
del _o_grid, _d_grid, _off_diag
n_od_pairs = len(origin_codes)
print(f"  OD 对数: {n_od_pairs}")

dist_vec = dist_matrix[origin_codes, dest_codes].astype(np.float64)


def _city_year_vec(src, city_col, val_col, year):
    if val_col not in src.columns:
        return np.full(n_cities, np.nan)
    sub = src.loc[src['year'] == year, [city_col, val_col]]
    m = dict(zip(sub[city_col].to_numpy(), sub[val_col].to_numpy()))
    return np.array([m.get(c, np.nan) for c in cities_list], dtype=np.float64)


def _year_climate_grid(year, year_dates):
    n_days = len(year_dates)
    date_pos = {d: i for i, d in enumerate(year_dates)}
    grids = {c: np.full((n_days, n_cities), np.nan)
             for c in ('tmean_c', 'precip_mm', 'precip_heavy')}
    cy = climate_all[climate_all['flow_date'].dt.year == year]
    di = cy['flow_date'].map(date_pos)
    ci = cy['city_name'].map(city_to_idx)
    ok = (di.notna() & ci.notna()).to_numpy()
    di = di.to_numpy()[ok].astype(int)
    ci = ci.to_numpy()[ok].astype(int)
    for c in grids:
        grids[c][di, ci] = cy[c].to_numpy()[ok]
    return grids


_pred_col_names = (
    ['distance_km', 'dest_tmean', 'dest_precip', 'orig_tmean', 'orig_precip_heavy',
     'temp_diff', 'month', 'day_of_week',
     'dest_annual_tourists', 'orig_huji_pop', 'orig_gdp_per_capita']
    + [f'dest_{c}' for c in DEST_SCENIC_COLS + ['gdp', 'tertiary_industry']]
    + [c for c in cal_features_s4 if c in calendar_df.columns])
_missing_pred_cols = [c for c in feature_cols if c not in _pred_col_names]
if _missing_pred_cols:
    raise RuntimeError(f"预测特征构建缺少训练特征: {_missing_pred_cols}")


def predict_year(year):

    print(f"\n  === {year} 年 ===")
    year_dates = pd.date_range(f'{year}-01-01', f'{year}-12-31')
    date_pos = {d: i for i, d in enumerate(year_dates)}

    clim_grid = _year_climate_grid(year, year_dates)
    tmean_grid = clim_grid['tmean_c']
    precip_grid = clim_grid['precip_mm']
    pheavy_grid = clim_grid['precip_heavy']

    dest_static = {}
    for col in DEST_SCENIC_COLS:
        dest_static[f'dest_{col}'] = _city_year_vec(scenic_df, 'city', col, year)
    for col in ['gdp', 'tertiary_industry']:
        dest_static[f'dest_{col}'] = _city_year_vec(city_panel, 'city_name', col, year)
    dest_static['dest_annual_tourists'] = _city_year_vec(
        annual_df, 'city_name', 'tourists_final_10k', year)
    orig_static = {
        'orig_huji_pop': _city_year_vec(city_panel, 'city_name', 'huji_pop', year),
        'orig_gdp_per_capita': _city_year_vec(city_panel, 'city_name',
                                              'gdp_per_capita', year),
    }

    year_cal = calendar_df[calendar_df['flow_date'].dt.year == year].set_index('flow_date')
    year_cal = year_cal[~year_cal.index.duplicated(keep='first')]
    cal_cols_use = [c for c in cal_features_s4 if c in year_cal.columns]

    out_file = OUTPUT_DIR / f"od_tourism_flow_{year}.csv"
    if out_file.exists():
        out_file.unlink()

    n_rows_total = 0
    total_flow_year = 0.0
    first_write = True

    for month in range(1, 13):
        month_dates = year_dates[year_dates.month == month]
        month_flows = []

        for date in month_dates:
            di = date_pos[date]

            col_data = {'distance_km': dist_vec}
            for k, v in dest_static.items():
                col_data[k] = v[dest_codes]
            for k, v in orig_static.items():
                col_data[k] = v[origin_codes]

            t_day = tmean_grid[di]
            col_data['dest_tmean'] = t_day[dest_codes]
            col_data['orig_tmean'] = t_day[origin_codes]
            col_data['dest_precip'] = precip_grid[di][dest_codes]
            col_data['orig_precip_heavy'] = pheavy_grid[di][origin_codes]

            col_data['temp_diff'] = col_data['orig_tmean'] - col_data['dest_tmean']

            if date in year_cal.index:
                cal_row = year_cal.loc[date]
                for c in cal_cols_use:
                    col_data[c] = np.full(n_od_pairs, float(cal_row[c]))
            else:
                for c in cal_cols_use:
                    col_data[c] = np.zeros(n_od_pairs)

            col_data['month'] = np.full(n_od_pairs, date.month, dtype=np.float64)
            col_data['day_of_week'] = np.full(n_od_pairs, date.dayofweek,
                                              dtype=np.float64)

            X_pred = np.empty((n_od_pairs, len(feature_cols)), dtype=np.float32)
            for j, c in enumerate(feature_cols):
                X_pred[:, j] = col_data[c]
            del col_data

            y_pred = np.maximum(np.expm1(lgb_model.predict(X_pred)), 0)
            del X_pred

            targets = np.array([daily_arrivals.get((c, date), 0.0)
                                for c in cities_list], dtype=np.float64)
            targets = np.where(np.isfinite(targets) & (targets > 0), targets, 0.0)
            col_sums = np.bincount(dest_codes, weights=y_pred, minlength=n_cities)
            scale = np.zeros(n_cities)
            ok = (col_sums > 0) & (targets > 0)
            scale[ok] = targets[ok] / col_sums[ok]

            month_flows.append((y_pred * scale[dest_codes]).astype(np.float32))
            del y_pred

        n_days_m = len(month_dates)
        flow_concat = np.concatenate(month_flows)
        date_strs = np.array([d.strftime('%Y-%m-%d') for d in month_dates])
        month_result = pd.DataFrame({
            'origin': pd.Categorical.from_codes(np.tile(origin_codes, n_days_m),
                                                categories=cities_list),
            'dest': pd.Categorical.from_codes(np.tile(dest_codes, n_days_m),
                                              categories=cities_list),
            'date': np.repeat(date_strs, n_od_pairs),
            'flow_10k': flow_concat
        })

        month_result.to_csv(out_file, mode='w' if first_write else 'a',
                            header=first_write, index=False,
                            encoding='utf-8-sig' if first_write else 'utf-8')

        month_total = float(flow_concat.sum(dtype=np.float64))
        n_rows_total += len(flow_concat)
        total_flow_year += month_total
        print(f"    {month:02d} 月: 总流量 {month_total:.1f} 万人次")
        first_write = False
        del month_flows, flow_concat, month_result
        gc.collect()

    return n_rows_total, total_flow_year


print("\n[Step4] 7/8 逐年预测并保存...")

existing_years = [y for y in YEARS if (OUTPUT_DIR / f"od_tourism_flow_{y}.csv").exists()]

if SKIP_PREDICT_IF_EXISTS and len(existing_years) == len(YEARS):
    print(f"  跳过预测: {len(existing_years)} 个年度文件已存在 "
          f"({YEARS[0]}-{YEARS[-1]})")
    print("  如需强制重新生成, 把顶部 SKIP_PREDICT_IF_EXISTS 改为 False")
else:
    if existing_years:
        print(f"  已存在 {len(existing_years)}/{len(YEARS)} 个年度文件, 将全部重新生成")
    for year in YEARS:
        n_rows, total_flow = predict_year(year)
        out_file = OUTPUT_DIR / f"od_tourism_flow_{year}.csv"
        print(f"  {year}: {n_rows:,} 条, 总流量 {total_flow:.0f} 万人次 "
              f"-> {out_file.name}")
        gc.collect()


print("\n[Step4] 8/8 保存模型信息...")

importance.to_csv(OUTPUT_DIR / "od_flow_feature_importance.csv",
                  index=False, encoding='utf-8-sig')

model_path = OUTPUT_DIR / "od_flow_lgbm_model.txt"
model_path.write_text(
    lgb_model.model_to_string(num_iteration=lgb_model.best_iteration),
    encoding='utf-8'
)

feature_doc = """
特征选择体系说明 (Push-Pull-Resistance Model)
==============================================

1. 空间阻力 (Resistance) - 1 个特征
   - distance_km: 球面距离

2. 目的地拉力 (Pull) - 9 个特征
   A级景区: dest_n_5A, dest_n_4A, dest_n_3A, dest_scenic_score
   经济: dest_gdp, dest_tertiary_industry
   规模: dest_annual_tourists
   气候: dest_tmean, dest_precip

3. 出发地推力 (Push) - 4 个特征
   社经: orig_huji_pop, orig_gdp_per_capita
   气候: orig_tmean, orig_precip_heavy

4. 时间调节 (Temporal) - 14 个特征
   month, day_of_week + 12 个日历特征

5. 气候交互 (Climate Interaction) - 1 个特征
   temp_diff

共计: 29 个特征
"""
with open(OUTPUT_DIR / "feature_selection_doc.txt", 'w', encoding='utf-8') as f:
    f.write(feature_doc)

total_time = time.time() - t0
print("\n\n" + "=" * 70)
print("Pipeline 完成!")
print("=" * 70)
print(f"  总耗时: {total_time / 60:.1f} 分钟")
print(f"  输出目录: {OUTPUT_DIR}")
print("")
print("  Step 0-1 产出:")
print("    - city_scenic_A_2023.csv (各市A级景区数量与资源禀赋得分)")
print(f"    - annual_tourism_panel.csv ({N_CITIES} 城市 x 10 年 年度面板)")
print("    - ols_model_summary.txt")
print("  Step 2 产出:")
print("    - mig_city_inflow_daily.csv (城市逐日迁入强度)")
print("    - migration_fluctuation_lambda.txt (迁徙波动强度 lambda 及其区间)")
print("  Step 3 产出:")
print(f"    - daily_tourism_panel.csv ({N_CITIES} 城市 x 3653 天 日度面板)")
print("    - step3_feature_importance.csv (LightGBM 特征重要度)")
print("  Step 4 产出:")
print("    - od_tourism_flow_{year}.csv (2012-2021, 逐日 OD 流)")
print("    - od_flow_lgbm_model.txt")
print("    - od_flow_feature_importance.csv")
print("    - feature_selection_doc.txt")
print("=" * 70)
