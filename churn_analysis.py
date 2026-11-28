# %% ============ 0. 基本設定 ============
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = "output"
os.makedirs(OUT, exist_ok=True)
SEED = 42

# 中文字型：依序找電腦上有的
for f in ["Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC", "Heiti TC", "SimHei"]:
    if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False #設定中文字體後，matplotlib 在顯示座標軸的負號（-）時常常會出錯（變成正方形框框）。可強制讓系統使用原本的標準連字號來顯示負號，解決亂碼問題。
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11}) #隱藏圖表外框線
BLUE, RED, GREY, ORANGE, GREEN = "#134f5c", "#D9534F", "#B8BEC6", "#E39B2D", "#4B9B6B"

# %% ============ 1. 載入與資料品質 ============

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
print('==== 原始資料 ====')
print("。資料筆數,變數數量:", df.shape)
print("。重複列:", df.duplicated().sum())
print("。資料資訊:")
df.info()

#建立目標變數y (流失=1, 未流失=0)
df["y"] = (df["Churn"] == "Yes").astype(int) #if True=>1, False=>0
base = df["y"].mean()
print("。整體流失率: {:.1%}".format(base))
print("。全猜不流失準確率 {:.1%}".format(1 -base))

print('\n=== 資料清理 ===')
## == 1.1 檢查客戶ID是否皆為唯一值 ==
assert df["customerID"].is_unique, "customerID有重複, 需確認是否為重複客戶"
#df = df.set_index("customerID")
print("customerID 唯一，共", len(df), "位客戶")

## == 1.2 檢查所有文字欄位是否有空白 ==
obj = df.select_dtypes(exclude='number').columns
obj_with_blank = {c: (df[c].astype(str).str.strip() == '').sum() for c in obj} ##每欄空白筆數
for c,blank_num in obj_with_blank.items():
  if blank_num > 0:
    print("{:s}空白筆數:{:d}".format(c,blank_num))
print("TotalCharges空白原因：皆為tenure=0新客")

#處理TotalCharges的空白值
blank = (df["TotalCharges"].astype(str).str.strip()=="")|(df["TotalCharges"].isna()) ##找到空白值orNaN個數
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0) ##轉換空白值為0
#blank.sum()一樣是11筆

# == 1.3 切分組別 ==
TL = ["0–1", "2–3", "4–6", "7–12", "13–24", "25–48", "49–72"]
df["tenure_bin"] = pd.cut(df['tenure'], [-1, 1, 3, 6, 12, 24, 48, 72], labels=TL)
#df["charge_bin"] = pd.cut(df['MonthlyCharges'], [0, 35, 55, 75, 95, 200], labels=["<35", "35-55", "55-75", "75-95", ">95"])

print('\n==== 清理後資料 ====')
print("。資料筆數,變數數量:", df.shape)
print("。重複列:", df.duplicated().sum())
print("。資料資訊:")
df.info()
print('\n',df.head())
#df.to_csv('cleaned_data.csv', index=False) #下載for power bi

#挑出月繳
mtm_mask = df.Contract == "Month-to-month"
mtm = df[mtm_mask] #月繳的客戶3875人
# %% ============ 2. 資料長相 ============

# == 2-1. 單變數 EDA ==

ColN_ZH = {"tenure": "年資(月)", "MonthlyCharges": "月費", "TotalCharges": "總費用", "Contract": "合約", "InternetService": "網路類型",
    "PaymentMethod": "付款方式", "OnlineSecurity": "線上安全", "OnlineBackup": "線上備份", "TechSupport": "技術支援",
    "DeviceProtection": "裝置保護", "StreamingTV": "串流電視", "StreamingMovies": "串流電影", "PaperlessBilling": "無紙化帳單",
    "MultipleLines": "多線電話", "PhoneService": "電話服務", "SeniorCitizen": "年長者", "Partner": "有伴侶", "Dependents": "有撫養人", "gender": "性別"}
#zhn = lambda s: next((s.replace(k, v, 1) for k, v in ColN_ZH.items() if s.startswith(k)), s) #英文轉換成中文

maps = [("Contract", {"Month-to-month": "月繳", "One year": "一年約", "Two year": "兩年約"}, "合約"),
     ("InternetService", {"DSL": "DSL", "Fiber optic": "光纖", "No": "無網路"}, "網路類型"),
     ("PaymentMethod", {"Electronic check": "電子支票", "Mailed check": "郵寄支票", "Bank transfer (automatic)": "銀行轉帳(自動)", "Credit card (automatic)": "信用卡(自動)"}, "付款方式"),
     ("Churn", {"No": "未流失", "Yes": "本月流失"}, "流失")]

'''圖一：數值型變數直方圖'''
fig, ax = plt.subplots(1, 3, figsize=(24, 8))
for a, col in zip(ax, ["tenure", "MonthlyCharges", "TotalCharges"]):
    a.hist(df[col], bins=30, color=BLUE, edgecolor="white")
    a.set_title(f"{ColN_ZH[col]}分布", loc="left")
    a.set_ylabel("客戶數")
plt.tight_layout(); plt.savefig(f"{OUT}/fig01_data.png", dpi=300, transparent=True); plt.close()

'''圖二之一 重要類別變數長條圖'''
fig, ax = plt.subplots(1, 4, figsize=(15, 4))
for a, (col, mp, t) in zip(ax, maps):
    vc = df[col].value_counts().reindex(list(mp)) #先計算該欄位各個選項的客戶人數後, 強制讓長條圖依照字典裡設定好的順序排列
    bars = a.bar([mp[k] for k in vc.index], vc.values, color=BLUE if col != "Churn" else [GREY, RED]) #轉換為中文標籤
    for b_, v in zip(bars, vc.values):
        a.text( b_.get_x() + b_.get_width() / 2, v + 40, f"{v:,}\n({v/len(df):.0%})", ha="center", fontsize=14) #標籤置中,千分符號&xx%
    a.set_title(t, loc="left"); a.set_ylim(0, vc.max() * 1.25); a.tick_params(axis="x", labelsize=14) #拉高圖的Y軸上限預留留白給標題 #縮小X軸刻度字體
ax[0].set_ylabel("客戶數"); plt.tight_layout(); plt.savefig(f"{OUT}/fig02_counts.png", dpi=160); plt.close()

'''圖二之二 重要類別變數長條圖with流失率折線圖'''
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
total_len = len(df)
for ax1, (col, mp, title) in zip(axes, maps):
  # -- a. 計算各類別總人數與流失率
  vc = df[col].value_counts().reindex(list(mp))
  churn_rate = (df.groupby(col)["y"].mean().reindex(list(mp)) * 100)  # 計算百分比
  labels = [mp[k] for k in vc.index]
  #x = np.arange(len(labels))

  # -- b. 左：長條圖（客戶人數）
  bars = ax1.bar(
      labels, vc.values,
      color=BLUE, alpha=0.4, width=0.5, label="客戶數",edgecolor="white",)
  if max(len(str(l)) for l in labels) > 8 or sum(len(str(l)) for l in labels) > 18:
    ax1.set_xticklabels(labels, fontsize=14, rotation=30, ha="right") # 太長就傾斜
  else:
    ax1.set_xticklabels(labels, fontsize=14, rotation=0, ha="center")
  ax1.set_title(title, loc="left", fontsize=18, fontweight="bold")
  ax1.set_ylim(0, vc.max() * 1.4)  # 設定y軸上下限,留出上方空間給文字標籤

  # -- b-1. 在bar上方標註人數&占比
  for b_, v in zip(bars, vc.values):
    pct = (v/total_len) * 100
    ax1.text(
        b_.get_x() + b_.get_width()/2, v+200,
        f"{v:,}\n({pct:.1f}%)",  # 顯示： 3,875 \n (55.0%)
        ha="center",va="bottom",fontsize=14,)

  # -- c.  右：摺線圖（流失率 %）
  ax2 = ax1.twinx()  # 共用X軸，建立右側Y軸
  line = ax2.plot(labels, churn_rate.values,
      color=RED, marker="o", linewidth=2.5, markersize=7,)
  ax2.tick_params(axis="y", labelcolor=RED)
  ax2.set_ylim(0, 70)  # 固定流失率範圍 0~70%
  ax2.spines["top"].set_visible(False)

  # -- c-1. 在折線點上方標註流失率數值
  for i, rate in enumerate(churn_rate.values):
    ax2.text(
        i+0.05, rate + 4,
        f"{rate:.1f}%", ha="center", va="bottom",  fontsize=14, color=RED, fontweight="bold", )

plt.suptitle(
    "類別特徵分佈與實際流失率對比（雙軸圖）",
    x=0.08, ha="left", fontsize=20, fontweight="bold", y=1.03,)
axes[0].set_ylabel("客戶數 (人)", fontsize=14)
ax2.set_ylabel("流失率 (%)", color=RED, fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT}/fig02-1_counts.png", dpi=300, bbox_inches="tight",transparent=True)
plt.close()

'''圖二之三 其他類別變數長條圖with流失率折線圖'''
categorical_plots = [
    ("gender", {"Male": "男性", "Female": "女性"}, "性別分佈",),
    ("SeniorCitizen", {1: "年長者", 0: "非年長者"}, "年齡層",),
    ("Partner", {"Yes": "有伴侶", "No": "無伴侶"},"伴侶狀態",),
    ("Dependents", {"Yes": "有撫養人", "No": "無撫養人"},"撫養人狀態",),
    ("PhoneService", {"Yes": "有電話服務", "No": "無"},"電話服務",),
    ("MultipleLines" , {"Yes": "有多線電話服務", "No": "無", "No phone service": "無電話服務"},"多線電話服務",),
    ("PaperlessBilling", {"Yes": "無紙化帳單", "No": "實體帳單"},"紙本/無紙化帳單",),
    ("TechSupport", {"Yes": "有技術支援", "No": "無", "No internet service": "無網路"},"技術支援",),
    ("OnlineSecurity", {"Yes": "有線上安全","No": "無","No internet service": "無網路",},"線上安全",),
    ("DeviceProtection", {"Yes": "有裝置保護","No": "無","No internet service": "無網路",},"裝置保護",),]

fig, axes = plt.subplots(5, 2, figsize=(15, 18))
total_len = len(df)

for ax1, (col, mp, title) in zip(axes.flat, categorical_plots):
  # -- 計算人數與實際流失率
  vc = df[col].value_counts().reindex(list(mp))
  churn_rate = df.groupby(col)["y"].mean().reindex(list(mp)) * 100
  labels = [mp[k] for k in vc.index]
  x = np.arange(len(labels))

  # -- 左軸：藍色長條圖（人數 + 佔比%）
  bars = ax1.bar(
      x, vc.values,
      color=BLUE, alpha=0.3, edgecolor="white", width=0.45, label="客戶數",)
  ax1.set_ylabel("客戶數 (人)", fontsize=10)
  ax1.tick_params(axis="y", labelsize=9)
  ax1.set_xticks(x)
  ax1.set_xticklabels(labels, fontsize=10)
  ax1.set_title(title, loc="left", fontsize=12, fontweight="bold")
  ax1.set_ylim(0, vc.max() * 1.42)  # 留出上方空間給文字標籤

  for b_, v in zip(bars, vc.values):
    pct = (v / total_len) * 100
    ax1.text(
        b_.get_x() + b_.get_width() / 2,
        v + 45,
        f"{v:,}\n({pct:.0f}%)",
        ha="center", va="bottom", fontsize=9, fontweight="bold",)

  # -- 右軸：紅色折線圖（流失率 %）
  ax2 = ax1.twinx()
  ax2.plot(x, churn_rate.values, color=RED, marker="o", linewidth=2.5, markersize=7, label="流失率 (%)",)
  ax2.set_ylabel("流失率 (%)", color=RED, fontsize=10)
  ax2.tick_params(axis="y", labelcolor=RED, labelsize=9)
  ax2.set_ylim(0, 65)  # 固定Y軸比例，方便10張子圖互相比較高低
  ax2.spines["top"].set_visible(False)

  # ---- 在紅點上方標註流失率百分比
  for i, rate in enumerate(churn_rate.values):
    ax2.text( i, rate - 4.5,
        f"{rate:.1f}%", ha="center", va="bottom", fontsize=9, color=RED, fontweight="bold",)

# -- 抬高總標題並調整子圖間距，避免左右雙軸文字碰撞
plt.suptitle("電信客戶其他重要類別變數分佈（含佔比）與流失率對比",
    x=0.04, ha="left", fontsize=15, fontweight="bold", y=1.01,)
plt.tight_layout(w_pad=3.5, h_pad=2.5)
plt.savefig(f"{OUT}/fig_extra_categorical_dual.png", dpi=160, bbox_inches="tight")
plt.close()

# %% ============ 2-2. 交叉分析（每格附樣本數；n < 30 的格子不顯示比例）==

def heat(ax, d, row, col, rorder, corder, rlab, clab, title, minn=30):
    '''繪製交叉分析圖'''
    # (1). 用 pd.crosstab 直接計算各組人數(N)與流失率(M)
    N = pd.crosstab(d[row], d[col]).reindex(index=rorder, columns=corder, fill_value=0)
    M = ( pd.crosstab(d[row], d[col], values=d["y"], aggfunc="mean")
        .reindex(index=rorder, columns=corder)
        * 100 )
    # -- 樣本數不足 minn 的格子設為空值 (NaN)
    M_valid = M.where(N >= minn) #where(條件True就保留值,False就替換為NaN)

    # (2). 繪製熱力圖與格內文字
    ax.imshow(M_valid, cmap="GnBu", vmin=0, vmax=70, aspect="auto") #imshow將陣列或影像資料視覺化顯示為圖片或熱力圖
    for i in range(len(rorder)):
        for j in range(len(corder)):
            val, cnt = M_valid.iloc[i, j], N.iloc[i, j]
            txt = "n<30" if pd.isna(val) else f"{val:.0f}%\nn={cnt}"
            color = "white" if (not pd.isna(val) and val > 45) else "#333"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)

    # (3). 設定座標軸與外觀
    ax.set_xticks(range(len(corder)), clab, fontsize=9)
    ax.set_yticks(range(len(rorder)), rlab, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[:].set_visible(False)

    # (4). 整理並回傳結果表格（保留原本的 "_n" 人數欄位）
    res = M_valid.set_axis(rlab, axis=0).set_axis(clab, axis=1).round(1) #轉換為中文標籤
    res["_n"] = [" / ".join(map(str, row_n)) for row_n in N.values] #橫向的各組人數
    return res


# -- 準備分類順序與中文標籤
CO, CL = list(maps[0][1].keys()), list(maps[0][1].values()) #合約
IO, IL = list(maps[1][1].keys()), list(maps[1][1].values()) #網路
PO = ["Bank transfer (automatic)", "Credit card (automatic)", "Mailed check", "Electronic check"]
PL = [maps[2][1][k] for k in PO]
df["tb_lab"] = df.tenure_bin.astype(str)

# -- 將4張子圖的參數整理成清單, 準備丟進寫好的heat()
tasks = [
    ("合約x付款", df, "Contract", "PaymentMethod", CO, PO, CL, PL, "合約 × 付款方式"),
    ("合約x網路", df, "Contract", "InternetService", CO, IO, CL, IL, "合約 × 網路類型"),
    ("合約x年資", df, "Contract", "tb_lab", CO, TL, CL, TL, "合約 × 年資 (月)"),
    ("技術支援x網路", df[df.InternetService != "No"], "TechSupport", "InternetService",
     ["No", "Yes"], ["DSL", "Fiber optic"], ["無技術支援", "有技術支援"], ["DSL", "光纖"],
     "技術支援 × 網路類型 (僅有網路者)"),
]

'''圖三 交叉分析'''
# -- 用字典一次畫完4張圖並存入 xt
fig, ax = plt.subplots(2, 2, figsize=(13, 7))
xt = {name: heat(a, *args) for a, (name, *args) in zip(ax.flat, tasks)}

plt.suptitle("交叉分析：各組的單月流失占比（格內為流失占比與人數）", x=0.01, ha="left", fontsize=18, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/fig03_cross.png", dpi=300, transparent=True)
plt.close()
# %% ============ 2-3. 各組流失率 + （年資 × 合約） == (備用,前面熱圖應該就足夠了)

'''圖四(備用)：合約流失率, 為了凸顯月繳下滑'''
tab = ( df.groupby(["Contract", "tenure_bin"], observed=True)["y"]
      .agg(n="size", churn_share="mean")
      .reset_index() )
print("\n各合約 × 年資 的流失占比 (單月流失率) :\n",
    tab.assign(churn_share=(tab.churn_share * 100).round(1)).to_string(index=False),)
mt = tab[tab["Contract"] == "Month-to-month"].set_index("tenure_bin")

fig, ax = plt.subplots(figsize=(9, 5))
# (1). 底層背景：畫出「月繳客戶」的淡色長條圖，並加上 label 讓它出現在圖例中
ax.bar(
    range(len(mt)), mt["churn_share"] * 100,
    color=[RED if i == 0 else "#A6C8E0" for i in range(len(mt))], alpha=0.25, zorder=1,
    label="月繳 (背景長條與人數)",)

# (1-1). 在月繳長條上標註百分比（放在折線上方）與樣本數（放在柱底）
for i, (pct, n) in enumerate(zip(mt["churn_share"] * 100, mt["n"])):
    ax.text(i, pct + 2.2, f"{pct:.1f}%", ha="center", fontsize=9, fontweight="bold", color=RED if i == 0 else "#444")
    ax.text(i, 2.0, f"n={n}", ha="center", fontsize=8.5, color="#333")

# (2). 上層前景：完整畫出「三種合約」的趨勢折線（僅顯示 n >= 30）
for c, col, lab in [("Month-to-month", RED, "月繳 (折線)"), ("One year", ORANGE, "一年約 (折線)"), ("Two year", BLUE, "兩年約 (折線)")]:
    t = tab[(tab["Contract"] == c) & (tab["n"] >= 30)]
    x_pos = [list(mt.index).index(b) for b in t["tenure_bin"]]
    ax.plot(x_pos, t["churn_share"] * 100, marker="o", color=col, lw=2.5, label=lab, zorder=3)

# (3). 調整圖例順序（先放三條折線，最後放長條圖說明）與版面微調
handles, labels = ax.get_legend_handles_labels()
order = [1, 2, 3, 0]
ax.legend([handles[idx] for idx in order], [labels[idx] for idx in order], fontsize=9, frameon=True, ncol=2)

ax.set_xticks(range(len(mt)), TL)
ax.set_ylim(0, (mt["churn_share"].max() * 100) + 10)
ax.set_xlabel("年資 (月)")
ax.set_ylabel("流失占比 % (單月流失率)")
ax.set_title("月繳首月流失最嚴重且隨年資下降；長約整體維持低流失（僅顯示 n ≥ 30）", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUT}/fig04_tenure.png", dpi=160)
plt.close()

# == 2-4. 混淆：全體 vs 只看月繳 的流失占比 ==
def share(d, col, v):
    s = d[d[col] == v]
    return float(s.y.mean()), int(len(s))

panels = [("InternetService", [("DSL", "DSL"), ("Fiber optic", "光纖"), ("No", "無網路")], "網路服務"),
          ("PaymentMethod", [("Bank transfer (automatic)", "銀行轉帳(自動)"), ("Credit card (automatic)", "信用卡(自動)"),
                             ("Mailed check", "郵寄支票"), ("Electronic check", "電子支票")], "付款方式"),
          ("SeniorCitizen", [(0, "非年長者"), (1, "年長者")], "年長者")]
conf = []
for col, items, ttl in panels:
    for v, lab in items:
        a, na = share(df, col, v); m_, nm = share(mtm, col, v)
        conf.append((ttl, lab, a, m_, na, nm, float((df[df[col] == v].Contract == "Month-to-month").mean())))
conf = pd.DataFrame(conf, columns=["variable", "group", "churn_all", "churn_mtm", "n_all", "n_mtm", "share_mtm"])
#conf.to_csv(f"{OUT}/confounding_crude_vs_mtm.csv", index=False); R["confounding"] = conf.round(4).to_dict("records")
print("\n全體 vs 僅月繳 的流失占比:\n", conf.assign(churn_all=(conf.churn_all * 100).round(1), churn_mtm=(conf.churn_mtm * 100).round(1), share_mtm=(conf.share_mtm * 100).round(0)).to_string(index=False))
# 其他兩組：有撫養人、有伴侶
for col, lab in [("Dependents", "有撫養人"), ("Partner", "有伴侶")]:
    for v in ("Yes", "No"):
        a, na = share(df, col, v); m_, nm = share(mtm, col, v)
        print(f"{lab}={v}: 全體 {a:.1%}（n={na}）月繳 {m_:.1%}（n={nm}）月繳占比 {(df[df[col]==v].Contract=='Month-to-month').mean():.0%}")

'''圖五 分層'''
fig, ax = plt.subplots(1, 3, figsize=(14, 4.8), gridspec_kw={"width_ratios": [3, 4, 2.4]})
for a, (col, items, ttl) in zip(ax, panels):
    c = conf[conf.variable == ttl]; x = np.arange(len(c)); w = .38
    a.bar(x - w / 2, c.churn_all * 100, w, color=GREY, label="全體客戶流失率"); a.bar(x + w / 2, c.churn_mtm * 100, w, color=BLUE, label="僅月繳客戶流失%")
    for i, (u, v) in enumerate(zip(c.churn_all * 100, c.churn_mtm * 100)):
        a.text(i - w / 2, u + .8, f"{u:.0f}%", ha="center", fontsize=9); a.text(i + w / 2, v + .8, f"{v:.0f}%", color=RED, ha="center", fontsize=9)
    a.set_xticks(x); a.set_xticklabels(c.group, fontsize=9); a.set_title(ttl, loc="left"); a.set_ylim(0, 62)
ax[0].set_ylabel("流失占比"); ax[0].legend(fontsize=9, loc="upper left")
plt.suptitle("控制合約後（只看月繳），各群的流失占比差距怎麼變？", x=.01, ha="left", fontsize=12)
plt.tight_layout(); plt.savefig(f"{OUT}/fig05_confounding.png", dpi=160); plt.close()
# %% ============ 3. 特徵處理、共線性檢查（線性回歸） ============

lin = LinearRegression().fit(df[["tenure", "MonthlyCharges"]], df["TotalCharges"])
print(f"\n年資＋月費 預測 總費用 的 R² = {lin.score(df[['tenure', 'MonthlyCharges']], df['TotalCharges']):.3f}",
      f"；總費用 與 年資×月費 的相關 = {df['TotalCharges'].corr(df.tenure * df.MonthlyCharges):.5f} → 總費用不放進模型")

X = pd.DataFrame(index=df.index)

# 類別特徵全部轉成 0/1 數字
X["年資"] = df.tenure
X["男性"] = (df.gender == "Male").astype(int)
X["年長者"] = df.SeniorCitizen
for en, zh in [("Partner","有伴侶"),("Dependents","有撫養人"),("PhoneService","有電話服務"),("MultipleLines","多線電話"),("OnlineSecurity", "線上安全"), ("OnlineBackup", "線上備份"), ("DeviceProtection", "裝置保護"),
               ("TechSupport", "技術支援"), ("StreamingTV", "串流電視"), ("StreamingMovies", "串流電影"),("PaperlessBilling","無紙化帳單")]:
    X[zh] = (df[en] == "Yes").astype(int)                # 'No internet service' 也當作沒加購
X["光纖"] = (df.InternetService == "Fiber optic").astype(int)
X["無網路"] = (df.InternetService == "No").astype(int) #光纖&無網路都=0時, 代表InternetService=DSL
X["一年約"] = (df.Contract == "One year").astype(int)
X["兩年約"] = (df.Contract == "Two year").astype(int) #一年約&兩年約都=0時, 代表Contract=月繳
X["電子支票"] = (df.PaymentMethod == "Electronic check").astype(int)
X["郵寄支票"] = (df.PaymentMethod == "Mailed check").astype(int)
X["信用卡"] = (df.PaymentMethod == "Credit card (automatic)").astype(int) #郵寄支票&信用卡&電子支票都=0時, 代表PaymentMethod=銀行轉帳
y = df["y"]

print('\n==== 自變數X_dataframe ====')
print("。資料筆數,變數數量:", df.shape)
print("。重複列:", df.duplicated().sum())
print("。資料資訊:")
#X.info()

from tabulate import tabulate

info_df = pd.DataFrame({
    '#': range(len(X.columns)),
    'Column': X.columns,
    'Non-Null Count': [f"{count} non-null" for count in X.notnull().sum()],
    'Dtype': X.dtypes.values
})
print(tabulate(info_df, headers='keys', tablefmt='simple', showindex=False))

XX = X.drop(columns=["年資","男性","年長者","有伴侶","有撫養人"])
#XX = X[["有電話服務","多線電話","線上安全","線上備份","裝置保護","技術支援","串流電視","串流電影","光纖(對DSL)","無網路(對DSL)"]]
lin2 = LinearRegression().fit(XX, df["MonthlyCharges"])
print(f"\n服務欄位預測月費的 R² = {lin2.score(XX, df['MonthlyCharges']):.3f}  → 月費不放進模型")

# %% ============ 4. 模型比較：羅吉斯回歸 / KNN / 決策樹 ============

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)   # 8:2，兩邊流失比例相同 #stratify保持兩類的平衡
sc = StandardScaler().fit(X_tr[["年資"]]) # 標準化訓練集,只用訓練集算平均與標準差
X_tr_s, X_te_s = X_tr.copy(), X_te.copy()
X_tr_s[["年資"]] = sc.transform(X_tr[["年資"]])
X_te_s[["年資"]] = sc.transform(X_te[["年資"]])

def top_capture(y_true, score, q=0.2):
  """依風險由高到低聯絡前 q 比例，能涵蓋多少 % 的流失者"""
  order = np.argsort(-np.asarray(score), kind="stable")
  y_arr = np.asarray(y_true)  # 實際值

  k = int(len(order) * q) #欲聯絡挽留的人數
  capture_rate = float(y_arr[order][:k].sum() / np.sum(y_arr)) # y_true以order重排陣列
  #（聯絡前 x % 抓到的流失人數）除以（全體總流失人數）
  # 只要我們把行銷資源與電話關懷集中投入在模型點名最危險的前 x%客戶身上，我們就能夠精準抓到這100位流失者當中的xx位。

  x_pct = np.arange(1, len(order) + 1) / len(order) * 100
  y_cum_pct = np.cumsum(y_arr[order]) / np.sum(y_arr) * 100 #y_true以order重排陣列後累加實際抓到的流失人數
  return capture_rate, x_pct, y_cum_pct

# 4-1 用驗證集（從訓練集再切 25%）選 KNN 的 k 與決策樹深度/最小樣本數，不動測試集
X_a, X_v, y_a, y_v = train_test_split(X_tr_s, y_tr, test_size=0.25, stratify=y_tr, random_state=SEED)
## -- KNN的k --
ks = list(range(1, 62, 2))
f1_k = [f1_score(y_v, KNeighborsClassifier(n_neighbors=k).fit(X_a, y_a).predict(X_v)) for k in ks]
best_k = ks[int(np.argmax(f1_k))] #argmax() 最大值的索引值
## -- 決策樹的max_depth/min_samples_leaf --
depths = list(range(1, 13))
min_samples_leaves = [10, 20, 30, 50]
best_f1, best_d, best_ms = 0, 3, 30

for d in depths:
    for ms in min_samples_leaves:
        tree = DecisionTreeClassifier(max_depth=d, min_samples_leaf=ms, random_state=SEED)
        pred = tree.fit(X.loc[X_a.index], y_a).predict(X.loc[X_v.index])
        score = f1_score(y_v, pred)
        if score > best_f1:
            best_f1 = score
            best_d, best_ms = d, ms
print(f"\n驗證集挑選：KNN k={best_k},f1={np.max(f1_k):.2%}；決策樹 max_depth={best_d},min_samples_leaf={best_ms},f1={best_f1:.2%}")

# 4-2 各演算法套入訓練集，並以測試集評估
'''表一 Accuracy考慮要不要放'''
lr = LogisticRegression(max_iter=2000).fit(X_tr_s, y_tr)
knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_tr_s, y_tr)
tree = DecisionTreeClassifier(max_depth=best_d, min_samples_leaf=best_ms, random_state=SEED).fit(X_tr, y_tr)
rows = []
for name, m, Xtr, Xte in [("羅吉斯回歸", lr, X_tr_s, X_te_s), (f"KNN (k={best_k})", knn, X_tr_s, X_te_s), (f"決策樹 (深度={best_d},最小樣本數={best_ms})", tree, X_tr, X_te)]:
    p = m.predict(Xte)
    score = m.predict_proba(Xte)[:, 1]
    t20_cap, _, _ = top_capture(y_te, score, q=0.2)
    rows.append(dict(model=name, train_acc=accuracy_score(y_tr, m.predict(Xtr)), test_acc=accuracy_score(y_te, p), #accuracy先不參考
                     precision=precision_score(y_te, p), recall=recall_score(y_te, p), f1=f1_score(y_te, p),
                     top20_capture=t20_cap)) #取類別1的機率
test_result = pd.DataFrame(rows)
print(f"\n測試集（全猜不流失 = {1 - y_te.mean():.3f}）：\n", test_result.round(3).to_string(index=False))

'''圖六：累積涵蓋率'''
fig, ax = plt.subplots(figsize=(10, 6))
for name, m, Xb, col in [
    ("羅吉斯回歸", lr, X_te_s, GREEN),
    (f"KNN (k={best_k})", knn, X_te_s, ORANGE),
    ("決策樹", tree, X_te, BLUE),
]:
  score = m.predict_proba(Xb)[:, 1]
  _, x_pct, y_cum_pct = top_capture(y_te, score)  # 呼叫函數取得x與y座標
  ax.plot(x_pct, y_cum_pct, color=col, lw=2.5, label=name)

ax.plot([0, 100], [0, 100], "--", color=GREY, label="隨機")
ax.set_xlabel("依風險高到低聯絡的客戶比例 %")
ax.set_ylabel("涵蓋的流失者 %")
ax.legend(fontsize=9)
ax.set_title("風險排序的累積涵蓋率（測試集）", loc="left", fontsize=11)
plt.tight_layout(); plt.savefig(f"{OUT}/fig06_models.png", dpi=150,transparent=True); plt.close()

'''圖七：迴歸係數'''
coef = pd.Series(lr.coef_[0], index=X.columns)
# coef["年資"] = coef["年資"] / sc.scale_[0]   # 還原成「每多 1 個月」
coef["年資"] = coef["年資"] / sc.scale_[0] * 12  # 還原成「每多 1 年」
coef = coef.rename(index={"年資": "年資（每多1年）"})
show = coef.drop("有電話服務")[coef.drop("有電話服務").abs() >= 0.1].sort_values()
#剛好沒有電話的682人全部是DSL客戶，光纖客戶和無網路客戶全都有電話，沒有人可以拿來比較。所以這個係數只來自DSL客戶內部的比較，沒辦法說明電話服務對光纖客戶或其他客戶有沒有同樣效果, 故移除。

fig, ax = plt.subplots(figsize=(8, 6))
bars = ax.barh(show.index, show.values, color=[RED if v > 0 else BLUE for v in show.values])
ax.bar_label(bars, labels=[f"{v:+.2f}" for v in show.values], padding=3, fontsize=10)  # 標上係數值
ax.axvline(0, color="#333", lw=1)
ax.set_xlim(show.min() - 0.25, show.max() + 0.25) # 左右留空間，數字才不會被切掉
ax.text(-0.03, -0.10, "← 風險較低", ha="right", va="top", transform=ax.get_xaxis_transform(), fontsize=11)
ax.text( 0.03, -0.10, "風險較高 →", ha="left",  va="top", transform=ax.get_xaxis_transform(), fontsize=11)
ax.set_title("其他條件相同時，各因素對流失風險的影響（迴歸係數）", loc="left", fontsize=11)
plt.tight_layout(); plt.savefig(f"{OUT}/fig07_coef.png", dpi=160); plt.close()

# %% ============ 5. 客群：決策樹（圖八） ============

dt3 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=SEED).fit(X, y) # 淺樹，方便說明
'''圖八：決策數客群描述'''
fig, ax = plt.subplots(figsize=(17, 7.5))
plot_tree(dt3, feature_names=list(X.columns), class_names=["留下", "流失"], filled=True, rounded=True, impurity=False, fontsize=9, ax=ax)
plt.tight_layout(); plt.savefig(f"{OUT}/fig08_tree.png", dpi=140); plt.close()
leaf = pd.Series(dt3.apply(X), index=X.index) #放進樹裡
df["tree_segment_id"] = dt3.apply(X)
print("\n決策樹各葉節點（人數、流失率）：\n", pd.DataFrame({"n": leaf.groupby(leaf).size(), "rate": y.groupby(leaf).mean().round(3)}).sort_values("rate", ascending=False).to_string())
# %% ============ 6. 現有客戶風險名單 + 測試集五等分驗證 ============

# -- 高風險客群名單 --
sc_all = StandardScaler().fit(X[["年資"]])   # 全體資料訓練的模型，要搭配同一個標準化器
X_all_s = X.copy()
X_all_s[["年資"]] = sc_all.transform(X[["年資"]])
lr_all = LogisticRegression(max_iter=2000).fit(X_all_s, y)
act = df[df.Churn == "No"].index # 目前未流失的客戶
X_act_s = X.loc[act].copy()
X_act_s[["年資"]] = sc_all.transform(X.loc[act, ["年資"]])
score = lr_all.predict_proba(X_act_s)[:, 1]
#score = lr_all.predict_proba(Xall_s.loc[act])[:, 1]  # 用全部資料訓練的羅吉斯回歸打分（樣本內評分）

cut_hi, cut_mid = np.quantile(score, 0.80), np.quantile(score, 0.50)     # 用百分位分層，不用絕對機率
tier = np.where(score >= cut_hi, "高風險(前20%)", np.where(score >= cut_mid, "中風險(20–50%)", "低風險(後50%)"))

lst = pd.DataFrame({"risk_score": score.round(4), "tier": tier}, index=act)
lst = lst.join(df[["tenure", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod", "TechSupport", "tree_segment_id"]])
SEG = {6:"光纖＋0–1個月", 7:"光纖＋2–16個月", 3:"非光纖＋0–5個月", 13:"光纖＋17–50個月",
       4:"非光纖＋6–16個月", 14:"光纖＋51個月以上", 10:"非光纖＋17個月以上＋非兩年約", 11:"非光纖＋17個月以上＋兩年約"}
lst["客群"] = lst["tree_segment_id"].map(SEG)
lst = lst.sort_values("risk_score", ascending=False); lst.insert(0, "priority_rank", range(1, len(lst) + 1))
lst.to_csv(f"{OUT}/retention_priority_list.csv", encoding="utf-8-sig")

# -- 高風險客群的統計 --
hi = lst[lst.tier.str.startswith("高")]
print(f"\n現有客戶 {len(lst)} 位：高 {len(hi)}、中 {int(lst.tier.str.startswith('中').sum())}、低 {int(lst.tier.str.startswith('低').sum())}")
print(f"高風險群：月繳 {(hi.Contract == 'Month-to-month').mean():.1%}、光纖 {(hi.InternetService == 'Fiber optic').mean():.1%}、年資中位數 {hi.tenure.median():.0f} 個月")
