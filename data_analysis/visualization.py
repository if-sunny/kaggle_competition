"""生成报告插图、矢量图册和统计表。"""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from data_cleaning import load, promotions, OUT, save
from exploratory import analyze

TEAL, NAVY, RED, GRAY = "#00867E", "#163657", "#CE592C", "#537086"
CM = LinearSegmentedColormap.from_list(
    "sales", ["#ecf6f6", "#7dcdc4", "#15817e", "#173e64"]
)
plt.rcParams.update(
    {
        "font.family": ["Times New Roman", "SimSun", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b9ccd4",
        "axes.labelcolor": GRAY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "legend.frameon": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
    }
)
LABELS = dict(
    zip(
        "AUTOMOTIVE|BABY CARE|BEAUTY|BEVERAGES|BOOKS|BREAD/BAKERY|CELEBRATION|CLEANING|DAIRY|DELI|EGGS|FROZEN FOODS|GROCERY I|GROCERY II|HARDWARE|HOME AND KITCHEN|HOME APPLIANCES|HOME CARE|LADIESWEAR|LAWN AND GARDEN|LINGERIE|LIQUOR,WINE,BEER|MAGAZINES|MEATS|PERSONAL CARE|PET SUPPLIES|PLAYERS AND ELECTRONICS|POULTRY|PREPARED FOODS|PRODUCE|SCHOOL AND OFFICE SUPPLIES|SEAFOOD".replace(
            "KITCHEN|", "KITCHEN I|HOME AND KITCHEN II|"
        ).split(
            "|"
        ),
        "汽车用品 婴儿护理 美妆 饮料 图书 面包烘焙 庆典用品 清洁用品 乳制品 熟食 蛋类 冷冻食品 杂货一 杂货二 五金 家居厨具一 家居厨具二 家用电器 家庭护理 女装 园艺用品 内衣 酒类 杂志 肉类 个人护理 宠物用品 影音电子 禽肉 预制食品 生鲜果蔬 学习及办公用品 海鲜".split(),
    )
)
DAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def page(title, note, cols=1, height=5.1, left=0.10, gap=0.27):
    fig, axes = plt.subplots(1, cols, figsize=(9.4, height))
    fig.subplots_adjust(
        left=left, right=0.958, top=1 - 0.86 / height, bottom=0.78 / height, wspace=gap
    )
    fig.text(0.045, 1 - 0.38 / height, title, fontsize=17, fontweight="bold")
    fig.text(0.045, 0.15 / height, note, fontsize=9.6, color=GRAY)
    for a in fig.axes:
        a.grid(axis="y", color="#e2ecef", linewidth=0.7)
    return fig, axes


def emit(fig, name, pdf):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / "figures" / (name + "." + ext), dpi=300, facecolor="white")
    pdf.savefig(fig)
    plt.close(fig)


def dates(a, fmt="%m-%d"):
    a.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    a.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))


def quality(tables, audit, daily, oil, pdf):
    fig, a = page(
        "七张原表中，只有油价字段出现空值",
        "统计 CSV 中已有行的空单元格。整行未出现的日期另行检查。",
        left=0.19,
    )
    y = np.arange(len(audit))
    a.barh(y, audit.missing, color=TEAL, height=0.5)
    a.set_yticks(y, audit.table)
    a.invert_yaxis()
    a.set_xlim(0, 50)
    a.set_xlabel("缺失单元格数")
    for i, v in enumerate(audit.missing):
        a.text(v + 0.6, i, str(v), va="center")
    emit(fig, "01_原表缺失值", pdf)

    fig, axes = page(
        "每日油价的缺口与向前填充",
        "圆点为原表观测值。填充只使用此前已知油价，首日无历史值，保留为空。油价用于树模型对照实验。",
        2,
    )
    for a, frame, label in zip(
        axes, [oil, oil.loc["2016-12-15":"2017-01-15"]], ["全期走势", "局部放大"]
    ):
        a.set_title(label)
        a.plot(frame.index, frame.filled, color=TEAL, lw=1.4, label="填充后")
        a.scatter(
            frame.index,
            frame.observed,
            s=2 if len(frame) > 100 else 25,
            color=NAVY,
            label="原始观测",
        )
        if len(frame) < 100:
            missing = frame.observed.isna()
            a.scatter(
                frame.index[missing],
                frame.filled[missing],
                color=RED,
                s=24,
                label="填入值",
            )
            a.legend(loc="upper left", fontsize=9)
            a.set_xticks(frame.index[::7])
            a.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        else:
            a.set_ylabel("美元 / 桶")
            dates(a, "%Y")
    emit(fig, "02_油价填充", pdf)

    fig, a = page(
        "2013—2016 年，缺失日期均为 12 月 25 日",
        "用每天的记录数核对日期是否完整。每个完整日期应有 54 × 33 = 1,782 条记录。",
        height=4.2,
    )
    matrix = np.full((4, 11), np.nan)
    for i in range(4):
        matrix[i] = daily.loc[f"{2013+i}-12-20" :f"{2013+i}-12-30", "rows"]
    a.imshow(
        matrix,
        cmap=LinearSegmentedColormap.from_list("gap", ["#f5c5a6", "#d4eeea"]),
        aspect="auto",
    )
    a.grid(False)
    a.set_xticks(range(11), [f"12/{d}" for d in range(20, 31)])
    a.set_yticks(range(4), range(2013, 2017))
    for (i, j), v in np.ndenumerate(matrix):
        a.text(j, i, f"{v:.0f}", ha="center", va="center")
    emit(fig, "03_历史日期完整性", pdf)

    sales = tables["train"].sales
    positive = sales[sales > 0]
    fig, axes = page(
        "正销量在对数变换前后的分布",
        f"两图均只统计正销量。零销量另占全部记录的 {sales.eq(0).mean():.2%}。左图横轴截至正销量的第 99 百分位。",
        2,
    )
    for a, x, label, color in zip(
        axes,
        [positive[positive <= positive.quantile(0.99)], np.log1p(positive)],
        ["原始销量", "ln(1 + 销量)"],
        [NAVY, TEAL],
    ):
        a.hist(x, bins=48, color=color, weights=np.full(len(x), 1 / len(positive)))
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.set_xlabel(label)
        a.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("占正销量记录的比例")
    emit(fig, "04_对数变换", pdf)


def explore(daily, stats, pdf):
    family, week, store, school, promo, holidays = stats
    fig, a = page(
        "每日销量与四周移动平均",
        "浅色线为每日销量，深色线为过去 28 个自然日的平均值。移动平均跳过缺失日期，未按开店数量调整。",
    )
    x = daily.sales / 1e4
    a.plot(x, color="#a4cece", lw=0.7)
    a.plot(x.rolling(28, min_periods=14).mean(), color=NAVY, lw=1.6)
    a.set_ylabel("全店销量合计（万）")
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    emit(fig, "05_每日销量", pdf)

    order = family.sort_values("sum").index
    fig, (a, b) = page(
        "33 个品类的累计销量与零销量占比",
        "按训练期累计销量排序。零销量占比的分母为该品类在所有门店的有效日记录数，包含可能停业的日期。",
        2,
        9.3,
        0.19,
        0.15,
    )
    for ax, values, title in [
        (a, family["sum"] / 1e6, "累计销量（百万）"),
        (b, family.zero_rate, "零销量占比"),
    ]:
        ax.barh(
            range(len(order)),
            values[order],
            color=[RED if k.startswith("SCHOOL") else TEAL for k in order],
        )
        ax.set_title(title)
        ax.set_yticks(
            range(len(order)),
            [LABELS[k] for k in order] if ax is a else [],
            fontsize=10,
        )
        ax.margins(y=0.015)
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.set_xlim(0, 1)
    emit(fig, "06_品类销量和零值", pdf)

    fig, a = page(
        "各月份的星期销售规律",
        "2013—2016 年，按月份与星期分组计算全店日总销量的均值，单位为万。缺失日期不参与计算。",
        height=6,
    )
    v = week.to_numpy() / 1e4
    a.imshow(v, cmap=CM, aspect="auto")
    a.grid(False)
    a.set_xticks(range(7), DAYS)
    a.set_yticks(range(12), [f"{i} 月" for i in range(1, 13)])
    for (i, j), n in np.ndenumerate(v):
        a.text(
            j,
            i,
            f"{n:.1f}",
            ha="center",
            va="center",
            color="white" if n > v.min() + 0.59 * np.ptp(v) else NAVY,
        )
    emit(fig, "07_月份星期热力图", pdf)

    fig, axes = page(
        "54 家门店的年均销售水平",
        "各店每个品类的日均销量，包含零值。2017 年仅统计至 8 月 15 日。门店开业时间会影响年度均值。",
        3,
        6.6,
        0.09,
        0.38,
    )
    for i, a in enumerate(axes):
        z = store.iloc[i * 18 : (i + 1) * 18]
        im = a.imshow(z, cmap=CM, vmin=0, vmax=store.max().max(), aspect="auto")
        a.grid(False)
        a.set_xticks(range(5), store.columns, fontsize=9)
        a.set_yticks(range(18), z.index, fontsize=9)
    fig.colorbar(im, ax=axes.tolist(), fraction=0.024, pad=0.03)
    emit(fig, "08_门店热力图", pdf)

    fig, a = page(
        "促销日和非促销日的平均销量",
        "选取累计销量前十的品类，按门店当天该品类是否有促销分组。门店规模与促销时机等因素也会影响差异。",
        left=0.16,
    )
    z = promo.loc[order[-10:]]
    y = np.arange(10)
    a.hlines(y, z.iloc[:, 0], z.iloc[:, 1], color="#b5ccd2", lw=2)
    for col, c in zip(z, [NAVY, RED]):
        a.scatter(z[col], y, color=c, s=38, label=col)
    a.set_yticks(y, [LABELS[k] for k in z.index])
    a.set_xlabel("单店日均销量")
    a.legend(loc="lower right")
    emit(fig, "09_促销分组对比", pdf)

    fig, a = page(
        "全国假期与其他日期的日均销量",
        "2013—2016 年，按星期对照。排除已转移节日原日期的假期标记。其他日期可能含地方节日，组间差异不代表因果。",
    )
    for offset, col, c in [(-0.18, "其余日期", NAVY), (0.18, "全国假期", TEAL)]:
        a.bar(np.arange(7) + offset, holidays[col] / 1e4, 0.34, color=c, label=col)
    a.set_xticks(range(7), DAYS)
    a.set_ylabel("全店日均总销量（万）")
    a.legend(ncol=2)
    a.margins(y=0.22)
    emit(fig, "10_假期对比", pdf)

    fig, a = page(
        "学习及办公用品的月度销售变化",
        "每条线为单店日均销量，2017 年 8 月只含前 15 天。2013 年全部为零，未绘出。",
    )
    for year, c in zip(range(2014, 2018), [GRAY, NAVY, TEAL, RED]):
        z = school.loc[year]
        a.plot(z.index, z, marker="o", ms=4, color=c, label=str(year))
    a.set_xticks(range(1, 13), [f"{i} 月" for i in range(1, 13)])
    a.set_ylabel("单店日均销量")
    a.legend(ncol=4, loc="upper left")
    a.margins(y=0.23)
    emit(fig, "11_学习及办公用品", pdf)

    # 先去除过去四周的平均水平，再按自然日对齐。缺失日期不与相邻日期拼接。
    series = np.log1p(daily.sales)
    residual = series - series.rolling(28, min_periods=21).mean()
    lag = np.arange(1, 36)
    corr = np.array([residual.corr(residual.shift(int(k))) for k in lag])
    save(pd.DataFrame({"lag_days": lag, "correlation": corr}), "销量滞后相关")
    fig, a = page(
        "去除近期趋势后的销量自相关",
        "全店总销量取 ln(1 + 销量) 后减去近 28 天均值，至少需要 21 个观测。橙色标出整周滞后。",
    )
    a.bar(lag, corr, color=np.where(lag % 7 == 0, RED, TEAL), width=0.67)
    a.axhline(0, color=NAVY, lw=0.8)
    a.set_xticks([1, 7, 14, 21, 28, 35])
    a.set_xlabel("滞后天数")
    a.set_ylabel("皮尔逊相关系数")
    a.margins(x=0.025, y=0.18)
    for k in lag[6::7]:
        v = corr[k - 1]
        a.annotate(
            f"{v:.2f}",
            (k, v),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=RED,
        )
    emit(fig, "13_销量自相关", pdf)


def repair(tables, frame, pdf):
    train = tables["train"]
    series = pd.concat(
        [
            train[["date", "store_nbr", "onpromotion"]],
            frame[["date", "store_nbr", "onpromotion"]],
        ]
    )
    focus = frame[frame.flagged]
    changes = focus.groupby("date").agg(
        stores=("store_nbr", "nunique"),
        flagged=("id", "size"),
        changed=("changed", "sum"),
        before=("onpromotion", "sum"),
        after=("repaired", "sum"),
    )
    save(changes.reset_index(), "促销修复汇总")
    print(changes)
    fig, axes = page(
        "两处促销异常的识别与修复",
        "橙色为可疑原值，绿色为五种子估计。左图比较连续九个星期三，右图为连续自然日。估计值没有真实排期可供核验。",
        2,
        5.2,
        0.11,
        0.25,
    )
    for a, store, day, idx, title in [
        (
            axes[0],
            None,
            "2017-08-16",
            pd.date_range(end="2017-08-16", periods=9, freq="7D"),
            "全链 · 54 家门店",
        ),
        (
            axes[1],
            8,
            "2017-08-29",
            pd.date_range("2017-08-23", "2017-08-31"),
            "8 号门店",
        ),
    ]:
        sub = series if store is None else series[series.store_nbr.eq(store)]
        raw = sub.groupby("date").onpromotion.sum().reindex(idx)
        j = idx.get_loc(day)
        a.set_title(title)
        a.plot(range(9), raw.to_numpy(), color=GRAY, marker="o", lw=1, ms=4)
        a.set_xticks(range(0, 9, 2), idx[::2].strftime("%m-%d"))
        for column, c in [("before", RED), ("after", TEAL)]:
            v = changes.loc[day, column]
            a.scatter(j, v, s=54, color=c, zorder=4)
            a.annotate(
                f"{v:,.0f}",
                (j, v),
                xytext=(-8, 8),
                textcoords="offset points",
                ha="right",
                color=c,
            )
        a.set_ylim(-0.07 * raw.max(), max(raw.max(), changes.loc[day, "after"]) * 1.25)
    axes[0].set_ylabel("促销商品数合计")
    emit(fig, "12_异常促销和修复", pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--promotions", type=Path, help="指定五种子修复缓存 promotions.npy"
    )
    parser.add_argument(
        "--raw-only", action="store_true", help="只分析原表，不读取促销缓存"
    )
    args = parser.parse_args()
    tables, audit, daily, oil = load()
    stats = analyze(tables, daily)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    with PdfPages(
        OUT / ("原表分析.pdf" if args.raw_only else "数据分析图册.pdf")
    ) as pdf:
        quality(tables, audit, daily, oil, pdf)
        explore(daily, stats, pdf)
        if not args.raw_only:
            repair(tables, promotions(tables, args.promotions), pdf)
    print("图表已生成", OUT)


if __name__ == "__main__":
    main()
