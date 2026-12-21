"""按门店、品类和自然日期汇总销量。"""

import pandas as pd
from data_cleaning import save


def analyze(tables, daily):
    train = tables["train"]
    family = train.groupby("family").sales.agg(["sum", "mean", "size"])
    family["zero_rate"] = train.sales.eq(0).groupby(train.family).mean()
    save(family.reset_index(), "品类销量")
    # 只比较完整年度，减少不同月份覆盖年数不一致的影响。
    selected = daily.loc["2013":"2016", "sales"]
    week = (
        selected.groupby([selected.index.month, selected.index.dayofweek])
        .mean()
        .unstack()
    )
    save(week.rename_axis("month").reset_index(), "月份与星期")
    store = train.groupby(["store_nbr", train.date.dt.year]).sales.mean().unstack()
    save(store.reset_index(), "门店年均品类日销量")
    school = (
        train.loc[train.family == "SCHOOL AND OFFICE SUPPLIES"]
        .groupby("date")
        .sales.mean()
    )
    school = school.reindex(daily.index)
    school_month = (
        school.groupby([school.index.year, school.index.month]).mean().unstack()
    )
    save(school_month.rename_axis("year").reset_index(), "学习办公月度销量")
    promo = train.groupby(["family", train.onpromotion.gt(0)]).sales.mean().unstack()
    promo.columns = ["无促销", "有促销"]
    save(promo.reset_index(), "分品类促销对比")
    # 只保留未转移的全国假期，比较时排除事件日、调休工作日等其他全国记录。
    events = tables["holidays_events"]
    nation = events.loc[(events.locale == "National") & ~events.transferred]
    holidays = nation.loc[
        nation.type.isin(["Holiday", "Additional", "Bridge", "Transfer"]), "date"
    ]
    groups = pd.Series("其余日期", index=selected.index)
    groups.loc[groups.index.isin(nation.date)] = "其他全国事件"
    groups.loc[groups.index.isin(holidays)] = "全国假期"
    comparison = selected.groupby([selected.index.dayofweek, groups]).agg(
        ["mean", "count"]
    )
    save(comparison.rename_axis(["weekday", "type"]).reset_index(), "全国假期对比")
    return family, week, store, school_month, promo, comparison["mean"].unstack()
