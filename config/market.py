"""I-SEM day-ahead market settings: timing, target, test period and inputs.

Timing (Irish local time, from foc-masters-thesis/config/decision_points.md)
--------------------------------------------------------------------------
- Trading day D runs 23:00 D-1 to 23:00 D.
- DA gate closure is 11:00 D-1. The forecast is made at the decision point,
  10:15 D-1, 45 minutes before gate closure.
- The DA auction for trading day D-1 cleared around midday D-2, so every DA price
  up to the end of trading day D-1 (23:00 D-1) is known at the decision point.
- The DA market time unit was 60 minutes until trading day 30 Sep 2025 and has been
  30 minutes since 1 Oct 2025. Before that, both half-hours carry the hourly price.

Each trading day is laid out as 48 half-hour slots by local clock time, starting at
23:00 (slot 0 = 23:00-23:30). Clock-change days are mapped onto the same 48 slots:
the missing hour in March is left empty (and not scored), the repeated hour in
October is averaged.
"""

LOCAL_TZ = "Europe/Dublin"
DECISION_TIME = "10:15"        # local time on D-1
GATE_CLOSURE = "11:00"         # local time on D-1
N_SLOTS = 48                   # half-hours per trading day
DAY_START_HOUR = 23            # trading day starts 23:00 local on D-1

TARGET = "isem_price_da_act_eur_mwh"

# Trading days. Training uses everything before the test day (expanding window,
# unless a model is given a window); the test year matches the 30-minute DA.
FIRST_DAY = "2022-02-09"       # first trading day with a full week of lagged prices behind it
TEST_START = "2025-10-01"
TEST_END = "2026-09-30"

# Peak hours for the "peak MAE" metric (local time, start of the half-hour)
PEAK_HOURS = (17, 20)          # 17:00 to 19:30 inclusive

# -------------------------------------------------------------------- inputs
# Day-ahead forecasts for trading day D. In master.parquet the forecasts/fc_da
# columns already hold the latest version issued strictly before 10:15 D-1, so
# they are safe to use as they are.
FORECASTS = {
    "wind_p50": "isem_wind_meteologica_p50_fc_da_mw",
    "wind_p10": "isem_wind_meteologica_p10_fc_da_mw",
    "wind_p90": "isem_wind_meteologica_p90_fc_da_mw",
    "wind_eirgrid": "isem_wind_eirgrid_fc_da_mw",
    "demand": "isem_demand_meteologica_p50_fc_da_mw",  # EirGrid demand fc only covers ~46% at DA
}
# Daily means of these are used (they barely change within a day)
CAPACITY_FORECASTS = {
    "cap_ccgt": "isem_cap_ccgt_fc_da_mw",
    "cap_ocgt": "isem_cap_ocgt_fc_da_mw",
    "cap_chp": "isem_cap_chp_fc_da_mw",
    "cap_coal": "isem_cap_coal_fc_da_mw",
    "cap_distillate": "isem_cap_distillate_fc_da_mw",
    "cap_pumped": "isem_cap_pumped_fc_da_mw",
    "cap_dsu": "isem_cap_dsu_fc_da_mw",
}
# Interconnector import availability, summed per period (Greenlink is 0 before it went live)
IMPORT_AVAIL = [
    "isem_ewic_import_avail_fc_da_mw",
    "isem_moyle_import_avail_fc_da_mw",
    "isem_greenlink_import_avail_fc_da_mw",
]
EXPORT_AVAIL = [
    "isem_ewic_export_avail_fc_da_mw",
    "isem_moyle_export_avail_fc_da_mw",
    "isem_greenlink_export_avail_fc_da_mw",
]

# Lagged prices: (master column, lags in trading days). D-1 is the most recent
# DA auction that has cleared at the decision point.
PRICE_LAGS = {
    "isem_da": ("isem_price_da_act_eur_mwh", [1, 2, 7]),
    "gb_da": ("gb_price_da_n2ex_act_gbp_mwh", [1]),
}

# The GB day-ahead auctions (N2EX / EPEX hourly, 09:20 UK gate closure) for trading
# day D usually publish before 10:15 D-1. If that holds for your data, set this to
# True to use GB DA prices for day D itself - probably a strong input. Left off
# until the publication time is checked.
USE_GB_DA_SAME_DAY = False

# Daily values (gas, FX). The timestamp convention of these files is not confirmed
# (delivery day or trade date), so the value used for trading day D is the one held
# at 10:00 on D-2: certainly published before the decision point. Once the
# publication time is checked this can be moved to D-1 (lag 1).
DAILY = {
    "gas_nbp_da": "gb_gas_nbp_da_act_p_therm",
    "gas_nbp_wa": "gb_gas_nbp_wa_act_p_therm",
    "fx_gbp_eur": "fx_gbp_eur_act_rate",
}
DAILY_LAG_DAYS = 2
# EUA carbon: add here once pulled, e.g. "eua": "eu_carbon_eua_act_eur_t"
