import os
from pathlib import Path

import pandas as pd


os.chdir(Path(__file__).parent)

cases = ["h2a_lite", "reeds"]

sql_results_variables = [
    "site.latitude",
    "site.longitude",
    "ng_feedstock.price",
    "finance_subgroup_hydrogen.LCOH",
]
csv_results_variables = [
    "site.latitude (deg)",
    "site.longitude (deg)",
    "ng_feedstock.price (USD/MMBtu)",
    "finance_subgroup_hydrogen.LCOH (USD/kg)",
]

state_to_ng_prices_fpath = Path(__file__).parent / "state_doe_detailed_ng_costs_2022USD.csv"

ng_cost_case_cols = ["min", "max", "mean"]

ng_cost_case_cols_to_new_desc = {
    "min": "Min NG Price (1997-2024)",
    "max": "Max NG Price (1997-2024)",
    "mean": "Average NG Price (2019-2024)",
}

for case in cases:
    sql_fpath = Path(__file__).parent / case / "cases.sql"
    csv_fpath = Path(__file__).parent / case / "cases.csv"

    df = pd.read_csv(csv_fpath, index_col="Unnamed: 0")
    df = df.rename(columns={"site.latitude (deg)": "latitude", "site.longitude (deg)": "longitude"})

    state_prices = pd.read_csv(state_to_ng_prices_fpath, index_col="Unnamed: 0")
    state_prices.index.name = "STATENAME"
    state_prices = state_prices.reset_index(drop=False)
    state_prices = state_prices.rename(
        columns={"state_centroid latitude": "latitude", "state_centroid longitude": "longitude"}
    )

    # Step 1: assign state information to df
    # set the indices of both dataframes to the latitude and longitude
    state_prices = state_prices.set_index(keys=["latitude", "longitude"])
    df = df.set_index(keys=["latitude", "longitude"])

    new_cols_df = ["STATEFP", "STATENAME", "STUSPS", "NG Cost Case"]
    for new_col in new_cols_df:
        df[new_col] = [None] * len(df)

    # Loop through the sites in state_prices and assign that state information to the
    for state_col in ["STATEFP", "STATENAME", "STUSPS"]:
        for idx in state_prices.index:
            df.loc[idx, state_col] = state_prices.loc[idx][state_col]

    # Loop through the sites and find the matching NG cost case
    df = df.reset_index(drop=False)
    df = df.set_index(keys=["latitude", "longitude", "ng_feedstock.price (USD/MMBtu)"])
    for idx in state_prices.index:
        lat, lon = idx
        for ng_cost_case in ng_cost_case_cols:
            ng_price = state_prices.loc[idx, ng_cost_case]
            df.loc[(lat, lon, ng_price), "NG Cost Case"] = ng_cost_case_cols_to_new_desc[
                ng_cost_case
            ]
    df = df.reset_index(drop=False)

    df = df.rename(
        columns={
            "ng_feedstock.price (USD/MMBtu)": "NG Price (USD/MMBtu)",
            "finance_subgroup_hydrogen.LCOH (USD/kg)": "LCOH (USD/kg)",
        }
    )
    cols_to_save = [*new_cols_df, "NG Price (USD/MMBtu)", "LCOH (USD/kg)"]

    output_fpath = Path(__file__).parent / f"smr_tea_{case}_summary_results.csv"

    df[cols_to_save].to_csv(output_fpath, index=False)
