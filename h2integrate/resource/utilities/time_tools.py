from datetime import timezone, timedelta

import numpy as np
import pandas as pd

from h2integrate.resource.utilities.data_tools import separate_timeseries_and_meta_data


TIME_DATA_KEYS = ["year", "month", "day", "hour", "minute", "second"]


def is_leap_year(year):
    """Determine if a year is leap year

    Args:
        year (int): calendar year

    Returns:
        bool: True if the year is a leap year
    """
    is_leap = (year % 100 == 0 and year % 400 == 0 and year % 4 == 0) or (
        year % 4 == 0 and year % 100 != 0
    )
    return is_leap


def check_data_length(data, n_timesteps: int):
    """_summary_

    Args:
        data (dict): DataFrame-like dictionary of resource data containing
            "Month" and "Day" columns.
        n_timesteps (int): Number of timesteps in the simulation.

    Raises:
        ValueError: If the length of the data does not match ``n_timesteps``
            after leap day processing.
    """
    if isinstance(data, dict):
        _, ts_data = separate_timeseries_and_meta_data(data)
        data = pd.DataFrame(ts_data)

    data = data.rename(columns={"month": "Month", "day": "Day"})

    data_has_leap_day = int(data[data["Month"] == 2]["Day"].max()) == 29

    # Check if data is the same length as the number of timesteps
    if len(data) != n_timesteps:
        leap_day_msg = ""
        if data_has_leap_day and len(data) > n_timesteps:
            # Add extra detail to error message if error may be due to leap day
            leap_day_msg = (
                "This may be because the resource data includes a leap day. ",
                "To remove data from a leap day from resource data, please set "
                "`include_leap_day` to False.",
            )

        msg = (
            f"Resource data is not the same length as n_timesteps. "
            f"Resource data has length {len(data)}, n_timesteps is {n_timesteps}. "
            f"{leap_day_msg}"
        )
        raise ValueError(msg)


def process_leap_day(data: dict, include_leap_day: bool):
    """Process leap day data by optionally removing it and validating data length.

    Checks whether the provided resource data contains a leap day (February 29th).
    If ``include_leap_day`` is set to False in the config and the data contains a
    leap day, the leap day entries are removed. After processing, validates that
    the length of the data matches the expected number of timesteps.

    Args:
        data (dict): DataFrame-like dictionary of resource data containing
            "Month" and "Day" columns.
        include_leap_day (bool): Whether to include leap day in the resource data.
        n_timesteps (int): Number of timesteps in the simulation.

    Returns:
        dict: Processed resource data with leap day handled according to configuration.

    Raises:
        ValueError: If the length of the data does not match ``n_timesteps``
            after leap day processing.
    """

    convert_to_dict = False
    if isinstance(data, dict):
        meta_data, ts_data = separate_timeseries_and_meta_data(data)
        data = pd.DataFrame(ts_data)
        convert_to_dict = True

    case_of_time_cols = "lower" if "month" in data.columns.to_list() else "upper"
    data = data.rename(columns={"month": "Month", "day": "Day"})

    # Check if data includes leap day
    data_has_leap_day = int(data[data["Month"] == 2]["Day"].max()) == 29

    # Remove leap day if needed
    if not include_leap_day and data_has_leap_day:
        # Get index of dataframe that includes leap day
        leap_day_index = (
            data.reset_index(drop=False)
            .set_index(keys=["Month", "Day"], drop=True)
            .loc[(2, 29)]["index"]
            .to_list()
        )
        # Drop the leap day data from the dataframe
        data = data.drop(index=leap_day_index)

    if case_of_time_cols == "lower":
        data = data.rename(columns={"Month": "month", "Day": "day"})

    if convert_to_dict:
        data_out = {k: data[k].values for k in data.columns.to_list()}
        return meta_data | data_out
    return data


def add_resource_start_end_times(data: dict):
    """Add resource data start time, end time, and timestep to the resource data dictionary.

    The start and end time are represented as strings formatted as "yyyy/mm/dd hh:mm:ss (tz)"
    and the timestep is represented in seconds.

    Args:
        data (dict): dictionary of resource data

    Returns:
        data (dict): resource data dictionary with added time strings, modified in place
    """

    time_keys = ["year", "month", "day", "hour", "minute", "second"]
    time_dict = {k: data.get(k) for k in time_keys if k in data}

    # If no time information is in the resource data, return the dictionary unchanged
    if not bool(time_dict):
        return data

    df = pd.to_datetime(time_dict)

    # If theres not enough time information, return the dictionary unchanged
    if len(df) <= 1:
        return data

    start_date = df.iloc[0].strftime("%Y/%m/%d %H:%M:%S")
    end_date = df.iloc[-1].strftime("%Y/%m/%d %H:%M:%S")

    # Get resource time interval
    dt = df.iloc[1] - df.iloc[0]

    # Get timezone string
    tz_utc_offset = timedelta(hours=data.get("data_tz", 0))
    tz = timezone(offset=tz_utc_offset)
    tz_str = str(tz).replace("UTC", "").replace(":", "")
    if tz_str == "":
        tz_str = "+0000"

    # Create dictionary of time information with dt in seconds
    time_start_end_info = {
        "start_time": f"{start_date} ({tz_str})",
        "end_time": f"{end_date} ({tz_str})",
        "dt": dt.seconds,
    }

    # Update resource data with time information
    data.update(time_start_end_info)

    return data


def get_number_of_resource_years_needed(dt: int, n_timesteps: int, include_leap: bool):
    """Get the number of years required to get n_timesteps worth of resource data

    Args:
        dt (int): number of seconds in a timesteps
        n_timesteps (int): number of timesteps in the simulation
        include_leap (bool): whether to include leap days or not.

    Returns:
        int: number of years needed to get n_timesteps worth of resource data
    """

    # Get the number of hours in the simulation
    hours_simulated = (dt / 3600) * n_timesteps

    if hours_simulated % 8760 == 0:
        # using multiples of 8760, easy to calc number of years needed
        n_years_needed = hours_simulated // 8760
        return int(n_years_needed)

    # check if remainder is multiple of 24, indicating leap days
    remainder_hrs = hours_simulated % 8760
    if remainder_hrs % 24 == 0 and include_leap:
        # remaining hours is divisible by 24 and including leap-day
        n_leap_years = np.min([remainder_hrs // 24, hours_simulated // 8760])
        # number of hours from non-leap years
        n_hrs_leap_years = n_leap_years * (8760 + 24)
        n_hrs_non_leap = hours_simulated - n_hrs_leap_years
        if n_hrs_non_leap % 8760 == 0:
            n_years_needed = n_leap_years + (n_hrs_non_leap // 8760)
        else:
            # need an extra year
            n_years_needed = n_leap_years + (n_hrs_non_leap // 8760) + 1
        return n_years_needed
    return int((hours_simulated // 8760) + 1)


def get_future_valid_resource_years(resource_config, resource_starting_year, dt, n_timesteps):
    # functionalized-version of `_get_resource_years()` in resource_base.py
    resource_year_validator = type(resource_config.__attrs_attrs__.resource_year.validator).__name__
    if resource_year_validator == "_InValidator":
        # to accomodate tmy solar resource models
        year_options = resource_config.__attrs_attrs__.resource_year.validator.options
        if isinstance(resource_starting_year, str):
            # resource_year is formatted like `tmy-2020`
            resource_year_type, resource_year = resource_starting_year.split("-")
            resource_base_year = int(resource_year)
        else:
            # resource_year is just the year, get the "type" from the config (like tmy or tgy)
            resource_year_type, _ = resource_config.resource_year.split("-")
            resource_base_year = int(resource_starting_year)

        future_years = sorted(
            [
                int(yr.split("-")[-1])
                for yr in year_options
                if (f"{resource_year_type}-" in yr) and int(yr.split("-")[-1]) >= resource_base_year
            ]
        )

    else:
        resource_base_year = int(resource_starting_year)
        for validator in resource_config.__attrs_attrs__.resource_year.validator._validators:
            if "<" in validator.compare_op:
                last_available_yr = (
                    validator.bound if validator.compare_op == "<=" else int(validator.bound - 1)
                )

        future_years = np.arange(resource_base_year, last_available_yr + 1, 1).astype(int).tolist()

    if resource_config.include_leap_day:
        hours_per_simulation_year = [8784 if is_leap_year(y) else 8760 for y in future_years]
    else:
        hours_per_simulation_year = [8760] * len(future_years)

    # Get the maximum number of hours available in the resource years
    # following resource_start_year
    future_hours_available = int(sum(hours_per_simulation_year))

    # Get the number of hours in the simulation
    hours_simulated = (dt / 3600) * n_timesteps

    if future_hours_available < hours_simulated:
        msg = f"Not enough future resource years for simulation of {hours_simulated} hours"
        raise ValueError(msg)

    cumulative_hrs = np.cumsum(hours_per_simulation_year)

    # Get the last resource year needed to get enough resource data for n_timesteps
    last_resource_year = [y for y, h in zip(future_years, cumulative_hrs) if h >= hours_simulated][
        0
    ]

    resource_years = np.arange(resource_base_year, last_resource_year + 1, 1).astype(int).tolist()
    if resource_year_validator == "_InValidator":
        # Using TMY data, turn resource year into strings again
        resource_years = [f"{resource_year_type}-{int(y)}" for y in resource_years]
    return sorted(resource_years)

TIME_COLUMN_KEYS = ["year", "month", "day", "hour", "minute", "second"]


def _is_timeseries_value(value):
    """Return True if ``value`` is an array-like of numeric timeseries data."""
    return isinstance(value, np.ndarray | list | tuple) and not isinstance(value, str | bytes)



def _regenerate_time_columns_at_dt(
    data, start_timestamp, dt_seconds, n, present_time_keys, exclude_leap_day=False
):
    """Regenerate time columns as ``n`` steps of ``dt_seconds`` starting at a timestamp.

    When ``exclude_leap_day`` is True, February 29 is skipped so the regenerated
    calendar keeps the leap day excluded even at the new timestep (extra steps are
    generated to make up for the skipped timestamps).
    """
    freq = pd.Timedelta(seconds=dt_seconds)
    if exclude_leap_day:
        periods = n
        new_index = pd.date_range(start=start_timestamp, periods=periods, freq=freq)
        new_index = new_index[~((new_index.month == 2) & (new_index.day == 29))]
        # Generate additional steps until enough non-leap-day timestamps are available
        while len(new_index) < n:
            periods += (n - len(new_index)) + 1
            new_index = pd.date_range(start=start_timestamp, periods=periods, freq=freq)
            new_index = new_index[~((new_index.month == 2) & (new_index.day == 29))]
        new_index = new_index[:n]
    else:
        new_index = pd.date_range(start=start_timestamp, periods=n, freq=freq)
    field_map = {
        "year": new_index.year,
        "month": new_index.month,
        "day": new_index.day,
        "hour": new_index.hour,
        "minute": new_index.minute,
        "second": new_index.second,
    }
    for k in present_time_keys:
        data[k] = np.asarray(field_map[k], dtype=float)
    return data


def resample_resource_data_to_dt(
    data: dict,
    target_dt,
    upsample_method: str = "time",
    downsample_method: str = "mean",
):
    """Resample resource timeseries from its native timestep to ``target_dt``.

    Resampling is driven by the actual time span of the data (its native timestep,
    inferred from the time columns), not by the number of timesteps. When the
    simulation timestep is smaller than the native timestep the data is upsampled
    (finer resolution) using :meth:`pandas.DataFrame.interpolate`; when it is larger
    the data is downsampled (coarser resolution) using
    :meth:`pandas.core.resample.Resampler.agg`. Time columns are regenerated at
    ``target_dt`` and scalar metadata is left unchanged.

    Resampling operates on the samples as an evenly spaced sequence at the native
    timestep. Resource data may have non-contiguous calendar timestamps (for example
    when a leap day is removed to keep a clean annual length), so a contiguous
    synthetic time axis at the native timestep is used for the resampling itself and
    the calendar time columns are regenerated afterward.

    Args:
        data (dict): resource data dictionary with timeseries arrays and time columns.
        target_dt (int | float): desired simulation timestep in seconds.
        upsample_method (str): interpolation method passed to
            :meth:`pandas.DataFrame.interpolate` when upsampling. Defaults to ``"time"``
            (linear interpolation that respects the sample spacing).
        downsample_method (str): aggregation passed to
            :meth:`pandas.core.resample.Resampler.agg` when downsampling. Defaults to
            ``"mean"``.

    Returns:
        dict: resource data resampled to ``target_dt``.
    """
    if not isinstance(data, dict) or not target_dt:
        return data

    present_time_keys = [k for k in TIME_COLUMN_KEYS if k in data]
    if not present_time_keys:
        # Without time columns the native timestep cannot be determined, so the data
        # cannot be resampled to the requested timestep.
        msg = (
            "Cannot resample resource data to the simulation timestep because the data "
            "has no time columns (year/month/day/hour/minute) to determine its native "
            "timestep. Provide resource data that includes time information."
        )
        raise ValueError(msg)

    assembly = {k: np.asarray(data[k]).astype(int) for k in present_time_keys}
    calendar_index = pd.DatetimeIndex(pd.to_datetime(assembly))
    if len(calendar_index) < 2:
        return data

    # Native timestep is taken from the first two samples so that a calendar gap
    # (such as a removed leap day) does not distort it.
    native_dt = (calendar_index[1] - calendar_index[0]).total_seconds()
    if native_dt <= 0:
        msg = (
            "Cannot resample resource data: the native timestep derived from the data's "
            "time columns is non-positive. Ensure the resource data has valid, strictly "
            "increasing timestamps."
        )
        raise ValueError(msg)

    # Nothing to do if the native timestep already matches the target
    if abs(native_dt - float(target_dt)) < 1e-6:
        return data

    # Detect whether the source data has a leap day removed so the regenerated
    # calendar keeps February 29 excluded at the new timestep.
    has_feb29 = bool(((calendar_index.month == 2) & (calendar_index.day == 29)).any())
    spans_leap_year = any(is_leap_year(int(y)) for y in np.unique(calendar_index.year.to_numpy()))
    exclude_leap_day = spans_leap_year and not has_feb29

    native_len = len(calendar_index)
    target_n = int(round(native_len * native_dt / float(target_dt)))
    if target_n < 1:
        msg = (
            f"Cannot resample resource data to a timestep of {target_dt} s: it is larger "
            f"than the total time span of the data ({native_len} samples at {native_dt} s "
            f"= {native_len * native_dt} s), so resampling would produce no timesteps. Use "
            "a smaller timestep or provide more resource data."
        )
        raise ValueError(msg)

    target_freq = pd.Timedelta(seconds=float(target_dt))
    # Use a contiguous synthetic axis anchored at the data's first timestamp so that
    # resampling is based on the evenly spaced sample sequence rather than the
    # (possibly gapped) calendar timestamps. ``pd.date_range`` is always contiguous,
    # so this avoids the gaps a removed leap day would otherwise introduce.
    start = calendar_index[0]
    native_index = pd.date_range(
        start=start, periods=native_len, freq=pd.Timedelta(seconds=native_dt)
    )
    target_index = pd.date_range(start=start, periods=target_n, freq=target_freq)

    # Only the numeric timeseries columns are resampled; time columns are regenerated
    data_keys = [
        k
        for k in data
        if k not in present_time_keys
        and _is_timeseries_value(data[k])
        and len(data[k]) == native_len
    ]
    frame = pd.DataFrame(
        {k: np.asarray(data[k], dtype=float) for k in data_keys}, index=native_index
    )

    if native_dt > float(target_dt):
        # Upsample: interpolate onto the (finer) target grid
        union_index = frame.index.union(target_index)
        resampled_frame = (
            frame.reindex(union_index).interpolate(method=upsample_method).reindex(target_index)
        )
    else:
        # Downsample: aggregate native samples within each (coarser) target interval
        resampled_frame = (
            frame.resample(target_freq, origin="start").agg(downsample_method).reindex(target_index)
        )

    # Fill any residual NaNs at the grid edges introduced by reindexing
    resampled_frame = resampled_frame.ffill().bfill()

    resampled = dict(data)
    for k in data_keys:
        resampled[k] = resampled_frame[k].to_numpy()

    # Regenerate calendar time columns at the target timestep starting from the
    # original first timestamp, keeping any removed leap day excluded.
    resampled = _regenerate_time_columns_at_dt(
        resampled,
        calendar_index[0],
        float(target_dt),
        target_n,
        present_time_keys,
        exclude_leap_day,
    )
    return resampled

