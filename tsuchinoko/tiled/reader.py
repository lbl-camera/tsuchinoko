"""Read measurement data from a Tiled run's primary stream."""

from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger


class TiledReader:
    """Reads measurements from Tiled, tracking position for incremental reads."""

    def __init__(self, tiled_client: Any, run_uid: str, motor_names: list[str],
                 detector_name: str, default_variance: float | None = None) -> None:
        self._client = tiled_client
        self._run_uid = run_uid
        self._motor_names = motor_names
        self._detector_name = detector_name
        self._default_variance = default_variance
        self._rows_read = 0
        self._seen_seq: set[int] = set()  # seq_nums ingested; read by seq, not row position

    def read_new(self) -> list[tuple]:
        """Read rows added since last call. Returns list of (pos, val, var, metrics)."""
        try:
            run = self._client[self._run_uid]
            if hasattr(run, "refresh"):
                run.refresh()
            primary = run["primary"]
        except (KeyError, Exception) as e:
            logger.warning(f"Cannot read primary stream: {e}")
            return []

        # Read the stream's event table in one HTTP round-trip. The internal
        # table (unlike primary.read(), which drops it) carries seq_num, which
        # is the only reliable event order: Tiled's table storage does not
        # guarantee row order, and rows can come back in a different order
        # than they were appended (run 6a60e6fb: seqs 62-77 came back as all
        # evens then all odds). Slicing by row position then re-reads one
        # event and skips another, so track seen seq_nums instead.
        cols = self._read_columns(primary)
        if cols is None or self._detector_name not in cols:
            return []
        missing_motors = [m for m in self._motor_names if m not in cols]
        if missing_motors:
            logger.warning(f"Motor keys missing from stream: {missing_motors}")
            return []

        detector_data = np.asarray(cols[self._detector_name])
        total_rows = len(detector_data)
        if "seq_num" in cols:
            seq = np.asarray(cols["seq_num"]).astype(np.int64)
            new_idx = np.array(
                [i for i, s in enumerate(seq) if int(s) not in self._seen_seq], dtype=np.int64
            )
            new_idx = new_idx[np.argsort(seq[new_idx], kind="stable")]
        else:  # no seq_num (e.g. array-only streams): previous positional behaviour
            logger.debug("Primary stream has no seq_num; reading by row position")
            seq = np.arange(1, total_rows + 1, dtype=np.int64)
            new_idx = np.arange(self._rows_read, total_rows, dtype=np.int64)
        if new_idx.size == 0:
            return []

        motor_arrays = [np.asarray(cols[name]) for name in self._motor_names]
        measurements = []
        for i in new_idx:
            position = tuple(float(arr[i]) for arr in motor_arrays)
            value = float(detector_data[i])
            measurements.append((position, value, self._default_variance, {}))

        self._seen_seq.update(int(s) for s in seq[new_idx])
        self._rows_read = total_rows
        logger.info(
            f"Read {len(measurements)} new measurements (total: {total_rows}, "
            f"through seq {int(seq[new_idx[-1]])})"
        )
        return measurements

    @staticmethod
    def _read_columns(primary: Any) -> dict[str, Any] | None:
        """Return {column: values} for the primary stream, including seq_num if possible."""
        try:
            df = primary.base["internal"].read()  # V3 event stream: one table with seq_num
            return {c: df[c].to_numpy() for c in df.columns}
        except Exception as e:  # noqa: BLE001 - older layouts: fall back to the xarray facet
            logger.debug(f"Internal table read failed ({e}); using primary.read()")
        try:
            ds = primary.read()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Cannot read primary stream: {e}")
            return None
        return {name: ds[name].values for name in ds.variables}
