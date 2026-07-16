#!/usr/bin/env python3
"""Resample Scenario 23 measured 64-beam power vectors to 80 ms SSB bursts.

The script keeps the measured DeepSense beam codebook separate from the
synthetic UPA codebook.  Each output burst contains both an all-64 baseline
configuration and a measured top-8 configuration for OAI ``nr_pbchsim``.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


# ------------------------------ 固定实验配置 ------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent  # 脚本目录，同时作为输出目录
DATASET_DIR = SCRIPT_DIR / "uav_gps_beam" / "scenario23_dev"  # Scenario 23 数据目录
MAIN_OUTPUT_PATH = SCRIPT_DIR / "scenario23_ssb_bursts_measured_mmwave.csv"  # 完整逐 burst 输出
PBCHSIM_OUTPUT_PATH = SCRIPT_DIR / "scenario23_pbchsim_measured_args.csv"  # 紧凑 pbchsim 参数输出
STATISTICS_OUTPUT_PATH = SCRIPT_DIR / "scenario23_measured_beam_statistics.csv"  # 64 波束汇总统计

SSB_PERIOD_MS = 80.0  # 相邻 SSB burst set 的固定周期
MAX_INTERPOLATION_GAP_S = 0.5  # 超过该时间缺口时禁止跨越插值
GNB_HEIGHT_M = 1.5  # 原 Unit 1 相控阵对地高度
NUM_BEAMS = 64  # DeepSense 实测接收码本的波束数
TOP_K = 8  # 后续算法对照组保留的候选波束数
MIN_BEAM_GAIN_DB = -60.0  # 提供给 pbchsim 的相对增益下限
ALL64_BITMAP = (1 << NUM_BEAMS) - 1  # 激活全部 64 个 SSB 的位图
PACKED_TOP8_BITMAP = (1 << TOP_K) - 1  # 把预测波束压紧映射到 SSB position 0..7
PBCHSIM_NUMEROLOGY = 3  # OAI 中令 Lmax=64 的 FR2 numerology
WGS84_A_M = 6_378_137.0  # WGS84 长半轴，单位 m
WGS84_E2 = 6.69437999014e-3  # WGS84 第一偏心率平方


@dataclass(frozen=True)
class SourceSample:
    """One synchronized source sample with its complete measured power vector."""

    index: int  # Scenario 23 全局样本编号
    sequence_index: int  # 原始采集序列编号
    utc_seconds: float  # 跨午夜展开后的 UTC 秒数
    latitude_deg: float  # UAV 纬度
    longitude_deg: float  # UAV 经度
    height_m: float  # UAV 对地高度，按 m 解释
    measured_power: np.ndarray  # 64 维实测接收功率，索引 0..63
    best_beam_1based: int  # DeepSense 原始最佳 beam index，范围 1..64


def read_scalar(path: Path) -> float:
    """Read one scalar modality file."""

    return float(path.read_text(encoding="utf-8").strip())


def read_gps(path: Path) -> tuple[float, float]:
    """Read latitude and longitude from a two-line GPS file."""

    values = path.read_text(encoding="utf-8").split()
    if len(values) < 2:
        raise ValueError(f"GPS file must contain latitude and longitude: {path}")
    return float(values[0]), float(values[1])


def resolve_dataset_path(csv_path: str) -> Path:
    """Resolve one relative path stored in scenario23.csv."""

    normalized = csv_path.strip().replace("\\", "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    return DATASET_DIR / normalized


def parse_utc_seconds(timestamp: str) -> float:
    """Convert ['HH-MM-SS-ms'] to seconds of day."""

    parts = [int(value) for value in re.findall(r"\d+", timestamp)]
    if len(parts) != 4:
        raise ValueError(f"Unsupported timestamp: {timestamp!r}")
    hour, minute, second, millisecond = parts
    return hour * 3600.0 + minute * 60.0 + second + millisecond / 1000.0


def read_measured_power(path: Path) -> np.ndarray:
    """Read and validate one 64 x 1 measured received-power vector."""

    values = np.atleast_1d(np.loadtxt(path, dtype=float))
    if values.shape != (NUM_BEAMS,):
        raise ValueError(f"Expected {NUM_BEAMS} powers in {path}, got {values.shape}")
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"Power vector must contain finite positive values: {path}")
    return values


def load_scenario23() -> tuple[list[SourceSample], float, float]:
    """Load synchronized GPS, height, and all measured mmWave vectors."""

    scenario_csv = DATASET_DIR / "scenario23.csv"
    unit1_gps = DATASET_DIR / "unit1" / "GPS_data" / "gps_location.txt"
    if not scenario_csv.is_file() or not unit1_gps.is_file():
        raise FileNotFoundError(f"Scenario 23 is incomplete under {DATASET_DIR}")

    gnb_latitude_deg, gnb_longitude_deg = read_gps(unit1_gps)
    samples: list[SourceSample] = []
    day_offset_s = 0.0
    previous_utc_seconds: float | None = None

    with scenario_csv.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            utc_seconds = parse_utc_seconds(row["time_stamp[UTC]"]) + day_offset_s
            if previous_utc_seconds is not None and utc_seconds < previous_utc_seconds - 43_200.0:
                day_offset_s += 86_400.0
                utc_seconds += 86_400.0
            previous_utc_seconds = utc_seconds

            latitude_deg, longitude_deg = read_gps(resolve_dataset_path(row["unit2_loc"]))
            measured_power = read_measured_power(resolve_dataset_path(row["unit1_pwr_60ghz"]))
            best_beam_1based = int(row["unit1_beam_index"])
            measured_best_1based = int(np.argmax(measured_power)) + 1
            if best_beam_1based != measured_best_1based:
                raise ValueError(
                    f"Sample {row['index']} label {best_beam_1based} does not match "
                    f"measured argmax {measured_best_1based}"
                )

            samples.append(
                SourceSample(
                    index=int(row["index"]),
                    sequence_index=int(row["seq_index"]),
                    utc_seconds=utc_seconds,
                    latitude_deg=latitude_deg,
                    longitude_deg=longitude_deg,
                    height_m=read_scalar(resolve_dataset_path(row["unit2_height"])),
                    measured_power=measured_power,
                    best_beam_1based=best_beam_1based,
                )
            )

    if not samples:
        raise ValueError(f"No source samples found in {scenario_csv}")
    return samples, gnb_latitude_deg, gnb_longitude_deg


def geodetic_surface_to_east_north(
    latitude_deg: np.ndarray,
    longitude_deg: np.ndarray,
    origin_latitude_deg: float,
    origin_longitude_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert WGS84 latitude/longitude to local East and North coordinates."""

    latitude_rad = np.radians(latitude_deg)
    longitude_rad = np.radians(longitude_deg)
    sin_latitude = np.sin(latitude_rad)
    prime_vertical_radius = WGS84_A_M / np.sqrt(1.0 - WGS84_E2 * sin_latitude**2)
    ecef_x = prime_vertical_radius * np.cos(latitude_rad) * np.cos(longitude_rad)
    ecef_y = prime_vertical_radius * np.cos(latitude_rad) * np.sin(longitude_rad)
    ecef_z = prime_vertical_radius * (1.0 - WGS84_E2) * sin_latitude

    origin_latitude_rad = math.radians(origin_latitude_deg)
    origin_longitude_rad = math.radians(origin_longitude_deg)
    origin_radius = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * math.sin(origin_latitude_rad) ** 2)
    origin_x = origin_radius * math.cos(origin_latitude_rad) * math.cos(origin_longitude_rad)
    origin_y = origin_radius * math.cos(origin_latitude_rad) * math.sin(origin_longitude_rad)
    origin_z = origin_radius * (1.0 - WGS84_E2) * math.sin(origin_latitude_rad)

    delta_x = ecef_x - origin_x
    delta_y = ecef_y - origin_y
    delta_z = ecef_z - origin_z
    east_m = -math.sin(origin_longitude_rad) * delta_x + math.cos(origin_longitude_rad) * delta_y
    north_m = (
        -math.sin(origin_latitude_rad) * math.cos(origin_longitude_rad) * delta_x
        - math.sin(origin_latitude_rad) * math.sin(origin_longitude_rad) * delta_y
        + math.cos(origin_latitude_rad) * delta_z
    )
    return east_m, north_m


def split_source_segments(samples: Sequence[SourceSample]) -> list[list[SourceSample]]:
    """Split at sequence changes, non-monotonic time, and gaps over 0.5 s."""

    segments: list[list[SourceSample]] = []
    current: list[SourceSample] = []
    for sample in samples:
        if current:
            previous = current[-1]
            delta_time_s = sample.utc_seconds - previous.utc_seconds
            if (
                sample.sequence_index != previous.sequence_index
                or delta_time_s <= 0.0
                or delta_time_s > MAX_INTERPOLATION_GAP_S
            ):
                segments.append(current)
                current = []
        current.append(sample)
    if current:
        segments.append(current)
    return segments


def interpolate_segment(
    segment: Sequence[SourceSample], global_time_origin_s: float
) -> dict[str, np.ndarray]:
    """Interpolate geometry and every one of the 64 power time series."""

    period_s = SSB_PERIOD_MS / 1000.0
    source_time_s = np.array([sample.utc_seconds for sample in segment], dtype=float)
    if len(segment) == 1:
        grid_index = round((source_time_s[0] - global_time_origin_s) / period_s)
        burst_time_s = np.array([global_time_origin_s + grid_index * period_s])
        left_index = np.array([0], dtype=int)
        right_index = np.array([0], dtype=int)
        interpolation_fraction = np.array([0.0])
        source_gap_s = np.array([0.0])
    else:
        first_grid_index = math.ceil((source_time_s[0] - global_time_origin_s) / period_s - 1e-9)
        last_grid_index = math.floor((source_time_s[-1] - global_time_origin_s) / period_s + 1e-9)
        if last_grid_index < first_grid_index:
            grid_index = round((source_time_s.mean() - global_time_origin_s) / period_s)
            burst_time_s = np.array([global_time_origin_s + grid_index * period_s])
        else:
            burst_time_s = global_time_origin_s + np.arange(
                first_grid_index, last_grid_index + 1, dtype=float
            ) * period_s
        right_index = np.searchsorted(source_time_s, burst_time_s, side="right")
        right_index = np.clip(right_index, 1, len(segment) - 1)
        left_index = right_index - 1
        source_gap_s = source_time_s[right_index] - source_time_s[left_index]
        interpolation_fraction = np.divide(
            burst_time_s - source_time_s[left_index],
            source_gap_s,
            out=np.zeros_like(burst_time_s),
            where=source_gap_s > 0.0,
        )

    nearest_index = np.where(interpolation_fraction <= 0.5, left_index, right_index)

    def interpolate_scalar(attribute: str) -> np.ndarray:
        source_values = np.array([getattr(sample, attribute) for sample in segment], dtype=float)
        if len(segment) == 1:
            return source_values.copy()
        return np.interp(burst_time_s, source_time_s, source_values)

    source_power = np.stack([sample.measured_power for sample in segment])
    if len(segment) == 1:
        measured_power = source_power.copy()
    else:
        fraction = interpolation_fraction[:, None]
        measured_power = source_power[left_index] * (1.0 - fraction) + source_power[right_index] * fraction

    return {
        "time_s": burst_time_s,
        "latitude_deg": interpolate_scalar("latitude_deg"),
        "longitude_deg": interpolate_scalar("longitude_deg"),
        "height_m": interpolate_scalar("height_m"),
        "measured_power": measured_power,
        "source_left_index": np.array([segment[index].index for index in left_index], dtype=int),
        "source_right_index": np.array([segment[index].index for index in right_index], dtype=int),
        "source_gap_s": source_gap_s,
        "interpolation_fraction": interpolation_fraction,
        "nearest_source_best_beam_1based": np.array(
            [segment[index].best_beam_1based for index in nearest_index], dtype=int
        ),
    }


def format_utc_timestamp(utc_seconds: float) -> str:
    """Format seconds as HH-MM-SS-ms."""

    total_milliseconds = int(round((utc_seconds % 86_400.0) * 1000.0)) % 86_400_000
    hour, remainder = divmod(total_milliseconds, 3_600_000)
    minute, remainder = divmod(remainder, 60_000)
    second, millisecond = divmod(remainder, 1000)
    return f"{hour:02d}-{minute:02d}-{second:02d}-{millisecond:03d}"


def bitmap_hex(indices: np.ndarray) -> str:
    """Build the 64-bit pbchsim SSB bitmap for a set of zero-based indices."""

    bitmap = 0
    for index in indices:
        bitmap |= 1 << int(index)
    return f"0x{bitmap:016x}"


def beam_gain_argument(indices: np.ndarray, gains_db: np.ndarray) -> str:
    """Build pbchsim's comma-separated SSB_INDEX:GAIN_DB argument."""

    return ",".join(f"{int(index)}:{gains_db[int(index)]:.3f}" for index in indices)


def top_columns() -> list[str]:
    """Return per-rank top-8 output column names."""

    columns: list[str] = []
    for rank in range(1, TOP_K + 1):
        columns.extend(
            [
                f"top{rank}_dataset_beam_1based",
                f"top{rank}_ssb_index_0based",
                f"top{rank}_gain_db",
            ]
        )
    return columns


def main_output_header() -> list[str]:
    """Return the complete measured-burst CSV schema."""

    fixed_columns = [
        "burst_id",
        "sequence_index",
        "segment_index",
        "relative_time_s",
        "utc_seconds_unwrapped",
        "utc_timestamp",
        "source_left_index",
        "source_right_index",
        "source_gap_s",
        "interpolation_fraction",
        "latitude_deg",
        "longitude_deg",
        "uav_height_m",
        "x_east_m",
        "y_up_m",
        "z_north_m",
        "range_horizontal_m",
        "range_3d_m",
        "azimuth_deg",
        "elevation_deg",
        "front_angle_x_to_y_deg",
        "nearest_source_best_beam_1based",
        "interpolated_best_beam_1based",
        "interpolated_best_ssb_index_0based",
        "power_p10_raw",
        "top1_to_p10_db",
        "top1_to_top2_db",
        "ssb_period_ms",
        "gnb_latitude_deg",
        "gnb_longitude_deg",
        "gnb_height_m",
        "all64_ssb_bitmap_hex",
        "all64_beam_gain_arg",
        "top8_ssb_bitmap_hex",
        "top8_beam_gain_arg",
        "packed_top8_ssb_bitmap_hex",
        "packed_top8_beam_gain_arg",
        "packed_top8_position_to_beam_map",
    ]
    raw_power_columns = [f"mmwave_power_{index + 1:02d}_raw" for index in range(NUM_BEAMS)]
    gain_columns = [f"beam_gain_{index:02d}_db" for index in range(NUM_BEAMS)]
    return fixed_columns + top_columns() + raw_power_columns + gain_columns


def compact_output_header() -> list[str]:
    """Return the compact pbchsim-argument CSV schema."""

    return [
        "burst_id",
        "sequence_index",
        "segment_index",
        "relative_time_s",
        "utc_timestamp",
        "range_3d_m",
        "azimuth_deg",
        "elevation_deg",
        "interpolated_best_beam_1based",
        "interpolated_best_ssb_index_0based",
        *top_columns(),
        "all64_ssb_bitmap_hex",
        "all64_beam_gain_arg",
        "all64_pbchsim_args",
        "top8_ssb_bitmap_hex",
        "top8_beam_gain_arg",
        "top8_pbchsim_args",
        "packed_top8_ssb_bitmap_hex",
        "packed_top8_beam_gain_arg",
        "packed_top8_position_to_beam_map",
        "packed_top8_pbchsim_args",
    ]


def write_outputs(
    samples: Sequence[SourceSample],
    gnb_latitude_deg: float,
    gnb_longitude_deg: float,
) -> dict[str, float]:
    """Generate complete, compact, and aggregate measured-beam outputs."""

    segments = split_source_segments(samples)
    global_time_origin_s = samples[0].utc_seconds
    all_indices = np.arange(NUM_BEAMS, dtype=int)
    all64_bitmap_hex = f"0x{ALL64_BITMAP:016x}"
    packed_top8_bitmap_hex = f"0x{PACKED_TOP8_BITMAP:016x}"

    top1_count = np.zeros(NUM_BEAMS, dtype=np.int64)
    top8_count = np.zeros(NUM_BEAMS, dtype=np.int64)
    power_sum = np.zeros(NUM_BEAMS, dtype=float)
    gain_sum = np.zeros(NUM_BEAMS, dtype=float)
    rank_sum = np.zeros(NUM_BEAMS, dtype=float)
    top8_rank_sum = np.zeros(NUM_BEAMS, dtype=float)
    top1_entry_count = np.zeros(NUM_BEAMS, dtype=np.int64)
    longest_top1_run = np.zeros(NUM_BEAMS, dtype=np.int64)
    total_transitions = 0
    total_top1_runs = 0
    burst_id = 0

    with (
        MAIN_OUTPUT_PATH.open("w", encoding="utf-8", newline="") as main_file,
        PBCHSIM_OUTPUT_PATH.open("w", encoding="utf-8", newline="") as compact_file,
    ):
        main_writer = csv.writer(main_file)
        compact_writer = csv.writer(compact_file)
        main_writer.writerow(main_output_header())
        compact_writer.writerow(compact_output_header())

        for segment_index, segment in enumerate(segments):
            data = interpolate_segment(segment, global_time_origin_s)
            east_m, north_m = geodetic_surface_to_east_north(
                data["latitude_deg"],
                data["longitude_deg"],
                gnb_latitude_deg,
                gnb_longitude_deg,
            )
            up_m = data["height_m"] - GNB_HEIGHT_M
            horizontal_range_m = np.hypot(east_m, north_m)
            range_3d_m = np.sqrt(horizontal_range_m**2 + up_m**2)
            azimuth_deg = np.mod(np.degrees(np.arctan2(east_m, north_m)), 360.0)
            elevation_deg = np.degrees(np.arctan2(up_m, np.maximum(horizontal_range_m, 1e-12)))
            front_angle_deg = np.degrees(np.arctan2(up_m, east_m))

            measured_power = data["measured_power"]
            rank_order = np.argsort(-measured_power, axis=1, kind="stable")
            rank_position = np.argsort(rank_order, axis=1, kind="stable") + 1
            top8_indices = rank_order[:, :TOP_K]
            best_indices = top8_indices[:, 0]
            best_power = measured_power[np.arange(len(measured_power)), best_indices]
            gains_db = 10.0 * np.log10(measured_power / best_power[:, None])
            gains_db = np.maximum(gains_db, MIN_BEAM_GAIN_DB)
            power_p10 = np.percentile(measured_power, 10.0, axis=1)
            top1_to_p10_db = 10.0 * np.log10(best_power / power_p10)
            top1_to_top2_db = 10.0 * np.log10(
                best_power / measured_power[np.arange(len(measured_power)), top8_indices[:, 1]]
            )

            top1_count += np.bincount(best_indices, minlength=NUM_BEAMS)
            top8_count += np.bincount(top8_indices.reshape(-1), minlength=NUM_BEAMS)
            power_sum += np.sum(measured_power, axis=0)
            gain_sum += np.sum(gains_db, axis=0)
            rank_sum += np.sum(rank_position, axis=0)
            for rank in range(TOP_K):
                np.add.at(top8_rank_sum, top8_indices[:, rank], rank + 1)

            run_start = 0
            for local_index in range(1, len(best_indices) + 1):
                if local_index == len(best_indices) or best_indices[local_index] != best_indices[run_start]:
                    beam_index = int(best_indices[run_start])
                    run_length = local_index - run_start
                    top1_entry_count[beam_index] += 1
                    longest_top1_run[beam_index] = max(longest_top1_run[beam_index], run_length)
                    total_top1_runs += 1
                    if local_index < len(best_indices):
                        total_transitions += 1
                    run_start = local_index

            for local_index in range(len(measured_power)):
                top8 = top8_indices[local_index]
                top_values: list[object] = []
                for rank in range(TOP_K):
                    ssb_index = int(top8[rank])
                    top_values.extend(
                        [
                            ssb_index + 1,
                            ssb_index,
                            f"{gains_db[local_index, ssb_index]:.6f}",
                        ]
                    )

                all_gain_arg = beam_gain_argument(all_indices, gains_db[local_index])
                top8_gain_arg = beam_gain_argument(top8, gains_db[local_index])
                top8_bitmap = bitmap_hex(top8)
                packed_positions = np.arange(TOP_K, dtype=int)
                packed_gains_db = gains_db[local_index, top8]
                packed_top8_gain_arg = ",".join(
                    f"{position}:{packed_gains_db[position]:.3f}" for position in packed_positions
                )
                packed_top8_map = ",".join(
                    f"{position}:{int(top8[position])}" for position in packed_positions
                )
                all64_pbchsim_args = (
                    f'-m {PBCHSIM_NUMEROLOGY} -M {all64_bitmap_hex} -B "{all_gain_arg}"'
                )
                top8_pbchsim_args = (
                    f'-m {PBCHSIM_NUMEROLOGY} -M {top8_bitmap} -B "{top8_gain_arg}"'
                )
                packed_top8_pbchsim_args = (
                    f'-m {PBCHSIM_NUMEROLOGY} -M {packed_top8_bitmap_hex} '
                    f'-B "{packed_top8_gain_arg}"'
                )
                interpolated_best = int(best_indices[local_index])

                fixed_values: list[object] = [
                    burst_id,
                    segment[0].sequence_index,
                    segment_index,
                    f"{data['time_s'][local_index] - global_time_origin_s:.6f}",
                    f"{data['time_s'][local_index]:.6f}",
                    format_utc_timestamp(data["time_s"][local_index]),
                    int(data["source_left_index"][local_index]),
                    int(data["source_right_index"][local_index]),
                    f"{data['source_gap_s'][local_index]:.6f}",
                    f"{data['interpolation_fraction'][local_index]:.6f}",
                    f"{data['latitude_deg'][local_index]:.10f}",
                    f"{data['longitude_deg'][local_index]:.10f}",
                    f"{data['height_m'][local_index]:.6f}",
                    f"{east_m[local_index]:.6f}",
                    f"{up_m[local_index]:.6f}",
                    f"{north_m[local_index]:.6f}",
                    f"{horizontal_range_m[local_index]:.6f}",
                    f"{range_3d_m[local_index]:.6f}",
                    f"{azimuth_deg[local_index]:.6f}",
                    f"{elevation_deg[local_index]:.6f}",
                    f"{front_angle_deg[local_index]:.6f}",
                    int(data["nearest_source_best_beam_1based"][local_index]),
                    interpolated_best + 1,
                    interpolated_best,
                    f"{power_p10[local_index]:.9e}",
                    f"{top1_to_p10_db[local_index]:.6f}",
                    f"{top1_to_top2_db[local_index]:.6f}",
                    f"{SSB_PERIOD_MS:.1f}",
                    f"{gnb_latitude_deg:.10f}",
                    f"{gnb_longitude_deg:.10f}",
                    f"{GNB_HEIGHT_M:.3f}",
                    all64_bitmap_hex,
                    all_gain_arg,
                    top8_bitmap,
                    top8_gain_arg,
                    packed_top8_bitmap_hex,
                    packed_top8_gain_arg,
                    packed_top8_map,
                ]
                raw_values = [f"{value:.9e}" for value in measured_power[local_index]]
                gain_values = [f"{value:.6f}" for value in gains_db[local_index]]
                main_writer.writerow(fixed_values + top_values + raw_values + gain_values)

                compact_writer.writerow(
                    [
                        burst_id,
                        segment[0].sequence_index,
                        segment_index,
                        f"{data['time_s'][local_index] - global_time_origin_s:.6f}",
                        format_utc_timestamp(data["time_s"][local_index]),
                        f"{range_3d_m[local_index]:.6f}",
                        f"{azimuth_deg[local_index]:.6f}",
                        f"{elevation_deg[local_index]:.6f}",
                        interpolated_best + 1,
                        interpolated_best,
                        *top_values,
                        all64_bitmap_hex,
                        all_gain_arg,
                        all64_pbchsim_args,
                        top8_bitmap,
                        top8_gain_arg,
                        top8_pbchsim_args,
                        packed_top8_bitmap_hex,
                        packed_top8_gain_arg,
                        packed_top8_map,
                        packed_top8_pbchsim_args,
                    ]
                )
                burst_id += 1

    with STATISTICS_OUTPUT_PATH.open("w", encoding="utf-8", newline="") as statistics_file:
        writer = csv.writer(statistics_file)
        writer.writerow(
            [
                "dataset_beam_1based",
                "ssb_index_0based",
                "top1_count",
                "top1_fraction",
                "top8_count",
                "top8_fraction",
                "mean_power_raw",
                "mean_relative_gain_db",
                "mean_rank_all_bursts",
                "mean_rank_when_top8",
                "top1_entry_count",
                "longest_top1_run_bursts",
                "longest_top1_run_ms",
            ]
        )
        for beam_index in range(NUM_BEAMS):
            mean_top8_rank = (
                top8_rank_sum[beam_index] / top8_count[beam_index]
                if top8_count[beam_index] > 0
                else math.nan
            )
            writer.writerow(
                [
                    beam_index + 1,
                    beam_index,
                    int(top1_count[beam_index]),
                    f"{top1_count[beam_index] / burst_id:.9f}",
                    int(top8_count[beam_index]),
                    f"{top8_count[beam_index] / burst_id:.9f}",
                    f"{power_sum[beam_index] / burst_id:.9e}",
                    f"{gain_sum[beam_index] / burst_id:.6f}",
                    f"{rank_sum[beam_index] / burst_id:.6f}",
                    "" if math.isnan(mean_top8_rank) else f"{mean_top8_rank:.6f}",
                    int(top1_entry_count[beam_index]),
                    int(longest_top1_run[beam_index]),
                    f"{longest_top1_run[beam_index] * SSB_PERIOD_MS:.1f}",
                ]
            )

    return {
        "source_samples": float(len(samples)),
        "segments": float(len(segments)),
        "bursts": float(burst_id),
        "top1_unique_beams": float(np.count_nonzero(top1_count)),
        "top8_unique_beams": float(np.count_nonzero(top8_count)),
        "top1_transitions": float(total_transitions),
        "top1_runs": float(total_top1_runs),
    }


def main() -> None:
    """Run the measured-power 80 ms preprocessing pipeline."""

    samples, gnb_latitude_deg, gnb_longitude_deg = load_scenario23()
    summary = write_outputs(samples, gnb_latitude_deg, gnb_longitude_deg)
    print(
        f"Validated {int(summary['source_samples'])} source samples: "
        "64 positive powers each and 100% one-based label/argmax agreement"
    )
    print(
        f"Generated {int(summary['bursts'])} bursts at {SSB_PERIOD_MS:.1f} ms "
        f"across {int(summary['segments'])} continuous segments"
    )
    print(
        f"Measured best-beam coverage: top-1 uses {int(summary['top1_unique_beams'])}/64 beams, "
        f"top-8 union uses {int(summary['top8_unique_beams'])}/64 beams"
    )
    print(
        f"Top-1 transitions {int(summary['top1_transitions'])}, "
        f"contiguous runs {int(summary['top1_runs'])}"
    )
    print(f"Complete bursts: {MAIN_OUTPUT_PATH}")
    print(f"pbchsim arguments: {PBCHSIM_OUTPUT_PATH}")
    print(f"Beam statistics: {STATISTICS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
