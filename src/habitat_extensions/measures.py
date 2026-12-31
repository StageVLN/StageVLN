# Adapted from VLN-CE (https://github.com/jacobkrantz/VLN-CE), MIT License,
# Copyright (c) 2020 Jacob Krantz, Erik Wijmans, Arjun Majumdar, Dhruv Batra, Stefan Lee.
# See THIRD_PARTY_NOTICES.md. Modified for Habitat-Lab 0.2.4.
"""VLN-CE measures: path length, oracle navigation error / success, and nDTW."""

import gzip
import json
from dataclasses import dataclass
from typing import Any, List, Union

import numpy as np
from habitat.config.default_structured_configs import MeasurementConfig
from habitat.core.embodied_task import EmbodiedTask, Measure
from habitat.core.registry import registry
from habitat.core.simulator import Simulator
from habitat.tasks.nav.nav import DistanceToGoal
from hydra.core.config_store import ConfigStore
from numpy import ndarray
from omegaconf import DictConfig


def euclidean_distance(
    pos_a: Union[List[float], ndarray], pos_b: Union[List[float], ndarray]
) -> float:
    return np.linalg.norm(np.array(pos_b) - np.array(pos_a), ord=2)


@registry.register_measure
class PathLength(Measure):
    """Path length: sum of Euclidean distances between consecutive agent positions."""

    cls_uuid: str = "path_length"

    def __init__(self, sim: Simulator, *args: Any, **kwargs: Any):
        self._sim = sim
        super().__init__(**kwargs)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, **kwargs: Any):
        self._previous_position = self._sim.get_agent_state().position
        self._metric = 0.0

    def update_metric(self, *args: Any, **kwargs: Any):
        current_position = self._sim.get_agent_state().position
        self._metric += euclidean_distance(current_position, self._previous_position)
        self._previous_position = current_position


@registry.register_measure
class OracleNavigationError(Measure):
    """Oracle navigation error: minimum distance to goal over the agent's path."""

    cls_uuid: str = "oracle_navigation_error"

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any):
        task.measurements.check_measure_dependencies(self.uuid, [DistanceToGoal.cls_uuid])
        self._metric = float("inf")
        self.update_metric(task=task)

    def update_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any):
        distance_to_target = task.measurements.measures[DistanceToGoal.cls_uuid].get_metric()
        self._metric = min(self._metric, distance_to_target)


@registry.register_measure
class OracleSuccess(Measure):
    """Oracle success: the agent was within success_distance of the goal at some step."""

    cls_uuid: str = "oracle_success"

    def __init__(self, *args: Any, config: Any, **kwargs: Any):
        self._config = config
        super().__init__()

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any):
        task.measurements.check_measure_dependencies(self.uuid, [DistanceToGoal.cls_uuid])
        self._metric = 0.0
        self.update_metric(task=task)

    def update_metric(self, *args: Any, task: EmbodiedTask, **kwargs: Any):
        d = task.measurements.measures[DistanceToGoal.cls_uuid].get_metric()
        self._metric = float(self._metric or d < self._config.success_distance)


@registry.register_measure
class NDTW(Measure):
    """Normalized dynamic time warping against the reference path locations."""

    cls_uuid: str = "ndtw"

    def __init__(self, *args: Any, sim: Simulator, config: DictConfig, **kwargs: Any):
        self._sim = sim
        self._config = config
        from fastdtw import fastdtw

        self.dtw_func = fastdtw
        dataset = kwargs.get("dataset")
        dataset_config = getattr(dataset, "config", None)
        split = getattr(dataset_config, "split", "val_unseen")
        roles = list(getattr(dataset_config, "roles", ["guide"]))
        role = roles[0] if roles else "guide"
        self.gt_path = config.gt_path.format(split=split, role=role)
        with gzip.open(self.gt_path, "rt") as f:
            self.gt_json = json.load(f)
        super().__init__()

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def reset_metric(self, *args: Any, episode, **kwargs: Any):
        self.locations = []
        self.gt_locations = self.gt_json[str(episode.episode_id)]["locations"]
        self.update_metric()

    def update_metric(self, *args: Any, **kwargs: Any):
        current_position = self._sim.get_agent_state().position.tolist()
        if not self.locations or current_position != self.locations[-1]:
            self.locations.append(current_position)
        dtw_distance = self.dtw_func(self.locations, self.gt_locations, dist=euclidean_distance)[0]
        self._metric = np.exp(-dtw_distance / (len(self.gt_locations) * self._config.success_distance))


@dataclass
class OracleSuccessMeasurementConfig(MeasurementConfig):
    type: str = "OracleSuccess"
    success_distance: float = 3.0


@dataclass
class NDTWMeasurementConfig(MeasurementConfig):
    type: str = "NDTW"
    success_distance: float = 3.0
    gt_path: str = ""


config_store = ConfigStore.instance()
config_store.store(
    package="habitat.task.measurements.oracle_success",
    group="habitat/task/measurements",
    name="oracle_success",
    node=OracleSuccessMeasurementConfig,
)
config_store.store(
    package="habitat.task.measurements.ndtw",
    group="habitat/task/measurements",
    name="ndtw",
    node=NDTWMeasurementConfig,
)
