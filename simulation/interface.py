"""Unified simulation interface for the DuoAgent-EV-Charging project.

Both EV2Gym and ACN-Sim adapters must implement `EVChargingSimulator`.
Fields that are not natively produced by a simulator are marked in
`SIMULATED_FIELDS` and must be filled by an explicit, documented model.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence


# Fields not provided natively by the candidate simulators. Values must be
# produced by an explicit simulation model and reported as simulated.
SIMULATED_FIELDS: Dict[str, List[str]] = {
    "common": [
        "agent_id",
        "agent_message_count",
        "agent_communication_delay_ms",
        "agent_decision_latency_ms",
        "agent_failure_flag",
    ],
    "ev2gym": [
        "per_station_power_limit_kw (EV2Gym checks transformer overload ex-post, does not enforce a site power budget)",
    ],
    "acnsim": [
        "vehicle_discharge_power_kw (ACN-Sim models charging only)",
        "battery_degradation",
        "user_satisfaction_override",
    ],
}


@dataclass
class VehicleState:
    vehicle_id: str
    station_id: str
    port_id: str
    connected: bool
    battery_capacity_kwh: float
    current_capacity_kwh: float
    soc: float
    current_power_kw: float
    requested_energy_kwh: float = 0.0
    energy_delivered_kwh: float = 0.0
    arrival_step: Optional[int] = None
    departure_step: Optional[int] = None
    simulated: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChargerState:
    charger_id: str
    station_id: str
    max_power_kw: float
    current_power_kw: float
    vehicle_id: Optional[str] = None
    connected: bool = False


@dataclass
class StationState:
    station_id: str
    transformer_id: str
    n_ports: int
    n_connected: int
    max_power_kw: float
    current_power_kw: float
    price_per_kwh: float = 0.0


@dataclass
class TransformerState:
    transformer_id: str
    max_power_kw: float
    current_power_kw: float
    overloaded: bool = False


@dataclass
class SimState:
    step: int
    timestamp: str
    step_minutes: float
    vehicles: List[VehicleState]
    chargers: List[ChargerState]
    stations: List[StationState]
    transformers: List[TransformerState]
    simulated_fields: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": self.timestamp,
            "step_minutes": self.step_minutes,
            "vehicles": [v.__dict__ for v in self.vehicles],
            "chargers": [c.__dict__ for c in self.chargers],
            "stations": [s.__dict__ for s in self.stations],
            "transformers": [t.__dict__ for t in self.transformers],
            "simulated_fields": self.simulated_fields,
        }


@dataclass
class StepResult:
    state: SimState
    reward: float
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Metrics:
    total_energy_charged_kwh: float
    total_energy_discharged_kwh: float
    total_cost: float
    average_user_satisfaction: float
    peak_total_power_kw: float
    transformer_overload_kwh: float
    n_vehicles_served: int
    n_steps: int
    extra: Dict[str, Any] = field(default_factory=dict)


class EVChargingSimulator(ABC):
    """Minimal common interface used by algorithms and agents."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> SimState:
        """Reset the environment and return the initial state."""

    @abstractmethod
    def get_state(self) -> SimState:
        """Return vehicles, chargers, stations, transformers and time."""

    @abstractmethod
    def step(self, actions: Mapping[str, float] | Sequence[float]) -> StepResult:
        """Advance one simulation period.

        Preferred action format is `{port_id_or_station_id: target_power_kw}`
        with positive = charging and negative = discharging. Adapters that need
        normalized actions must document the conversion in their docstring.
        """

    @abstractmethod
    def get_metrics(self) -> Metrics:
        """Return cumulative evaluation metrics for the episode."""

    def get_action_space(self) -> Dict[str, Any]:
        """Return actuator metadata used by agents (ids, limits, units)."""
        state = self.get_state()
        return {
            "type": "continuous_power_kw",
            "port_ids": [c.charger_id for c in state.chargers],
            "limits_kw": {c.charger_id: c.max_power_kw for c in state.chargers},
        }
