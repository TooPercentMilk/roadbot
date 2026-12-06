import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "check_steering.py"
SPEC = importlib.util.spec_from_file_location("check_steering", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
check_steering = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = check_steering
SPEC.loader.exec_module(check_steering)


class FakeServo:
    neutral_pulse_us = 1500

    def __init__(self) -> None:
        self.pulses: list[int | None] = []

    def set_pulse_us(self, pulse_us: int) -> None:
        self.pulses.append(pulse_us)

    def center(self) -> None:
        self.set_pulse_us(self.neutral_pulse_us)

    def disable(self) -> None:
        self.pulses.append(None)

    @property
    def reported_pulse_us(self) -> float:
        pulse_us = self.pulses[-1]
        assert pulse_us is not None
        return pulse_us // 200 * 200


def test_sequence_checks_center_left_right_and_finishes_centered() -> None:
    servo = FakeServo()
    confirmations: list[tuple[str, int]] = []

    def confirm(name: str, pulse_us: int) -> bool:
        confirmations.append((name, pulse_us))
        return True

    observations = check_steering.run_steering_sequence(
        servo,  # type: ignore[arg-type]
        offset_us=250,
        hold_s=1.0,
        center_hold_s=0.5,
        sleep=lambda _duration: None,
        confirm=confirm,
    )

    assert confirmations == [("center", 1500), ("left", 1250), ("right", 1750)]
    assert all(item.confirmed for item in observations)
    assert servo.pulses == [1500, 1250, 1500, 1750, 1500, 1500]


def test_sequence_returns_to_center_when_confirmation_is_interrupted() -> None:
    servo = FakeServo()

    with pytest.raises(RuntimeError, match="interrupted"):
        check_steering.run_steering_sequence(
            servo,  # type: ignore[arg-type]
            offset_us=250,
            hold_s=1.0,
            center_hold_s=0.5,
            sleep=lambda _duration: None,
            confirm=lambda _name, _pulse: (_ for _ in ()).throw(RuntimeError("interrupted")),
        )

    assert servo.pulses[-1] == 1500


def test_center_only_keeps_tryout_pulse_active_for_observation() -> None:
    servo = FakeServo()
    servo.neutral_pulse_us = 1525

    def confirm(name: str, pulse_us: int) -> bool:
        assert (name, pulse_us) == ("center", 1525)
        assert servo.pulses == [1525]
        return True

    observations = check_steering.run_steering_sequence(
        servo,  # type: ignore[arg-type]
        offset_us=250,
        hold_s=1.0,
        center_hold_s=0.5,
        sleep=lambda _duration: None,
        confirm=confirm,
        center_only=True,
    )

    assert observations == (check_steering.SteeringObservation("center", 1525, True),)
    assert servo.pulses == [1525]


def test_probe_observes_pwm_off_after_both_approaches_and_fine_steps(capsys) -> None:
    servo = FakeServo()
    observed: list[int | None] = []

    def observe(_prompt: str) -> str:
        observed.append(servo.pulses[-1])
        return ""

    check_steering.run_steering_probe(
        servo,  # type: ignore[arg-type]
        hold_s=1.0,
        observe=observe,
        sleep=lambda _seconds: None,
    )

    assert observed == [1500, 1300, 1500, 1700, 1500, 1505, 1510, 1520, 1510, 1505, 1500, None]
    output = capsys.readouterr().out
    assert "Requested 1505 us (+5 from neutral), driver reports 1400.0 us." in output
    assert "Requested 1700 us (+200 from neutral), driver reports 1600.0 us." in output
    assert "Stopping pulses while keeping the PWM channel open." in output


@pytest.mark.parametrize("options", [[], ["--probe-offsets-us", "0", "-101"]])
def test_probe_rejects_pulses_outside_configured_limits(capsys, options) -> None:
    parser = check_steering.build_parser()
    args = parser.parse_args(["--enable-steering", "--probe", *options])
    settings = check_steering.SteeringTestSettings(12, 50, 1500, 1400, 2000)

    with pytest.raises(SystemExit) as error:
        check_steering.validate_arguments(parser, args, settings)

    assert error.value.code == 2
    assert "probe pulses would exceed the configured steering limits" in capsys.readouterr().err
