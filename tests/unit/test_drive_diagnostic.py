import importlib
import sys
from functools import partial
from json import loads
from pathlib import Path
from types import SimpleNamespace

import pytest

from roadbot.hardware.motor_controller import ENCODER_TOTAL_REGISTER, MOTOR_FIXED_SPEED_REGISTER
from roadbot.hardware.steering_servo import PwmSteeringServo

TOOLS_PATH = Path(__file__).resolve().parents[2] / "tools"
STOP = (0, 0, 0, 0)


@pytest.fixture
def drive_cli(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS_PATH))
    check_drive = importlib.import_module("check_drive")
    events = []
    timing = []
    counts = [0, 0, 0, 0]
    targets = STOP
    ignore_next_stop = False

    class FakeBus:
        def __enter__(self):
            return self

        def __exit__(self, *_exc_info):
            assert targets == STOP
            events.append(("bus closed",))

        def write_byte_data(self, _address, _register, _value):
            assert targets == STOP

        def write_block_data(self, _address, register, data):
            nonlocal targets, ignore_next_stop
            assert register == MOTOR_FIXED_SPEED_REGISTER
            requested_targets = tuple(value if value < 128 else value - 256 for value in data)
            timing.append(("targets", requested_targets))
            if ignore_next_stop and targets != STOP and requested_targets == STOP:
                ignore_next_stop = False
                events.append(("ignored stop",))
                return
            targets = requested_targets
            events.append(("motor", targets))

        def write_then_read(self, _address, request, length):
            assert request == bytes([ENCODER_TOTAL_REGISTER])
            assert length == 16
            timing.append(("read",))
            return b"".join(count.to_bytes(4, "little", signed=True) for count in counts)

    class FakePwm:
        def __init__(self, *_args, **_kwargs):
            self._value = 0.0

        @property
        def value(self):
            return self._value

        @value.setter
        def value(self, duty_cycle):
            self._value = duty_cycle
            events.append(("steering", round(duty_cycle * 20_000), targets))

        def close(self):
            assert targets == STOP
            events.append(("pwm closed",))

    def run(*options, turn_fault=None, decline=False, miss_stop=False):
        nonlocal ignore_next_stop
        ignore_next_stop = miss_stop

        def sleep(duration):
            timing.append(("sleep", duration))
            if duration == 1.0 - check_drive.TURN_LEAD_IN_S:
                if turn_fault == "interrupt":
                    raise KeyboardInterrupt
                if turn_fault == "stall":
                    return
            for index, target in enumerate(targets):
                counts[index] += target

        def confirm(question):
            assert targets == STOP
            if "motors" not in options:
                assert events[-1] == ("steering", 1500, STOP)
            events.append(("prompt", question))
            has_driven = any(event[0] == "motor" and event[1] != STOP for event in events)
            return not (decline and has_driven)

        monkeypatch.setattr(sys, "argv", ["check_drive.py", "--enable-drive", *options])
        monkeypatch.setattr(check_drive, "time", SimpleNamespace(sleep=sleep))
        monkeypatch.setattr(check_drive, "confirm", confirm)
        monkeypatch.setattr(check_drive, "SMBus2Bus", lambda _bus_number: FakeBus())
        monkeypatch.setattr(
            check_drive, "PwmSteeringServo", partial(PwmSteeringServo, pwm_factory=FakePwm)
        )
        status = check_drive.main()
        return status, events

    return SimpleNamespace(run=run, timing=timing)


@pytest.mark.parametrize(
    "options, forward, reverse, left_pulse, right_pulse",
    [
        ((), (-5, 0, 5, 0), (5, 0, -5, 0), 1350, 1650),
        (
            ("--no-invert-left-motor", "--invert-right-motor", "--invert-steering"),
            (5, 0, -5, 0),
            (-5, 0, 5, 0),
            1650,
            1350,
        ),
    ],
)
def test_both_motors_drive_during_left_and_right_steering(
    drive_cli, options, forward, reverse, left_pulse, right_pulse
):
    status, events = drive_cli.run(*options)

    moving = [event[1] for event in events if event[0] == "motor" and event[1] != STOP]
    assert moving == [forward, forward, forward, reverse]
    turns = [event for event in events if event[0] == "steering" and event[2] != STOP]
    assert turns == [("steering", left_pulse, forward), ("steering", right_pulse, forward)]
    assert events[-3:] == [("steering", 0, STOP), ("pwm closed",), ("bus closed",)]
    assert status == 0


@pytest.mark.parametrize("turn_fault, expected_status", [("interrupt", 130), ("stall", 2)])
def test_turn_failure_stops_and_prevents_further_motion(drive_cli, turn_fault, expected_status):
    status, events = drive_cli.run(turn_fault=turn_fault)

    assert status == expected_status
    left_turn = events.index(("steering", 1350, (-5, 0, 5, 0)))
    after_turn = events[left_turn + 1 :]
    assert after_turn[0] == ("motor", STOP)
    assert all(event == ("motor", STOP) for event in after_turn if event[0] == "motor")
    assert events[-4:] == [
        ("steering", 1500, STOP),
        ("steering", 0, STOP),
        ("pwm closed",),
        ("bus closed",),
    ]


def test_declined_observation_stops_sequence(drive_cli):
    status, events = drive_cli.run(decline=True)

    assert status == 2
    assert events.count(("motor", (-5, 0, 5, 0))) == 1


def test_ignored_zero_write_is_detected_and_retried_before_prompt(drive_cli, capsys):
    status, events = drive_cli.run(miss_stop=True)

    assert status == 2
    assert events.count(("motor", (-5, 0, 5, 0))) == 1
    assert len([event for event in events if event[0] == "prompt"]) == 1
    ignored_stop = events.index(("ignored stop",))
    assert ("motor", STOP) in events[ignored_stop + 1 :]
    output = capsys.readouterr()
    assert "Post-stop window 1: M1 -5, M3 +5 counts" in output.out
    assert "rear encoders still show motion" in output.err


def test_motor_only_bench_leaves_steering_pwm_unused(drive_cli):
    status, events = drive_cli.run("--bench", "motors")

    assert status == 0
    assert all(event[0] not in ("steering", "pwm closed") for event in events)
    moving = [event[1] for event in events if event[0] == "motor" and event[1] != STOP]
    assert moving == [(-5, 0, 5, 0)] * 3 + [(5, 0, -5, 0)]


@pytest.mark.parametrize("miss_stop", [False, True])
def test_stop_delay_and_i2c_trace(drive_cli, tmp_path, miss_stop):
    trace_file = tmp_path / "drive.jsonl"
    status, _ = drive_cli.run(
        "--bench",
        "motors",
        "--stop-read-delay-ms",
        "50",
        "--i2c-trace",
        str(trace_file),
        miss_stop=miss_stop,
    )

    assert status == (2 if miss_stop else 0)
    timing = drive_cli.timing
    moving = timing.index(("targets", (-5, 0, 5, 0)))
    first_stop = timing.index(("targets", STOP), moving + 1)
    assert timing[first_stop + 1 : first_stop + 3] == [("sleep", 0.05), ("read",)]

    records = [loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert records[0]["stop_read_delay_ms"] == 50
    drive = next(i for i, record in enumerate(records) if record["event"] == "maneuver_start")
    i2c = [record for record in records[drive:] if record["event"] == "i2c"]
    assert (i2c[2]["address"], i2c[2]["request_hex"], i2c[2]["status"]) == (
        "0x34",
        "33 00 00 00 00",
        "ok",
    )
    assert i2c[3]["request_hex"] == "3c"
    assert len(bytes.fromhex(i2c[3]["response_hex"])) == 16
    assert next(r for r in records if r["event"] == "stop_check")["passed"] == (not miss_stop)
    assert records[-2]["event"] == "cleanup_stop"
    assert records[-1]["request_hex"] == "33 00 00 00 00"
