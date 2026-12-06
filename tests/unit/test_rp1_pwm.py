import errno
import runpy
import sys
from pathlib import Path

import pytest

from roadbot.hardware import rp1_pwm
from roadbot.hardware.steering_servo import PwmSteeringServo, SteeringServoError


@pytest.fixture
def pwm_sysfs(tmp_path, monkeypatch):
    """Model the sysfs files created by the kernel when a channel is exported."""
    root = tmp_path / "pwm"
    chip = root / "pwmchip7"
    fan = root / "pwmchip0"
    for controller in (fan, chip):
        controller.mkdir(parents=True)
        (controller / "export").touch()
        (controller / "unexport").touch()
    monkeypatch.setattr(rp1_pwm, "PWM_ROOT", root)
    resolve = Path.resolve
    devices = {
        chip / "device": tmp_path / "1f00098000.pwm",
        fan / "device": tmp_path / "1f0009c000.pwm",
    }

    def resolve_device(path, *args, **kwargs):
        if path in devices:
            return devices[path]
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_device)
    write = Path.write_text
    events = []

    def write_attribute(path, value, *args, **kwargs):
        events.append((path.name, value))
        assert fan not in path.parents
        channel = chip / f"pwm{value}"
        if path == chip / "export":
            if channel.exists():
                raise OSError(errno.EBUSY, "Channel already exported")
            channel.mkdir()
            for name, initial in (
                ("period", "0"), ("duty_cycle", "0"), ("enable", "0"), ("polarity", "normal")
            ):
                write(channel / name, initial)
        elif path == chip / "unexport":
            for attribute in channel.iterdir():
                attribute.unlink()
            channel.rmdir()
        return write(path, value, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_attribute)
    return chip, events


def test_default_servo_uses_header_channel_and_preserves_fine_steps(pwm_sysfs):
    chip, events = pwm_sysfs
    channel = chip / "pwm0"
    with PwmSteeringServo(12) as servo:
        assert (channel / "period").read_text() == "20000000"
        assert servo.reported_pulse_us == 0
        for pulse in (1500, 1505, 1510, 1520):
            servo.set_pulse_us(pulse)
            assert (channel / "duty_cycle").read_text() == str(pulse * 1000)
            assert servo.reported_pulse_us == pytest.approx(pulse)
        servo.disable()
        assert servo.reported_pulse_us == 0
        servo.center()
        assert servo.reported_pulse_us == pytest.approx(1500)
    assert events[-3:] == [("duty_cycle", "0"), ("enable", "0"), ("unexport", "0")]
    assert not channel.exists()


@pytest.mark.parametrize(
    "options, expected",
    [
        ([], "Requested 1505 us (+5 from neutral), driver reports 1505.0 us."),
        (
            ["--probe-offsets-us", "0", "25", "-50", "0"],
            "Requested 1450 us (-50 from neutral), driver reports 1450.0 us.",
        ),
    ],
)
def test_probe_cli_reports_hardware_pulses_and_releases_channel(
    pwm_sysfs, monkeypatch, capsys, options, expected
):
    chip, _ = pwm_sysfs
    script = Path(__file__).resolve().parents[2] / "tools" / "check_steering.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--enable-steering", "--probe", *options])
    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    monkeypatch.setattr("time.sleep", lambda _duration: None)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert "RP1 hardware PWM on GPIO12" in output
    assert expected in output
    assert not (chip / "pwm0").exists()


@pytest.mark.parametrize("action, expected", [("save", 1530), ("quit", 1500)])
def test_center_calibration_cli_adjusts_and_optionally_saves(
    pwm_sysfs, tmp_path, monkeypatch, action, expected
):
    chip, events = pwm_sysfs
    script = Path(__file__).resolve().parents[2] / "tools" / "check_steering.py"
    config = tmp_path / "robot.yaml"
    original = "steering:\n  gpio_bcm: 12\n  neutral_pulse_us: 1500  # center\n"
    config.write_text(original, encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv",
        [str(script), "--config", str(config), "--enable-steering", "--calibrate-center"],
    )
    replies = iter(["+40", "2500", "1530", action])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
    monkeypatch.setattr("time.sleep", lambda _duration: None)

    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")

    assert result.value.code == 0
    assert [value for name, value in events if name == "duty_cycle"] == [
        "0", "1500000", "1540000", "1530000", "0",
    ]
    assert not (chip / "pwm0").exists()
    assert config.read_text(encoding="utf-8") == original.replace("1500", str(expected))


def test_busy_channel_is_left_to_owner(pwm_sysfs):
    chip, events = pwm_sysfs
    with PwmSteeringServo(12) as owner:
        owner.center()
        with pytest.raises(SteeringServoError, match="already in use"):
            PwmSteeringServo(12).open()
        assert events[-1] == ("export", "0")
        assert (chip / "pwm0" / "duty_cycle").read_text() == "1500000"


def test_failed_setup_releases_channel_for_retry(pwm_sysfs, monkeypatch):
    chip, _ = pwm_sysfs
    servo = PwmSteeringServo(12)
    write = Path.write_text

    def fail_period(path, value):
        if path.name == "period":
            raise OSError("failed period write")
        return write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", fail_period)
        with pytest.raises(SteeringServoError, match="failed period write"):
            servo.open()
    assert not (chip / "pwm0").exists()
    with servo:
        servo.center()


def test_missing_overlay_explains_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(rp1_pwm, "PWM_ROOT", tmp_path)
    with pytest.raises(SteeringServoError, match="config.txt"):
        PwmSteeringServo(12).open()
