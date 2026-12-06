"""Interactive bench test for the Roadbot steering servo.

The test centers the steering, applies a conservative left pulse, applies a
conservative right pulse, and returns to center after each movement. Because
the steering servo has no position sensor, the operator confirms each observed
wheel position. PWM is disabled when the test exits.

Use --probe to compare requested and driver-reported pulses, check repeatability
around neutral, and observe what happens when PWM stops. Use --calibrate-center
to tune and save the straight-ahead pulse.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from roadbot.hardware.steering_servo import (
    SERVO_MAXIMUM_PULSE_US,
    SERVO_MINIMUM_PULSE_US,
    PwmSteeringServo,
)

DEFAULT_CONFIG = REPOSITORY_ROOT / "config" / "robot.yaml"
# At 50 Hz, 200 us spans one percentage point of duty cycle.
PROBE_OFFSETS_US = (0, -200, 0, 200, 0, 5, 10, 20, 10, 5, 0)


@dataclass(frozen=True, slots=True)
class SteeringTestSettings:
    gpio_bcm: int
    frequency_hz: float
    neutral_pulse_us: int
    minimum_pulse_us: int
    maximum_pulse_us: int


@dataclass(frozen=True, slots=True)
class SteeringObservation:
    name: str
    pulse_us: int
    confirmed: bool


def _optional_int(value: object, fallback: int) -> int:
    return fallback if value is None else int(value)


def load_settings(path: Path) -> SteeringTestSettings:
    """Load PWM settings, using manufacturer limits until calibration exists."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        steering = document["steering"]
        settings = SteeringTestSettings(
            gpio_bcm=int(steering["gpio_bcm"]),
            frequency_hz=float(steering.get("frequency_hz", 50)),
            neutral_pulse_us=int(steering.get("neutral_pulse_us", 1500)),
            minimum_pulse_us=_optional_int(
                steering.get("minimum_pulse_us"), SERVO_MINIMUM_PULSE_US
            ),
            maximum_pulse_us=_optional_int(
                steering.get("maximum_pulse_us"), SERVO_MAXIMUM_PULSE_US
            ),
        )
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read steering settings from {path}: {error}") from error

    if not 0 <= settings.gpio_bcm <= 27:
        raise ValueError("steering BCM GPIO must be in the range 0..27")
    if settings.frequency_hz <= 0:
        raise ValueError("steering PWM frequency must be positive")
    if not (0 < settings.minimum_pulse_us < settings.neutral_pulse_us < settings.maximum_pulse_us):
        raise ValueError("steering pulses must satisfy 0 < minimum < neutral < maximum")
    return settings


def run_steering_sequence(
    servo: PwmSteeringServo,
    *,
    offset_us: int,
    hold_s: float,
    center_hold_s: float,
    sleep: Callable[[float], None] = time.sleep,
    confirm: Callable[[str, int], bool],
    center_only: bool = False,
) -> tuple[SteeringObservation, ...]:
    """Command center/left/right poses and collect physical observations."""
    neutral = servo.neutral_pulse_us
    poses = [("center", neutral)]
    if not center_only:
        poses.extend((("left", neutral - offset_us), ("right", neutral + offset_us)))
    observations: list[SteeringObservation] = []
    try:
        for name, pulse_us in poses:
            servo.set_pulse_us(pulse_us)
            sleep(hold_s)
            if name != "center":
                servo.center()
                sleep(center_hold_s)
            confirmed = confirm(name, pulse_us)
            observations.append(SteeringObservation(name, pulse_us, confirmed))
            if not confirmed:
                break
    finally:
        if not center_only:
            servo.center()
            sleep(center_hold_s)
    return tuple(observations)


def run_steering_probe(
    servo: PwmSteeringServo,
    *,
    hold_s: float,
    offsets_us: tuple[int, ...] = PROBE_OFFSETS_US,
    observe: Callable[[str], str] = input,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Hold each request for observation, then stop pulses before releasing the channel."""
    print("Readback is the configured pulse width. Use a scope to measure the signal.")
    for offset_us in offsets_us:
        pulse_us = servo.neutral_pulse_us + offset_us
        servo.set_pulse_us(pulse_us)
        print(
            f"Requested {pulse_us} us ({offset_us:+d} from neutral), "
            f"driver reports {servo.reported_pulse_us:.1f} us.",
            flush=True,
        )
        sleep(hold_s)
        observe("Observe the servo horn and front wheel angles. Press Enter to continue. ")

    print("Stopping pulses while keeping the PWM channel open. Servo power stays on.", flush=True)
    servo.disable()
    observe("Watch for movement after PWM stops. Press Enter to release the channel. ")


def _confirm_position(name: str, pulse_us: int) -> bool:
    expected = {
        "center": "point straight ahead without binding or continuous buzzing",
        "left": "move left and then return to center without binding",
        "right": "move right and then return to center without binding",
    }[name]
    try:
        answer = input(
            f"Did the front wheels {expected}? (command was {name}, {pulse_us} us) [y/N]: "
        )
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def calibrate_center(
    servo: PwmSteeringServo,
    *,
    hold_s: float,
    prompt: Callable[[str], str] = input,
    sleep: Callable[[float], None] = time.sleep,
) -> int | None:
    """Keep PWM active while the operator aligns the wheels to the chassis."""
    pulse_us = servo.neutral_pulse_us
    servo.set_pulse_us(pulse_us)
    sleep(hold_s)
    print("Compare the front wheels with the chassis using a straightedge.")
    while True:
        entry = prompt(
            f"Holding {pulse_us} us. Enter a pulse, an adjustment (+40/-40), save, or quit: "
        ).strip().lower()
        if entry == "save":
            return pulse_us
        if entry == "quit":
            return None
        try:
            candidate = int(entry)
        except ValueError:
            print("Enter an integer pulse or signed adjustment, save, or quit.")
            continue
        if entry.startswith(("+", "-")):
            candidate += pulse_us
        if not servo.minimum_pulse_us < candidate < servo.maximum_pulse_us:
            print(
                f"Choose a neutral pulse strictly between {servo.minimum_pulse_us} and "
                f"{servo.maximum_pulse_us} us."
            )
            continue
        servo.set_pulse_us(candidate)
        pulse_us = candidate
        sleep(hold_s)


def save_neutral_pulse(path: Path, pulse_us: int) -> None:
    """Update the steering neutral while preserving the rest of the YAML text."""
    path = path.resolve()
    original = path.read_bytes().decode("utf-8")
    document = yaml.safe_load(original)
    root = yaml.compose(original, Loader=yaml.SafeLoader)
    if not isinstance(root, yaml.MappingNode):
        raise TypeError("robot config must be a YAML mapping")
    steering = next(
        (value for key, value in reversed(root.value) if key.value == "steering"), None
    )
    if not isinstance(steering, yaml.MappingNode) or not steering.value:
        raise ValueError("saving requires an explicit steering mapping in the robot config")
    for key, value in reversed(steering.value):
        if key.value == "neutral_pulse_us":
            start, end = value.start_mark.index, value.end_mark.index
            updated = original[:start] + str(pulse_us) + original[end:]
            break
    else:
        mark = steering.value[0][0].start_mark
        newline = "\r\n" if "\r\n" in original else "\n"
        separator = ", " if steering.flow_style else newline + " " * mark.column
        insertion = f"neutral_pulse_us: {pulse_us}{separator}"
        updated = original[:mark.index] + insertion + original[mark.index:]

    expected = {**document, "steering": {**document["steering"], "neutral_pulse_us": pulse_us}}
    if yaml.safe_load(updated) != expected:
        raise ValueError("editing neutral_pulse_us would change other YAML settings")
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(updated.encode("utf-8"))
            temporary.close()
            copymode(path, temporary_path)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--enable-steering",
        action="store_true",
        help="required acknowledgement that the steering linkage will move",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--center-only", action="store_true", help="hold only neutral while you inspect alignment"
    )
    mode.add_argument(
        "--calibrate-center",
        action="store_true",
        help="adjust neutral interactively and save it to the robot config",
    )
    mode.add_argument(
        "--probe", action="store_true", help="probe PWM readback and steering repeatability"
    )
    parser.add_argument(
        "--probe-offsets-us",
        type=int,
        nargs="+",
        metavar="OFFSET",
        help="custom sequence of signed pulse offsets from neutral for --probe",
    )
    parser.add_argument(
        "--neutral-us", type=int, help="try a neutral pulse in microseconds for this run"
    )
    parser.add_argument(
        "--offset-us",
        type=int,
        default=250,
        help="pulse offset from neutral for left/right checks (default: 250; maximum: 500)",
    )
    parser.add_argument(
        "--hold-time",
        type=float,
        default=1.0,
        help="seconds to hold each commanded position (default: 1.0; maximum: 3.0)",
    )
    return parser


def validate_arguments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    settings: SteeringTestSettings,
) -> None:
    if not args.enable_steering:
        parser.error("--enable-steering is required because this test moves the linkage")
    if not 0.2 <= args.hold_time <= 3.0:
        parser.error("--hold-time must be in the range 0.2..3.0 seconds")
    if not settings.minimum_pulse_us < settings.neutral_pulse_us < settings.maximum_pulse_us:
        parser.error("--neutral-us must be strictly between the configured steering limits")
    if args.probe_offsets_us is not None and not args.probe:
        parser.error("--probe-offsets-us requires --probe")
    if args.center_only or args.calibrate_center:
        return
    if args.probe:
        offsets_us = args.probe_offsets_us or PROBE_OFFSETS_US
        lowest_pulse_us = settings.neutral_pulse_us + min(offsets_us)
        highest_pulse_us = settings.neutral_pulse_us + max(offsets_us)
        if (
            lowest_pulse_us < settings.minimum_pulse_us
            or highest_pulse_us > settings.maximum_pulse_us
        ):
            parser.error("probe pulses would exceed the configured steering limits")
        return
    if not 50 <= args.offset_us <= 500:
        parser.error("--offset-us must be in the range 50..500")
    if settings.neutral_pulse_us - args.offset_us < settings.minimum_pulse_us:
        parser.error("left test pulse would exceed the configured minimum")
    if settings.neutral_pulse_us + args.offset_us > settings.maximum_pulse_us:
        parser.error("right test pulse would exceed the configured maximum")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
    except ValueError as error:
        parser.error(str(error))
    if args.neutral_us is not None:
        settings = replace(settings, neutral_pulse_us=args.neutral_us)
    validate_arguments(parser, args, settings)

    print("WARNING: THIS TEST WILL MOVE THE FRONT STEERING LINKAGE.")
    print("Raise the front wheels, stop the drive motors, and keep hands clear.")
    print("Power the servo from its rated supply; connect only its signal to the GPIO.")
    print(
        f"BCM GPIO {settings.gpio_bcm}, {settings.frequency_hz:g} Hz, "
        f"neutral {settings.neutral_pulse_us} us."
    )
    if not (args.center_only or args.probe or args.calibrate_center):
        print(f"Test offset +/-{args.offset_us} us.")
    print("Starting in 3 seconds. Press Ctrl+C now to cancel.", flush=True)
    try:
        for remaining in (3, 2, 1):
            print(f"  {remaining}...", flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nCancelled before steering commands were sent.")
        return 130

    servo = PwmSteeringServo(
        settings.gpio_bcm,
        frequency_hz=settings.frequency_hz,
        neutral_pulse_us=settings.neutral_pulse_us,
        minimum_pulse_us=settings.minimum_pulse_us,
        maximum_pulse_us=settings.maximum_pulse_us,
    )
    try:
        with servo:
            if args.calibrate_center:
                calibrated_pulse = calibrate_center(servo, hold_s=args.hold_time)
            elif args.probe:
                print(f"RP1 hardware PWM on GPIO{settings.gpio_bcm}.")
                run_steering_probe(
                    servo,
                    hold_s=args.hold_time,
                    offsets_us=tuple(args.probe_offsets_us or PROBE_OFFSETS_US),
                )
                print("Releasing PWM channel.", flush=True)
                return 0
            else:
                observations = run_steering_sequence(
                    servo,
                    offset_us=args.offset_us,
                    hold_s=args.hold_time,
                    center_hold_s=0.5,
                    confirm=_confirm_position,
                    center_only=args.center_only,
                )
        if args.calibrate_center:
            if calibrated_pulse is None:
                print("Calibration cancelled.")
            else:
                print(f"Selected neutral pulse: {calibrated_pulse} us.")
                save_neutral_pulse(args.config, calibrated_pulse)
                print(f"Saved steering.neutral_pulse_us to {args.config}.")
            return 0
    except (KeyboardInterrupt, EOFError):
        if args.center_only or args.probe or args.calibrate_center:
            print("\nInterrupted. Steering PWM was disabled.", file=sys.stderr)
        else:
            print("\nInterrupted. Steering was commanded to center and PWM disabled.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, TypeError, ValueError, yaml.YAMLError) as error:
        print(f"ERROR: steering test failed: {error}", file=sys.stderr)
        print("Switch off servo power if the linkage is not centered.", file=sys.stderr)
        return 1

    for observation in observations:
        status = "PASS" if observation.confirmed else "FAIL"
        print(f"{status} {observation.name}: command={observation.pulse_us} us")

    if all(item.confirmed for item in observations):
        if args.center_only:
            print("PASS: steering centered at the tested pulse.")
        else:
            print("PASS: steering centered, moved left and right, and returned to center.")
        return 0
    print("FAIL: the observed steering motion did not match every command.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
