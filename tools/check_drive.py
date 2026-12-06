"""Test both drive motors and steering together on level ground."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import cast

from check_motors import DEFAULT_CONFIG, counter_delta
from check_motors import load_settings as load_motor_settings
from check_steering import load_settings as load_steering_settings

from roadbot.hardware.i2c import SMBus2Bus
from roadbot.hardware.motor_controller import (
    MOTOR_TYPE_WITHOUT_ENCODER,
    EncoderCounts,
    HiwonderMotorController,
    MotorControllerError,
)
from roadbot.hardware.steering_servo import PwmSteeringServo, SteeringServoError

TURN_LEAD_IN_S = 0.25
SETTLE_S = 0.35
STOP_GRACE_S = 0.15
STOP_WINDOW_S = 0.10
STOP_TOLERANCE_COUNTS = 2


def confirm(question: str) -> bool:
    try:
        return input(f"{question} [y/N]: ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def encoder_deltas(
    before: EncoderCounts, after: EncoderCounts, channels: tuple[int, int]
) -> tuple[int, ...]:
    return tuple(
        counter_delta(after.channel(channel), before.channel(channel)) for channel in channels
    )


def verify_stop(
    controller: HiwonderMotorController, at_stop: EncoderCounts, channels: tuple[int, int]
) -> bool:
    """Log coast-down and require two quiet windows before prompting the operator."""
    previous = at_stop
    for label, interval in (
        ("settling", STOP_GRACE_S),
        ("window 1", STOP_WINDOW_S),
        ("window 2", STOP_WINDOW_S),
    ):
        time.sleep(interval)
        current = controller.read_encoder_counts()
        deltas = encoder_deltas(previous, current, channels)
        details = ", ".join(f"M{channel} {delta:+d}" for channel, delta in zip(channels, deltas))
        print(f"Post-stop {label}: {details} counts", flush=True)
        if label != "settling" and any(abs(delta) > STOP_TOLERANCE_COUNTS for delta in deltas):
            print(
                "FAIL: rear encoders still show motion after zero speed. Retrying the stop. "
                "Cut motor power if the wheels keep turning.",
                file=sys.stderr,
                flush=True,
            )
            return False
        previous = current
    return True


def run_drive_sequence(
    controller: HiwonderMotorController,
    servo: PwmSteeringServo | None,
    channels: tuple[int, int],
    forward_targets: tuple[int, int],
    *,
    duration_s: float,
    left_offset_us: int,
    bench: bool = False,
) -> bool:
    """Run four maneuvers, checking rear encoders and asking about the path."""
    forward = ("Straight forward", 1, 0, "drive straight forward", "stay centered")
    reverse = ("Straight reverse", -1, 0, "drive straight backward", "stay centered")
    if servo is None:
        maneuvers = (forward, forward, forward, reverse)
    else:
        maneuvers = (
            forward,
            ("Forward left arc", 1, left_offset_us, "roll forward and then arc left", "turn left"),
            (
                "Forward right arc",
                1,
                -left_offset_us,
                "roll forward and then arc right",
                "turn right",
            ),
            reverse,
        )
    forward_deltas: tuple[int, ...] | None = None
    for name, direction, offset_us, expected, steering_motion in maneuvers:
        targets = [0, 0, 0, 0]
        for channel, target in zip(channels, forward_targets):
            targets[channel - 1] = direction * target

        print(f"Running {name.lower()}...", flush=True)
        before = controller.read_encoder_counts()
        try:
            controller.set_motor_speeds(cast(tuple[int, int, int, int], tuple(targets)))
            if servo is not None and offset_us:
                time.sleep(TURN_LEAD_IN_S)
                before = controller.read_encoder_counts()
                servo.set_pulse_us(servo.neutral_pulse_us + offset_us)
            time.sleep(duration_s - TURN_LEAD_IN_S if offset_us else duration_s)
        finally:
            controller.stop()

        after = controller.read_encoder_counts()
        if servo is not None:
            servo.center()
        if not verify_stop(controller, after, channels):
            return False
        deltas = encoder_deltas(before, after, channels)
        if forward_deltas is None:
            forward_deltas = deltas
        encoders_ok = True
        for channel, delta, forward_delta in zip(channels, deltas, forward_deltas):
            ok = delta * forward_delta * direction > 0
            encoders_ok &= ok
            status = "OK" if ok else "FAIL"
            print(f"Encoder check {status} for {name.lower()}, M{channel} delta {delta:+d} counts")

        if not encoders_ok:
            print("FAIL: a rear encoder reported no motion or an unexpected sign.", file=sys.stderr)
            return False
        if bench:
            wheel_direction = "forward" if direction > 0 else "backward"
            question = f"Did both rear wheels rotate {wheel_direction} and stop?"
            if servo is not None:
                question += f" Did the front wheels {steering_motion} and finish centered?"
        else:
            question = (
                f"Did Roadbot {expected}, then stop with the front wheels centered and no binding?"
            )
        if not confirm(question):
            print(f"FAIL: {name.lower()} was not confirmed.", file=sys.stderr)
            return False

    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--enable-drive", action="store_true", help="required acknowledgement that Roadbot moves"
    )
    parser.add_argument(
        "--bench",
        choices=("motors", "combined"),
        help="raise all wheels and test stop behavior with or without steering PWM",
    )
    parser.add_argument(
        "--speed", type=int, default=5, help="motor target in encoder pulses per 10 ms (1..8)"
    )
    parser.add_argument(
        "--duration", type=float, default=1.0, help="seconds of drive per maneuver (0.5..1.5)"
    )
    parser.add_argument(
        "--offset-us", type=int, default=150, help="steering pulse offset from center (50..250 us)"
    )
    parser.add_argument(
        "--invert-left-motor",
        action=argparse.BooleanOptionalAction,
        help="set the left forward target negative or positive, overriding the config",
    )
    parser.add_argument(
        "--invert-right-motor",
        action=argparse.BooleanOptionalAction,
        help="set the right forward target negative or positive, overriding the config",
    )
    parser.add_argument(
        "--invert-steering", action="store_true", help="use the higher steering pulse for left"
    )
    args = parser.parse_args()

    if not args.enable_drive:
        parser.error("--enable-drive is required because this test drives the car")
    if not 1 <= args.speed <= 8:
        parser.error("--speed must be in the range 1..8")
    if not 0.5 <= args.duration <= 1.5:
        parser.error("--duration must be in the range 0.5..1.5 seconds")
    if not 50 <= args.offset_us <= 250:
        parser.error("--offset-us must be in the range 50..250")

    servo = None
    try:
        motor = load_motor_settings(args.config)
        if args.bench != "motors":
            steering = load_steering_settings(args.config)
            servo = PwmSteeringServo(
                steering.gpio_bcm,
                frequency_hz=steering.frequency_hz,
                neutral_pulse_us=steering.neutral_pulse_us,
                minimum_pulse_us=steering.minimum_pulse_us,
                maximum_pulse_us=steering.maximum_pulse_us,
            )
    except ValueError as error:
        parser.error(str(error))
    if motor.motor_type == MOTOR_TYPE_WITHOUT_ENCODER:
        parser.error("the drive test requires rear motor encoders")
    if (
        servo is not None
        and min(
            servo.neutral_pulse_us - servo.minimum_pulse_us,
            servo.maximum_pulse_us - servo.neutral_pulse_us,
        )
        < args.offset_us
    ):
        parser.error("--offset-us would exceed the configured steering limits")

    left_sign, right_sign = motor.forward_signs
    if args.invert_left_motor is not None:
        left_sign = -1 if args.invert_left_motor else 1
    if args.invert_right_motor is not None:
        right_sign = -1 if args.invert_right_motor else 1
    forward_targets = (left_sign * args.speed, right_sign * args.speed)

    if args.bench:
        print("Support Roadbot securely with all wheels clear of the ground.")
    else:
        print("Place Roadbot on a clear, level floor with room to move in both directions.")
    print(
        f"Forward targets: M{motor.channels[0]} {forward_targets[0]:+d}, "
        f"M{motor.channels[1]} {forward_targets[1]:+d}."
    )
    if servo is None:
        print("Motor-only mode leaves steering PWM untouched.")
    else:
        print(f"Steering neutral: {servo.neutral_pulse_us} us.")
    print("Confirm the expected motion by eye.")
    print("Keep the power switch within reach. Ctrl+C cancels the test.", flush=True)
    try:
        with SMBus2Bus(motor.bus) as bus:
            controller = HiwonderMotorController(bus, motor.address)
            controller.stop()
            with servo if servo is not None else nullcontext():
                try:
                    controller.configure_encoder(motor.motor_type, motor.encoder_polarity)
                    time.sleep(2.0)
                    if servo is not None:
                        servo.center()
                        time.sleep(SETTLE_S)
                    if args.bench:
                        ready = "Are all wheels off the ground and clear?"
                    else:
                        ready = "Are the front wheels centered and quiet, and the area clear?"
                    if not confirm(ready):
                        print("Cancelled before driving.")
                        return 2
                    passed = run_drive_sequence(
                        controller,
                        servo,
                        motor.channels,
                        forward_targets,
                        duration_s=args.duration,
                        left_offset_us=args.offset_us if args.invert_steering else -args.offset_us,
                        bench=args.bench is not None,
                    )
                finally:
                    # Attempt both cleanup commands before closing the hardware interfaces.
                    try:
                        controller.stop()
                    finally:
                        if servo is not None:
                            servo.center()
                            time.sleep(SETTLE_S)
    except KeyboardInterrupt:
        print("\nDrive test interrupted. Verify that Roadbot stopped.", file=sys.stderr)
        return 130
    except (ImportError, MotorControllerError, SteeringServoError, OSError, ValueError) as error:
        print(f"ERROR: drive test failed: {error}", file=sys.stderr)
        print(
            "Switch off power if Roadbot is still moving or the servo is binding.", file=sys.stderr
        )
        return 1
    if not passed:
        return 2
    print("PASS: all four steps matched the expected motion and passed the encoder stop checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
