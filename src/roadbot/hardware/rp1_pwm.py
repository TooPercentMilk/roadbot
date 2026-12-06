"""Linux sysfs output for the Raspberry Pi 5 header PWM controller."""

from __future__ import annotations

import errno
import os
import time
from pathlib import Path

PWM_ROOT = Path("/sys/class/pwm")
HEADER_CHANNELS = {12: 0, 13: 1, 14: 2, 15: 3, 18: 2, 19: 3}


def _header_chip() -> Path:
    # Linux assigns pwmchip numbers at probe time. The second RP1 controller
    # serves board peripherals (including the fan) and must not be selected.
    for chip in PWM_ROOT.glob("pwmchip*"):
        device = chip / "device"
        if device.resolve().name == "1f00098000.pwm":
            return chip
        node = (device / "of_node").resolve()
        if node.name == "pwm@98000" and b"raspberrypi,rp1-pwm" in (
            node / "compatible"
        ).read_bytes().split(b"\x00"):
            return chip
    raise RuntimeError(
        "RP1 header PWM controller missing. Check the PWM overlay in "
        "/boot/firmware/config.txt and reboot (see README, Steering bench test)."
    )


class Rp1PwmOutput:
    """Own a sysfs channel from export through unexport."""

    def __init__(
        self, gpio_bcm: int, *, frequency: float, active_high: bool, initial_value: float
    ) -> None:
        if gpio_bcm not in HEADER_CHANNELS:
            raise ValueError(f"GPIO{gpio_bcm} has no RP1 header PWM channel")
        self._chip = _header_chip()
        self._index = str(HEADER_CHANNELS[gpio_bcm])
        self.channel = self._chip / f"pwm{self._index}"
        self._period_ns = round(1_000_000_000 / frequency)

        try:
            (self._chip / "export").write_text(self._index)
        except OSError as error:
            if error.errno == errno.EBUSY:
                raise RuntimeError(f"{self.channel} is already in use or exported") from error
            raise
        try:
            # udev updates permissions asynchronously after export.
            deadline = time.monotonic() + 1.0
            for name in ("enable", "period", "duty_cycle", "polarity"):
                while not os.access(self.channel / name, os.W_OK):
                    if time.monotonic() >= deadline:
                        raise PermissionError(
                            f"PWM attribute missing or unwritable: {self.channel / name}"
                        )
                    time.sleep(0.01)
            if (self.channel / "enable").read_text().strip() == "1":
                (self.channel / "enable").write_text("0")
            # A re-export can retain a duty longer than the new period.
            if int((self.channel / "duty_cycle").read_text()):
                (self.channel / "duty_cycle").write_text("0")
            (self.channel / "period").write_text(str(self._period_ns))
            polarity = "normal" if active_high else "inversed"
            if (self.channel / "polarity").read_text().strip() != polarity:
                (self.channel / "polarity").write_text(polarity)
            self.value = initial_value
            (self.channel / "enable").write_text("1")
        except BaseException:
            (self._chip / "unexport").write_text(self._index)
            raise

    @property
    def value(self) -> float:
        return int((self.channel / "duty_cycle").read_text()) / self._period_ns

    @value.setter
    def value(self, duty: float) -> None:
        (self.channel / "duty_cycle").write_text(str(round(duty * self._period_ns)))

    def close(self) -> None:
        try:
            (self.channel / "enable").write_text("0")
        finally:
            (self._chip / "unexport").write_text(self._index)
