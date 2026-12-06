"""Buffer drive diagnostic I2C transactions until the hardware is closed."""

from __future__ import annotations

from collections.abc import Callable
from json import dumps
from time import monotonic_ns
from typing import TYPE_CHECKING, TextIO, TypeVar

if TYPE_CHECKING:
    from roadbot.hardware.i2c import I2CBus

_Result = TypeVar("_Result", bound=bytes | int | None)


class DriveTrace:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    def record(self, event: str, **fields: object) -> None:
        self.events.append({"event": event, "monotonic_ns": monotonic_ns(), **fields})

    def write(self, output: TextIO) -> None:
        output.writelines(dumps(event) + "\n" for event in self.events)


class TracedI2CBus:
    """Record request bytes, replies, and host-side results without extra bus traffic."""

    def __init__(self, bus: I2CBus, trace: DriveTrace) -> None:
        self.bus = bus
        self.trace = trace

    def _transfer(
        self,
        operation: str,
        address: int,
        request: bytes,
        read_length: int,
        call: Callable[[], _Result],
    ) -> _Result:
        fields: dict[str, object] = {
            "operation": operation,
            "address": f"0x{address:02x}",
            "request_hex": request.hex(" "),
            "read_length": read_length,
        }
        started = monotonic_ns()
        try:
            result = call()
        except (OSError, KeyboardInterrupt) as error:
            fields["status"] = "error"
            fields["error"] = f"{type(error).__name__}: {error}"
            raise
        else:
            fields["status"] = "ok"
            if isinstance(result, bytes):
                fields["response_hex"] = result.hex(" ")
            elif isinstance(result, int):
                fields["response_hex"] = f"{result:02x}"
            return result
        finally:
            self.trace.record("i2c", started_ns=started, **fields)

    def read_byte_data(self, address: int, register: int) -> int:
        return self._transfer(
            "read_byte_data",
            address,
            bytes([register]),
            1,
            lambda: self.bus.read_byte_data(address, register),
        )

    def write_byte_data(self, address: int, register: int, value: int) -> None:
        self._transfer(
            "write_byte_data",
            address,
            bytes([register, value]),
            0,
            lambda: self.bus.write_byte_data(address, register, value),
        )

    def write_block_data(self, address: int, register: int, data: bytes) -> None:
        self._transfer(
            "write_block_data",
            address,
            bytes([register]) + data,
            0,
            lambda: self.bus.write_block_data(address, register, data),
        )

    def write_then_read(self, address: int, write: bytes, read_length: int) -> bytes:
        return self._transfer(
            "write_then_read",
            address,
            write,
            read_length,
            lambda: self.bus.write_then_read(address, write, read_length),
        )

    def close(self) -> None:
        self.bus.close()
