"""Held BLE connection with keep-alive for one Govee device.

Govee firmware drops clients idle for ~10 s, and connecting costs 1-4 s, so
per-command connects make dimming unusable. This holds the link, keeps it
warm with 0xAA frames, and releases it after a quiet period so a multi-light
estate doesn't exhaust the adapter's concurrent-connection budget.

The `connector` is injected (production: bleak_retry_connector via light.py)
so this module stays importable and testable without bleak installed.
"""
from __future__ import annotations

import asyncio
import logging
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

from .protocol import KEEPALIVE_FRAME, UUID_CONTROL_CHARACTERISTIC

_LOGGER = logging.getLogger(__name__)

# bleak_retry_connector.establish_connection retries internally (up to 4
# attempts, ~8-60 s each; light.py caps the per-attempt timeout); wrapping
# it in another retry loop turned an unreachable lamp into a multi-minute
# service-call hang.
CONNECT_ATTEMPTS = 1
SEND_ATTEMPTS = 2

# Cold fan-out collision control.
#
# HA's light group fans out to every member in parallel: with six cold
# lights, all six start paging at t=0 against the same adapter and share
# the same per-attempt connect cap, so their timeouts fire in lockstep and
# the retries re-collide in synchronized batches -- measured cold
# group-toggle tails of 25-72 s with members flipping within milliseconds
# of each other (2026-12-20). A solo Govee connect costs 1-4 s, so cap how
# many cold connects may be in flight across all lights: every page gets a
# clean window, the timeouts desynchronize, and lights land in successive
# waves instead of one contended batch. Each BLE light is its own config
# entry, so the gate lives at module level; warm writes on held
# connections never touch it.
COLD_CONNECT_CONCURRENCY = 3

_connect_gates: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _connect_gate() -> asyncio.Semaphore:
    """The shared cold-connect gate for the running event loop.

    HA runs one loop for its lifetime; tests may run several, so gates are
    keyed by loop and held weakly to avoid pinning dead loops.
    """
    loop = asyncio.get_running_loop()
    gate = _connect_gates.get(loop)
    if gate is None:
        gate = asyncio.Semaphore(COLD_CONNECT_CONCURRENCY)
        _connect_gates[loop] = gate
    return gate


Connector = Callable[[Any, Callable[[Any], None]], Awaitable[Any]]


class GoveeConnectionError(Exception):
    """Connecting to or writing to the device failed after retries."""


class GoveeConnectionClosed(GoveeConnectionError):
    """The connection was closed while a send was already in flight."""


class GoveeConnection:
    """Owns the BLE client lifecycle for a single device."""

    def __init__(
        self,
        get_ble_device: Callable[[], Any],
        name: str,
        connector: Connector,
        keepalive_interval: float = 4.0,
        # 24 h hold (keep-warm): with the write-no-response keep-alive
        # (v0.2.4.2) the link genuinely stays warm for the whole window, so
        # any toggle after <24 h idle is an instant warm write instead of a
        # 1-4 s cold page. A wall-switched-off light is BLE-dead: its
        # keep-alive fails within ~4-8 s and _maintain releases the slot by
        # itself, so a long hold never pins a dead link. The 24 h ceiling
        # still releases lights untouched for a day. After an HA restart no
        # link is cached, so the first fan-out is cold and stays gated by
        # COLD_CONNECT_CONCURRENCY.
        hold_seconds: float = 86400.0,
        connect_retry_delay: float = 0.5,
    ) -> None:
        self._get_ble_device = get_ble_device
        self._name = name
        self._connector = connector
        self._keepalive_interval = keepalive_interval
        self._hold_seconds = hold_seconds
        self._connect_retry_delay = connect_retry_delay
        self._client: Any = None
        self._lock = asyncio.Lock()
        self._maintain_task: asyncio.Task | None = None
        self._last_activity = 0.0
        self._closed = False

    @property
    def connected(self) -> bool:
        return self._client is not None and bool(getattr(self._client, "is_connected", False))

    async def send(self, frames: list[bytes]) -> None:
        """Write control frames, connecting or reconnecting as needed."""
        async with self._lock:
            if self._closed:
                # disconnect() runs from async_will_remove_from_hass, which
                # HA also calls when an entity is removed and re-added on
                # the same object: the entity_id-change re-add path (HA
                # 2026.12 `_async_readd_on_entity_id_change`, triggered by
                # a device rename regenerating entity ids) force-removes
                # the entity, then re-adds the very same object. A send()
                # means the entity is dispatchable again, so reopen the
                # link instead of failing every command forever -- seven
                # lights 500'd on their first toggle this way on
                # 2026-12-21.
                _LOGGER.info("%s: reopening connection after disconnect", self._name)
                self._closed = False
            last_error: Exception | None = None
            for attempt in range(SEND_ATTEMPTS):
                try:
                    client = await self._ensure_connected()
                    for frame in frames:
                        await client.write_gatt_char(UUID_CONTROL_CHARACTERISTIC, frame, False)
                    self._touch()
                    return
                except GoveeConnectionClosed:
                    raise
                except GoveeConnectionError as err:
                    # A failed connect is transient -- adapter contention
                    # while a cold group fan-out reconnects several lights
                    # at once, or firmware refusing a reused slot. The old
                    # code re-raised here and dropped the command: LR2
                    # missed a cold group toggle-off this way (2026-12-20).
                    # Retry like a failed write, after a short breather so
                    # the contended adapter stack can settle.
                    last_error = err
                    _LOGGER.debug(
                        "%s: connect failed (attempt %d): %s", self._name, attempt + 1, err
                    )
                    await self._drop_client()
                    if attempt + 1 < SEND_ATTEMPTS:
                        await asyncio.sleep(self._connect_retry_delay)
                except Exception as err:  # noqa: BLE001 - any BLE failure triggers one reconnect
                    last_error = err
                    _LOGGER.debug("%s: write failed (attempt %d): %s", self._name, attempt + 1, err)
                    await self._drop_client()
            raise GoveeConnectionError(f"{self._name}: send failed after reconnect") from last_error

    async def disconnect(self) -> None:
        """Release the connection and stop the keep-alive task.

        A later send() reopens the link: HA calls this from
        async_will_remove_from_hass even when an entity is only removed
        and re-added on the same object (entity_id-change re-add path).
        """
        self._closed = True
        task = self._maintain_task
        self._maintain_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        async with self._lock:
            await self._drop_client()

    async def _ensure_connected(self) -> Any:
        if self._closed:
            raise GoveeConnectionClosed(f"{self._name}: connection closed")
        if self.connected:
            self._touch()
            return self._client
        last_error: Exception | None = None
        for _ in range(CONNECT_ATTEMPTS):
            try:
                # Gate the cold page so a parallel group fan-out cannot put
                # six lights on the adapter at once (see COLD_CONNECT_CONCURRENCY).
                async with _connect_gate():
                    self._client = await self._connector(
                        self._get_ble_device(), self._handle_disconnect
                    )
                break
            except Exception as err:  # noqa: BLE001
                last_error = err
        else:
            raise GoveeConnectionError(
                f"{self._name}: connect failed after {CONNECT_ATTEMPTS} attempts"
            ) from last_error
        self._touch()
        if self._maintain_task is None or self._maintain_task.done():
            self._maintain_task = asyncio.get_running_loop().create_task(self._maintain())
        return self._client

    def _touch(self) -> None:
        self._last_activity = asyncio.get_running_loop().time()

    def _handle_disconnect(self, client: Any) -> None:
        # A late callback from a superseded client must not clobber the
        # freshly established connection.
        if client is self._client:
            self._client = None

    async def _maintain(self) -> None:
        """Keep the held connection warm; release it after a quiet period."""
        try:
            while self.connected and not self._closed:
                await asyncio.sleep(self._keepalive_interval)
                async with self._lock:
                    if self._closed or not self.connected:
                        return
                    idle = asyncio.get_running_loop().time() - self._last_activity
                    if idle >= self._hold_seconds:
                        _LOGGER.debug("%s: idle %.0fs, releasing connection", self._name, idle)
                        await self._drop_client()
                        return
                    if idle < self._keepalive_interval:
                        # Real traffic just reset the firmware timer; skip.
                        continue
                    try:
                        # Write WITHOUT response. On H601x firmware the 2b11
                        # control characteristic is write-no-response only, so a
                        # write-with-response keep-alive is rejected with ATT
                        # WRITE_NOT_PERMITTED on a perfectly healthy link. The
                        # old response=True read that as a dead connection and
                        # dropped the link ~4 s after the last command, so no
                        # link ever stayed warm and every toggle reconnected
                        # (group toggles fanned out into 6 contended reconnects).
                        # The command writes in send() already go out
                        # write-no-response; keep the keep-alive consistent.
                        await self._client.write_gatt_char(
                            UUID_CONTROL_CHARACTERISTIC, KEEPALIVE_FRAME, False
                        )
                    except Exception as err:  # noqa: BLE001
                        _LOGGER.debug("%s: keep-alive failed: %s", self._name, err)
                        await self._drop_client()
                        return
        except asyncio.CancelledError:
            raise

    async def _drop_client(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass
