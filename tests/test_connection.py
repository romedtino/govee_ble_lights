"""GoveeConnection: held connection, keep-alive, idle release, retry.

Behavior anchored to the live H601C findings (2026-08-30): the device kills
idle BLE clients after ~10 s, so the connection must stay warm with 0xAA
keep-alives between commands, and per-command reconnects are what made the
upstream integration unusably slow.
"""
import asyncio

import pytest

from gbl.connection import COLD_CONNECT_CONCURRENCY, GoveeConnection, GoveeConnectionError
from gbl.protocol import KEEPALIVE_FRAME, UUID_CONTROL_CHARACTERISTIC

POWER_ON = bytes([0x33, 0x01, 0x01] + [0x00] * 16 + [0x33])
POWER_OFF = bytes([0x33, 0x01, 0x00] + [0x00] * 16 + [0x32])


class FakeClient:
    def __init__(self, fail_writes: int = 0):
        self.writes: list[tuple[str, bytes]] = []
        self.fail_writes = fail_writes
        self.is_connected = True
        self.disconnected_callback = None

    async def write_gatt_char(self, uuid, data, response=False):
        if self.fail_writes > 0:
            self.fail_writes -= 1
            raise RuntimeError("simulated write failure")
        self.writes.append((uuid, bytes(data)))

    async def disconnect(self):
        self.is_connected = False

    def drop_from_remote(self):
        """Simulate the device closing the link (e.g. idle timeout)."""
        self.is_connected = False
        if self.disconnected_callback is not None:
            self.disconnected_callback(self)

    def control_writes(self) -> list[bytes]:
        return [d for (u, d) in self.writes if d != KEEPALIVE_FRAME]

    def keepalive_writes(self) -> list[bytes]:
        return [d for (u, d) in self.writes if d == KEEPALIVE_FRAME]


def make_connector(clients: list, fail_connects: int = 0):
    async def connector(ble_device, disconnected_callback):
        connector.calls += 1
        if connector.fail_connects > 0:
            connector.fail_connects -= 1
            raise RuntimeError("simulated connect failure")
        client = clients.pop(0)
        client.disconnected_callback = disconnected_callback
        return client

    connector.calls = 0
    connector.fail_connects = fail_connects
    return connector


def make_connection(connector, **kwargs) -> GoveeConnection:
    defaults = {"keepalive_interval": 10.0, "hold_seconds": 60.0}
    defaults.update(kwargs)
    return GoveeConnection(
        get_ble_device=lambda: object(),
        name="test-light",
        connector=connector,
        **defaults,
    )


async def test_send_connects_and_writes_frames_in_order():
    client = FakeClient()
    connector = make_connector([client])
    conn = make_connection(connector)

    await conn.send([POWER_ON, POWER_OFF])

    assert connector.calls == 1
    assert client.control_writes() == [POWER_ON, POWER_OFF]
    assert all(u == UUID_CONTROL_CHARACTERISTIC for (u, _) in client.writes)
    await conn.disconnect()


async def test_second_send_reuses_held_connection():
    client = FakeClient()
    connector = make_connector([client])
    conn = make_connection(connector)

    await conn.send([POWER_ON])
    await conn.send([POWER_OFF])

    assert connector.calls == 1
    assert client.control_writes() == [POWER_ON, POWER_OFF]
    await conn.disconnect()


async def test_write_failure_reconnects_and_retries():
    failing = FakeClient(fail_writes=1)
    fresh = FakeClient()
    connector = make_connector([failing, fresh])
    conn = make_connection(connector)

    await conn.send([POWER_ON])

    assert connector.calls == 2
    assert fresh.control_writes() == [POWER_ON]
    await conn.disconnect()


async def test_connect_failure_raises_instead_of_returning_none():
    connector = make_connector([], fail_connects=99)
    conn = make_connection(connector, connect_retry_delay=0.0)

    with pytest.raises(GoveeConnectionError):
        await conn.send([POWER_ON])


async def test_connect_failure_is_retried_not_dropped():
    # A cold group fan-out can fail a connect on adapter contention (or
    # firmware refusing a reused slot). The command must be retried, not
    # dropped: send() used to re-raised connect errors immediately, and
    # LR2 missed a cold group toggle-off this way on 2026-12-20.
    first, second = FakeClient(), FakeClient()
    connector = make_connector([first, second], fail_connects=1)
    conn = make_connection(connector, connect_retry_delay=0.0)

    await conn.send([POWER_ON])

    assert connector.calls == 2
    assert first.control_writes() == [POWER_ON]
    await conn.disconnect()


async def test_keepalives_flow_while_connection_held():
    client = FakeClient()
    connector = make_connector([client])
    conn = make_connection(connector, keepalive_interval=0.05, hold_seconds=60.0)

    await conn.send([POWER_ON])
    await asyncio.sleep(0.24)

    assert len(client.keepalive_writes()) >= 2
    await conn.disconnect()


async def test_keepalive_written_without_response():
    # H601x firmware exposes the 2b11 control characteristic as
    # write-no-response only. A write-with-response keep-alive is rejected
    # with ATT WRITE_NOT_PERMITTED on a perfectly healthy link; the old code
    # read that as a dead connection and dropped the link ~4 s after the last
    # command, so no link ever stayed warm and every toggle reconnected.
    # Pin every write (commands and keep-alives) to write-no-response.
    seen: list[tuple[str, bytes, bool]] = []

    class RespClient:
        is_connected = True
        disconnected_callback = None

        async def write_gatt_char(self, uuid, data, response=False):
            seen.append((uuid, bytes(data), response))

        async def disconnect(self):
            self.is_connected = False

    client = RespClient()

    async def connector(ble_device, disconnected_callback):
        client.disconnected_callback = disconnected_callback
        return client

    conn = make_connection(connector, keepalive_interval=0.05, hold_seconds=60.0)
    await conn.send([POWER_ON])
    await asyncio.sleep(0.16)

    keepalives = [r for (u, d, r) in seen if d == KEEPALIVE_FRAME]
    assert keepalives, "expected at least one keep-alive write"
    assert all(r is False for r in keepalives), "keep-alive must be write-no-response"
    assert all(r is False for (_, _, r) in seen), "every write must be write-no-response"
    await conn.disconnect()


async def test_idle_connection_released_after_hold_period():
    client = FakeClient()
    connector = make_connector([client])
    conn = make_connection(connector, keepalive_interval=0.05, hold_seconds=0.12)

    await conn.send([POWER_ON])
    await asyncio.sleep(0.3)

    assert conn.connected is False
    assert client.is_connected is False


async def test_remote_disconnect_then_next_send_reconnects():
    first = FakeClient()
    second = FakeClient()
    connector = make_connector([first, second])
    conn = make_connection(connector)

    await conn.send([POWER_ON])
    first.drop_from_remote()
    assert conn.connected is False

    await conn.send([POWER_OFF])

    assert connector.calls == 2
    assert second.control_writes() == [POWER_OFF]
    await conn.disconnect()


async def test_send_after_disconnect_reopens_the_link():
    # HA calls async_will_remove_from_hass (-> disconnect) when an entity
    # is removed and re-added on the same object -- the entity_id-change
    # re-add path (a device rename regenerating entity ids; 2026-12-21 all
    # seven new lights 500'd on their first toggle). A re-added entity must
    # not fail every command forever: send() reopens the held link.
    first, second = FakeClient(), FakeClient()
    connector = make_connector([first, second])
    conn = make_connection(connector, keepalive_interval=0.05, hold_seconds=60.0)

    await conn.send([POWER_ON])
    await conn.disconnect()
    assert conn.connected is False

    await conn.send([POWER_OFF])

    assert connector.calls == 2
    assert second.control_writes() == [POWER_OFF]

    # The keep-alive task must restart on the reopened link.
    await asyncio.sleep(0.24)
    assert second.keepalive_writes()
    await conn.disconnect()


async def test_stale_disconnect_callback_does_not_clobber_new_client():
    first = FakeClient(fail_writes=1)
    second = FakeClient()
    connector = make_connector([first, second])
    conn = make_connection(connector)
    await conn.send([POWER_ON])          # first write fails -> reconnect to second
    first.drop_from_remote()             # late callback from superseded client
    assert conn.connected is True
    await conn.disconnect()


async def test_cold_connects_are_throttled_by_shared_gate():
    # HA's light group fans out in parallel: six cold lights all start
    # paging at t=0 and share the per-attempt connect cap, so their
    # timeouts fire in lockstep and the retries re-collide in synchronized
    # batches (measured cold group-toggle tails of 25-72 s, 2026-12-20).
    # The shared gate caps in-flight cold connects across all instances so
    # pages land in clean waves instead of one contended batch.
    in_flight = 0
    peak = 0
    release = asyncio.Event()

    async def slow_connector(ble_device, disconnected_callback):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await release.wait()
        in_flight -= 1
        client = FakeClient()
        client.disconnected_callback = disconnected_callback
        return client

    # One more connection than the gate allows: the extra must queue.
    conns = [make_connection(slow_connector) for _ in range(COLD_CONNECT_CONCURRENCY + 1)]
    tasks = [asyncio.create_task(c.send([POWER_ON])) for c in conns]
    await asyncio.sleep(0.05)
    assert peak == COLD_CONNECT_CONCURRENCY, "gate must cap concurrent cold connects"

    release.set()
    await asyncio.gather(*tasks)
    assert peak == COLD_CONNECT_CONCURRENCY
    for c in conns:
        assert c.connected
        await c.disconnect()


async def test_warm_write_bypasses_the_connect_gate():
    # Toggling a room again inside the hold window must stay instant:
    # writes on a held connection never queue behind the cold-connect
    # gate, even when the gate is fully occupied by other lights.
    warm_client = FakeClient()
    warm = make_connection(make_connector([warm_client]))
    await warm.send([POWER_ON])  # establish + hold the connection

    # Now exhaust the shared gate with blocking cold connects.
    release = asyncio.Event()

    async def blocking_connector(ble_device, disconnected_callback):
        await release.wait()
        client = FakeClient()
        client.disconnected_callback = disconnected_callback
        return client

    blockers = [make_connection(blocking_connector) for _ in range(COLD_CONNECT_CONCURRENCY)]
    tasks = [asyncio.create_task(c.send([POWER_ON])) for c in blockers]
    await asyncio.sleep(0.05)  # gate now fully occupied

    # The warm write must land without waiting for a gate slot.
    await asyncio.wait_for(warm.send([POWER_OFF]), timeout=1.0)
    assert warm_client.control_writes() == [POWER_ON, POWER_OFF]

    release.set()
    await asyncio.gather(*tasks)
    await warm.disconnect()
    for c in blockers:
        await c.disconnect()
