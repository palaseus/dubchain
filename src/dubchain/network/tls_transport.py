"""Mutually authenticated, pinned TLS streams for operator-managed node networks.

This is a transport boundary, not chain synchronization or fork choice. Each side
must provision a trusted CA, its own certificate and expected remote fingerprints.
"""

import asyncio
from dataclasses import dataclass
import hashlib
import logging
import math
import ssl
import socket

from .security import DDoSProtection, SecurityConfig

logger = logging.getLogger(__name__)


def client_context(ca_file, cert_file, key_file):
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(ca_file))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(str(cert_file), str(key_file))
    return context


def server_context(ca_file, cert_file, key_file):
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=str(ca_file))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(str(cert_file), str(key_file))
    return context


@dataclass(frozen=True)
class TransportConfig:
    network_id: str
    max_frame_size: int = 1024 * 1024
    max_connections: int = 100
    timeout: float = 10.0

    def __post_init__(self):
        if (
            not isinstance(self.network_id, str)
            or not 1 <= len(self.network_id.encode()) <= 128
        ):
            raise ValueError("A bounded network ID is required")
        for name in ("max_frame_size", "max_connections"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}")
        if not 256 <= self.max_frame_size <= 1024 * 1024:
            raise ValueError("Frame size must be between 256 bytes and 1 MiB")
        if (
            isinstance(self.timeout, bool)
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Timeout must be positive and finite")

    def handshake(self):
        return b"DUBCHAIN-TLS-1\0" + self.network_id.encode()


def _fingerprint(writer):
    connection = writer.get_extra_info("ssl_object")
    certificate = (
        connection.getpeercert(binary_form=True) if connection is not None else None
    )
    if not certificate:
        raise ValueError("A verified peer certificate is required")
    return hashlib.sha256(certificate).hexdigest()


def _check_context(context, client):
    if (
        not isinstance(context, ssl.SSLContext)
        or context.verify_mode != ssl.CERT_REQUIRED
    ):
        raise ValueError("Mutually authenticated TLS is required")
    if context.minimum_version < ssl.TLSVersion.TLSv1_3:
        raise ValueError("TLS 1.3 or newer is required")
    if client and not context.check_hostname:
        raise ValueError("TLS hostname verification is required")


def _check_fingerprint(value):
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError("A SHA256 certificate fingerprint is required")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise ValueError("Invalid certificate fingerprint") from error
    return value.lower()


class SecureConnection:
    def __init__(self, reader, writer, config):
        self.reader, self.writer, self.config = reader, writer, config
        self.peer_fingerprint = _fingerprint(writer)
        self._write_lock, self._read_lock = asyncio.Lock(), asyncio.Lock()

    @classmethod
    async def connect(
        cls, host, port, context, config, expected_fingerprint, server_hostname=None
    ):
        _check_context(context, client=True)
        expected_fingerprint = _check_fingerprint(expected_fingerprint)
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                host,
                port,
                ssl=context,
                server_hostname=server_hostname or host,
                ssl_handshake_timeout=config.timeout,
                ssl_shutdown_timeout=config.timeout,
            ),
            config.timeout,
        )
        connection = None
        try:
            connection = cls(reader, writer, config)
            if connection.peer_fingerprint != expected_fingerprint:
                raise ValueError("Remote certificate fingerprint mismatch")
            await connection.send(config.handshake())
            if await connection.receive() != config.handshake():
                raise ValueError("Remote network ID or protocol mismatch")
            return connection
        except BaseException:
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), config.timeout)
            except (OSError, asyncio.TimeoutError):
                pass
            raise

    async def send(self, payload):
        if (
            not isinstance(payload, bytes)
            or not 0 < len(payload) <= self.config.max_frame_size
        ):
            raise ValueError("Invalid frame payload or size")
        async with self._write_lock:
            self.writer.write(len(payload).to_bytes(4, "big") + payload)
            await asyncio.wait_for(self.writer.drain(), self.config.timeout)

    async def receive(self):
        async with self._read_lock:
            try:
                async with asyncio.timeout(self.config.timeout):
                    size = int.from_bytes(await self.reader.readexactly(4), "big")
                    if not 0 < size <= self.config.max_frame_size:
                        raise ValueError("Invalid incoming frame size")
                    return await self.reader.readexactly(size)
            except BaseException:
                self.writer.close()
                raise

    async def close(self):
        self.writer.close()
        try:
            await asyncio.wait_for(self.writer.wait_closed(), self.config.timeout)
        except (OSError, asyncio.TimeoutError):
            pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()


class TLSMessageServer:
    """Bounded TLS listener. Only pinned peers on the same network reach handler."""

    def __init__(
        self, context, config, allowed_fingerprints, handler, security_config=None
    ):
        _check_context(context, client=False)
        allowed = {_check_fingerprint(value) for value in allowed_fingerprints}
        if not allowed:
            raise ValueError("At least one trusted peer fingerprint is required")
        self.context, self.config, self.allowed, self.handler = (
            context,
            config,
            allowed,
            handler,
        )
        self.admission = DDoSProtection(security_config or SecurityConfig())
        self.server = None
        self._tasks, self._connections = set(), set()
        self._closing = False
        self._accept_task = None
        self._pending_sockets = set()
        self._lifecycle_lock = asyncio.Lock()

    async def start(self, host="127.0.0.1", port=0):
        async with self._lifecycle_lock:
            return await self._start(host, port)

    async def _start(self, host, port):
        if self.server is not None:
            raise RuntimeError("Server already started")
        self._closing = False
        loop = asyncio.get_running_loop()
        addresses = await loop.getaddrinfo(
            host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
        )
        if not addresses:
            raise OSError("No listen address available")
        family, kind, protocol, _, address = addresses[0]
        listener = socket.socket(family, kind, protocol)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            listener.bind(address)
            listener.listen(self.config.max_connections)
            listener.setblocking(False)
        except BaseException:
            listener.close()
            raise
        self.server = listener
        self._accept_task = asyncio.create_task(self._accept_connections())
        return listener.getsockname()

    async def _accept_connections(self):
        loop = asyncio.get_running_loop()
        while not self._closing:
            try:
                raw_socket, address = await loop.sock_accept(self.server)
            except OSError:
                if self._closing:
                    return
                raise
            ip = address[0]
            if (
                self._closing
                or len(self._tasks) >= self.config.max_connections
                or not self.admission.acquire_connection(ip)
            ):
                raw_socket.close()
                continue
            self._pending_sockets.add(raw_socket)
            task = asyncio.create_task(self._negotiate(raw_socket, ip))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _negotiate(self, raw_socket, ip):
        writer = None
        try:
            loop = asyncio.get_running_loop()
            reader = asyncio.StreamReader(limit=self.config.max_frame_size + 4)
            protocol = asyncio.StreamReaderProtocol(reader)
            transport, _ = await loop.connect_accepted_socket(
                lambda: protocol,
                raw_socket,
                ssl=self.context,
                ssl_handshake_timeout=self.config.timeout,
                ssl_shutdown_timeout=self.config.timeout,
            )
            self._pending_sockets.discard(raw_socket)
            writer = asyncio.StreamWriter(transport, protocol, reader, loop)
            await self._serve(reader, writer)
        except (OSError, ValueError, asyncio.TimeoutError, ConnectionError):
            logger.debug("TLS negotiation rejected")
        finally:
            self._pending_sockets.discard(raw_socket)
            if writer is None:
                raw_socket.close()
            self.admission.release_connection(ip)

    async def _serve(self, reader, writer):
        connection = None
        try:
            connection = SecureConnection(reader, writer, self.config)
            self._connections.add(connection)
            if connection.peer_fingerprint not in self.allowed:
                return
            if await connection.receive() != self.config.handshake():
                return
            await connection.send(self.config.handshake())
            while not self._closing:
                payload = await connection.receive()
                response = await asyncio.wait_for(
                    self.handler(connection.peer_fingerprint, payload),
                    self.config.timeout,
                )
                if response is not None:
                    await connection.send(response)
        except (ValueError, OSError, asyncio.TimeoutError, asyncio.IncompleteReadError):
            logger.debug("TLS peer disconnected or rejected")
        except Exception:
            logger.exception("TLS peer handler failed")
        finally:
            if connection is not None:
                self._connections.discard(connection)
                await connection.close()
            else:
                writer.close()
                try:
                    await asyncio.wait_for(writer.wait_closed(), self.config.timeout)
                except (OSError, asyncio.TimeoutError):
                    pass

    async def stop(self):
        async with self._lifecycle_lock:
            await self._stop()

    async def _stop(self):
        self._closing = True
        if self.server is not None:
            self.server.close()
            self.server = None
        if self._accept_task is not None:
            self._accept_task.cancel()
            await asyncio.gather(self._accept_task, return_exceptions=True)
            self._accept_task = None
        for raw_socket in list(self._pending_sockets):
            raw_socket.close()
        for connection in list(self._connections):
            connection.writer.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
        self._connections.clear()
        self._pending_sockets.clear()
