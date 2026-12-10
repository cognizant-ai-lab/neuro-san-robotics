"""Play reflected GPT-Live PCM through the server's normal speaker device."""

import asyncio
import logging
import platform
from collections import deque
from collections.abc import Callable
from functools import partial
from time import monotonic

LOGGER = logging.getLogger(__name__)
PCM_BYTES_PER_MILLISECOND = 48  # Mono, 24 kHz, signed 16-bit little-endian.
MAX_QUEUED_PACKETS = 3
PIPE_BUFFER_BYTES = PCM_BYTES_PER_MILLISECOND * 200
TRAILING_SILENCE_MS = 400
IDLE_SECONDS = 0.7
PLAYER_START_SECONDS = 6.0
PLAYER_DRAIN_SECONDS = 0.5
RETRY_SECONDS = 3.0


class LiveSpeaker:
    """Own one bounded PCM queue and interruptible player on the Live event loop."""

    def __init__(self, on_error: Callable[[str], None] | None = None) -> None:
        """Defer all playback setup until the first nonsilent audio arrives."""
        self._on_error = on_error
        self._pending: deque[bytes] = deque(maxlen=MAX_QUEUED_PACKETS)
        self._ready = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._player: asyncio.subprocess.Process | None = None
        self._generation = 0
        self._last_end_ms = -1
        self._last_signal_ms: int | None = None
        self._retry_at = 0.0
        self._closed = False

    def enqueue(self, pcm: bytes, start_ms: int, end_ms: int) -> None:
        """Accept a reflected packet without waiting for speaker setup or playback."""
        if self._closed or not pcm or len(pcm) % 2 or start_ms < 0 or end_ms <= max(start_ms, self._last_end_ms):
            return
        overlap_ms = max(self._last_end_ms - start_ms, 0)
        self._last_end_ms = end_ms
        pcm = pcm[overlap_ms * PCM_BYTES_PER_MILLISECOND:]
        if not pcm or monotonic() < self._retry_at:
            return
        if pcm.count(b"\0") != len(pcm):
            self._last_signal_ms = end_ms
        elif self._last_signal_ms is None or end_ms - self._last_signal_ms > TRAILING_SILENCE_MS:
            return

        self._pending.append(pcm)
        self._ready.set()
        self._start_worker()

    def interrupt(self) -> None:
        """Discard queued audio and signal the active player without waiting for it."""
        self._generation += 1
        self._pending.clear()
        self._last_signal_ms = None
        self._ready.set()
        if self._player is not None:
            self._stop_player(self._player)

    async def close(self) -> None:
        """Stop playback, reap the process, and prevent any future playback."""
        self._closed = True
        self.interrupt()
        worker = self._worker
        if worker is not None:
            try:
                async with asyncio.timeout(2 * PLAYER_DRAIN_SECONDS):
                    await worker
            except TimeoutError:
                LOGGER.warning("Live speaker shutdown timed out")

    def _start_worker(self) -> None:
        """Start a worker after the previous generation's process is reaped."""
        if self._worker is None and self._pending and not self._closed:
            self._worker = asyncio.create_task(self._play(self._generation))

    async def _play(self, generation: int) -> None:
        """Write one generation's PCM, restarting the player on the next generation."""
        player: asyncio.subprocess.Process | None = None
        failed = False
        try:
            async with asyncio.timeout(PLAYER_START_SECONDS):
                command, prepare_pcm = await asyncio.to_thread(self._prepare_playback)
                if generation != self._generation:
                    return
                player = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE)
                self._player = player
            stream = player.stdin
            if stream is None:
                raise OSError("Speaker process has no input stream")
            stream.transport.set_write_buffer_limits(high=PIPE_BUFFER_BYTES)

            while generation == self._generation:
                if not self._pending:
                    self._ready.clear()
                    try:
                        async with asyncio.timeout(IDLE_SECONDS):
                            await self._ready.wait()
                    except TimeoutError:
                        break
                    continue

                pcm = self._pending.popleft()
                stream.write(prepare_pcm(pcm) if prepare_pcm is not None else pcm)
                async with asyncio.timeout(PLAYER_DRAIN_SECONDS):
                    await stream.drain()
        except (ImportError, OSError, RuntimeError, TimeoutError, ValueError) as error:
            failed = True
            if generation == self._generation:
                self._report_failure(error)
        finally:
            try:
                if player is not None:
                    await self._reap_player(player, stop=failed or generation != self._generation)
                    if not failed and generation == self._generation and player.returncode not in (0, None):
                        self._report_failure(OSError(f"Player exited with status {player.returncode}"))
            finally:
                self._player = None
                self._worker = None
                self._start_worker()

    @staticmethod
    def _prepare_playback() -> tuple[tuple[str, ...], Callable[[bytes], bytes] | None]:
        """Set up the configured native device and return its streaming command."""
        system = platform.system()
        if system == "Linux":
            # Reuse the legacy device, VUI route, mixer, and PCM conversion on Jetson.
            from coded_tools.unigo2 import tts_go2

            device = tts_go2._RESOLVED_ALSA_DEVICE
            tts_go2._ensure_onboard_speaker_enabled(device)
            tts_go2._set_alsa_volume()
            # The onboard APE route needs 48 kHz. Legacy WAV playback is hardware-tested;
            # the equivalent raw streaming format needs validation on the physical robot.
            rate = tts_go2.ONBOARD_PCM_RATE if tts_go2._is_onboard_audio_device(device) else tts_go2.OPENAI_PCM_RATE
            prepare_pcm = partial(tts_go2._prepare_openai_pcm_chunk, gain=tts_go2.OPENAI_VOLUME_GAIN, device=device)
            return (
                ("aplay", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-r", str(rate), "-c", "1",
                 "--buffer-time=100000", "--period-time=20000", "-"),
                prepare_pcm,
            )
        if system == "Darwin":
            return (
                ("ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "-f", "s16le", "-sample_rate", "24000",
                 "-ch_layout", "mono", "-probesize", "32", "-analyzeduration", "1", "-i", "pipe:0"),
                None,
            )
        raise OSError(f"Live speaker playback is unavailable on {system}")

    def _report_failure(self, error: Exception) -> None:
        """Report failures once per retry period and discard audio from the failed player."""
        self._retry_at = monotonic() + RETRY_SECONDS
        self._pending.clear()
        self._last_signal_ms = None
        LOGGER.warning("Live speaker playback failed: %s", error)
        if self._on_error is not None:
            self._on_error("The robot speaker is unavailable. Check the server audio settings.")

    @staticmethod
    def _stop_player(player: asyncio.subprocess.Process) -> None:
        """Signal a player that may have exited between a status check and the signal."""
        if player.returncode is None:
            try:
                player.terminate()
            except ProcessLookupError:
                pass  # The player exited before the signal arrived.

    @classmethod
    async def _reap_player(cls, player: asyncio.subprocess.Process, *, stop: bool) -> None:
        """Drain a normal ending or stop a canceled process, with bounded cleanup."""
        if stop:
            cls._stop_player(player)
        if player.stdin is not None:
            player.stdin.close()
        try:
            async with asyncio.timeout(PLAYER_DRAIN_SECONDS):
                await player.wait()
        except (TimeoutError, asyncio.CancelledError):
            if player.returncode is None:
                try:
                    player.kill()
                except ProcessLookupError:
                    return
            try:
                async with asyncio.timeout(PLAYER_DRAIN_SECONDS):
                    await player.wait()
            except TimeoutError:
                LOGGER.warning("Could not reap the Live speaker process after killing it")
