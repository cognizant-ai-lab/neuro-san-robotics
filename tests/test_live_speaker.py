"""Exercise the Live speaker without starting an audio process or touching hardware."""

import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import Mock
from unittest.mock import call
from unittest.mock import patch

from apps.conscious_assistant.live_speaker import LiveSpeaker
from apps.conscious_assistant.live_speaker import PCM_BYTES_PER_MILLISECOND


class LiveSpeakerTests(IsolatedAsyncioTestCase):
    """Cover playback, interruption, and restart through the public API."""

    async def asyncSetUp(self) -> None:
        """Install a fake playback command and create an idle session speaker."""
        self.report_error = Mock()
        self.speaker = LiveSpeaker(on_error=self.report_error)
        self.addAsyncCleanup(self.speaker.close)
        self.prepare = self.enterContext(patch.object(LiveSpeaker, "_prepare_playback", return_value=(("fake",), None)))
        self.spawn = self.enterContext(patch("apps.conscious_assistant.live_speaker.asyncio.create_subprocess_exec"))

    @staticmethod
    def _player() -> MagicMock:
        """Model a process that closes or terminates without touching a device."""
        player = MagicMock(spec=asyncio.subprocess.Process)
        player.returncode = None
        player.stdin = MagicMock(spec=asyncio.StreamWriter)
        player.stdin.drain = AsyncMock()
        player.wait = AsyncMock(return_value=0)
        player.terminate.side_effect = lambda: setattr(player, "returncode", -15)
        return player

    @staticmethod
    def _pcm(sample: int) -> bytes:
        """Generate one millisecond of synthetic signed 16-bit PCM."""
        return bytes((sample, 0)) * (PCM_BYTES_PER_MILLISECOND // 2)

    @staticmethod
    async def _wait_for_writes(player: MagicMock, count: int) -> None:
        """Wait for the worker to deliver a known number of PCM packets."""
        async with asyncio.timeout(1):
            while player.stdin.write.call_count < count:
                await asyncio.sleep(0.001)

    async def test_silence_and_replays_do_not_start_or_repeat_playback(self) -> None:
        """Skip initial silence and remove only the already consumed part of a replay."""
        player = self._player()
        self.spawn.return_value = player
        self.speaker.enqueue(self._pcm(0), 0, 1)
        await asyncio.sleep(0)
        self.prepare.assert_not_called()
        self.spawn.assert_not_called()
        first = self._pcm(1) + self._pcm(2)
        next_sample = self._pcm(3)
        self.speaker.enqueue(first, 1, 3)
        self.speaker.enqueue(first, 1, 3)
        self.speaker.enqueue(self._pcm(2) + next_sample, 2, 4)

        await self._wait_for_writes(player, 2)
        self.assertEqual(player.stdin.write.call_args_list, [call(first), call(next_sample)])

    async def test_interrupt_clears_backlog_and_restarts_for_next_audio(self) -> None:
        """A canceled player releases the speaker and queued old samples cannot leak."""
        first = self._player()
        second = self._player()
        self.spawn.side_effect = [first, second]
        resume_drain = asyncio.Event()
        first.stdin.drain.side_effect = resume_drain.wait
        self.speaker.enqueue(self._pcm(1), 0, 1)
        await self._wait_for_writes(first, 1)
        self.speaker.enqueue(self._pcm(2), 1, 2)

        self.speaker.interrupt()
        first.terminate.assert_called_once()
        self.speaker.enqueue(self._pcm(3), 2, 3)
        resume_drain.set()

        await self._wait_for_writes(second, 1)
        first.stdin.write.assert_called_once_with(self._pcm(1))
        second.stdin.write.assert_called_once_with(self._pcm(3))
        first.wait.assert_awaited_once()
        await self.speaker.close()
        self.speaker.enqueue(self._pcm(4), 3, 4)
        self.assertEqual(self.spawn.await_count, 2)
        second.terminate.assert_called_once()
        second.wait.assert_awaited_once()

    async def test_interrupt_during_process_start_never_writes_old_audio(self) -> None:
        """Reap a player created just after interruption before starting its replacement."""
        first = self._player()
        second = self._player()
        self.start_entered = asyncio.Event()
        self.resume_start = asyncio.Event()
        self.spawn.side_effect = self._slow_start
        self.players = iter((first, second))
        self.speaker.enqueue(self._pcm(1), 0, 1)
        await asyncio.wait_for(self.start_entered.wait(), timeout=1)

        self.speaker.interrupt()
        self.speaker.enqueue(self._pcm(2), 1, 2)
        self.resume_start.set()

        await self._wait_for_writes(second, 1)
        first.stdin.write.assert_not_called()
        first.terminate.assert_called_once()
        first.wait.assert_awaited_once()
        second.stdin.write.assert_called_once_with(self._pcm(2))

    async def _slow_start(self, *_command: str, **_options: int) -> MagicMock:
        """Pause process creation at the point where a barge-in can race it."""
        self.start_entered.set()
        await self.resume_start.wait()
        return next(self.players)

    async def test_queue_is_bounded_while_player_starts(self) -> None:
        """Retain the newest packets when playback falls behind the provider."""
        player = self._player()
        self.start_entered = asyncio.Event()
        self.resume_start = asyncio.Event()
        self.spawn.side_effect = self._slow_start
        self.players = iter((player,))
        self.speaker.enqueue(self._pcm(1), 0, 1)
        await asyncio.wait_for(self.start_entered.wait(), timeout=1)
        for sample in range(2, 6):
            self.speaker.enqueue(self._pcm(sample), sample - 1, sample)
        self.resume_start.set()

        await self._wait_for_writes(player, 3)
        self.assertEqual(player.stdin.write.call_args_list, [call(self._pcm(sample)) for sample in (3, 4, 5)])

    async def test_process_failure_is_reported_and_does_not_retry_each_packet(self) -> None:
        """A missing playback command must not cause a subprocess storm."""
        self.spawn.side_effect = FileNotFoundError("fake")
        with self.assertLogs("apps.conscious_assistant.live_speaker", "WARNING"):
            self.speaker.enqueue(self._pcm(1), 0, 1)
            async with asyncio.timeout(1):
                while not self.report_error.called:
                    await asyncio.sleep(0.001)
        for sample in range(2, 6):
            self.speaker.enqueue(self._pcm(sample), sample - 1, sample)
        await asyncio.sleep(0)

        self.report_error.assert_called_once()
        self.spawn.assert_awaited_once()
