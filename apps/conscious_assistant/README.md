# Conscious Agent

The **Conscious Agent** receives events from the [Flask app](interface_flask.py) and the Neuro SAN scheduler.

## Note

- The native runtime periodically captures the scene without invoking an LLM.
- The agent's memory tools store facts locally. See [list_topics.py](../../coded_tools/kwik_agents/list_topics.py).

---

## File

[conscious_agent.hocon](../../registries/conscious_agent.hocon)

---

## Prerequisites

Install the requirements and start the app from the repository root.

```sh
pip install -r requirements.txt
python -m apps.conscious_assistant.interface_flask
```

---

## Description

Open the Flask URL in your browser to interact with the assistant. The assistant wakes for conversation,
camera and navigation events, and periodic initiations. It can also remember facts across requests.

The hocon file includes an example of calling a coded_tool in a non-default path. This is for the memory operations, for
which the kwik_agents coded tools are reused here.

---

## Conversation model

### Live Voice

Set `CONSCIOUS_LIVE_VOICE=1` and `OPENAI_API_KEY` in the Flask process environment before startup.
The key's OpenAI project needs GPT-Live access. `CONSCIOUS_LIVE_MODEL` defaults to `gpt-live-1.1`.
Open the robot's HTTPS page and grant microphone access when Live Voice starts. The existing floating voice
control shows its status and can resume listening. WebRTC uses the browser's microphone. The server plays Live
audio through the robot's configured speaker. On Linux it uses ALSA and the same `GO2_TTS_DEVICE` as legacy speech.
On macOS, local development uses `ffplay` through the system output device.
Use the robot UI on a trusted network or behind authentication and restrict direct access to Neuro SAN's port 8188.

GPT-Live handles brief small talk and delegates substantive requests to `conscious_agent`. Ask “What can you do?”
or name `conscious_agent` to test the handoff. Chat History shows spoken replies as they arrive. The Thoughts pane
shows what the microphone heard, handoff status, and updates from the agent. During a Live session, each Thought
the agent publishes gives Live Voice silent, timestamped context. Speak over playback or press the mic
button to interrupt. The floating voice control can stop the session or start it again after a failure.
Text remains available.
Agent announcements use local TTS when Live is off. When running Neuro SAN separately, use the same
`CONSCIOUS_UI_EVENT_TOKEN` and local `CONSCIOUS_UI_EVENT_ENDPOINT` as Flask.

### Camera preview

Latest View uses the camera on the machine running Neuro SAN. For a local Mac with Live Voice enabled, grant camera
access to the app launching Python, such as Terminal, in **System Settings → Privacy & Security → Camera**, then
restart. Set `VISION_CAMERA_SOURCE=0` to select the first webcam when automatic selection picks a different device.
A browser connected to a remote robot shows that robot's camera. Latest View shows the first usable frame and
continues refreshing every 15 seconds while analysis runs. Detections appear when analysis finishes for the current
frame. Proactive greetings use recent detections.
Ask “What do you see right now?” to have Live Voice consult `conscious_agent` for the latest analyzed frame.
The answer uses the native camera detections and recognized names. Ask “Who do you recognize?” for names from
the latest view. A fresh frame may have no detections or no recognized faces.

### Periodic conversation

The [robot manifest](../../registries/manifest.hocon) wakes `conscious_agent` every 15 seconds with an
`initiative:` event. The camera service still captures on its own interval. A scheduled greeting requires a
fresh camera observation of a person entering the scene and is rate-limited. Scheduled speech is lower
priority than an active conversation. Navigation announcements continue to use the existing event callback.

### Ambient listening

With Live Voice disabled, ambient listening is on by default. The browser streams room audio to a realtime
transcription session and the agent decides, per utterance, whether it was being
addressed. The microphone stays live **while the robot is speaking**, so you can
talk over it.

### Interrupting the robot

Interruption runs in two stages, because voice-activity detection fires on any
sound in the room and cannot tell you apart from the robot's own voice:

1. **Duck.** The moment the realtime session reports speech, the browser sends a
   `barge_in` event and the server drops the speaker volume. This is instant and
   reversible.
2. **Cancel or restore.** When the transcript arrives, the server decides. A
   transcript that matches what the robot is currently saying is discarded as
   self-echo and the volume comes back. Anything else is a real interruption:
   playback is killed mid-word, queued speech is dropped, and the answer the
   agent was still composing is discarded.

Holding the mic button skips straight to stage 2 -- reaching for the mic is an
unambiguous interruption, so it cancels outright.

### Why not just mute the microphone

Muting during playback is what made the robot impossible to interrupt. Browser
echo cancellation cannot replace it either: `echoCancellation` only cancels audio
the *browser* plays, and the robot's speech comes out of an ALSA device on the
Jetson, entirely outside the browser's audio graph. The server-side self-echo
filter is what makes an open microphone safe.

### Microphone capture

How the room is captured depends on the microphone, not the robot, so it is set
by environment.

| Variable | Default | Effect |
|----------|---------|--------|
| `CONSCIOUS_MIC_NOISE_REDUCTION` | `far_field` | `far_field` for a mic covering the room, `near_field` for one worn at the mouth, `off` to leave the audio untouched |
| `CONSCIOUS_VAD_THRESHOLD` | `0.45` | How loud speech must be to open an utterance (0.0-1.0) |
| `CONSCIOUS_VAD_PREFIX_PADDING_MS` | `400` | Audio kept from before speech was detected |
| `CONSCIOUS_VAD_SILENCE_MS` | `700` | Silence needed to close an utterance |

Both profiles shape the audio **before** the voice-activity detector sees it, so
the wrong one cannot be compensated for by tuning `CONSCIOUS_VAD_THRESHOLD` --
lowering the threshold will not recover a voice that has already been
suppressed. If speech has to be shouted, suspect the profile first and try
`off`. If robot noise keeps opening utterances on its own, raise the threshold.

`near_field` only suits a mic worn at the mouth. On anything further away it
treats the speaker's own voice as distant noise.

Note that the browser's own `echoCancellation` cannot help here. It only cancels
audio the browser itself plays, and the robot speaks through an ALSA device on
the Jetson -- acoustically present in the room, invisible to the browser. That
is why the self-echo filter above exists.

### When the agent goes missing

Flask is only a bridge. With no Neuro SAN event service behind it, every
utterance it accepts is discarded and the robot is indistinguishable from one
that simply chose not to answer -- which is exactly how it presents in the room.

Three things guard against that:

- **Startup does not trust a bound port.** A previous run still shutting down
  keeps port 8188 open for a moment; taking that as "already running" leaves
  Flask dispatching into nothing for the rest of the session. Startup now waits
  for the service to actually answer.
- **A dropped event is an error, not a warning**, and raises a banner in the UI.
- **A health check restarts it**, backing off so a service that cannot start
  does not bury its own reason under retries.

To check by hand:

```bash
ss -ltnp | grep 8188
```

| Variable | Default | Effect |
|----------|---------|--------|
| `CONSCIOUS_AGENT_HEALTH_INTERVAL_SECONDS` | `15` | How often the event service is checked |
| `CONSCIOUS_AGENT_AUTO_RESTART` | `1` | Restart the service when it disappears |
| `CONSCIOUS_AGENT_RESTART_MAX_BACKOFF_CHECKS` | `8` | Ceiling on checks skipped between restart attempts |

### Tuning

| Variable | Default | Effect |
|----------|---------|--------|
| `CONSCIOUS_SELF_ECHO_TAIL_SECONDS` | `1.5` | How long after playback a transcript can still be self-echo |
| `CONSCIOUS_SELF_ECHO_OVERLAP` | `0.6` | Word overlap needed to call a transcript self-echo |
| `CONSCIOUS_SELF_ECHO_NOVEL_WORDS` | `2` | Consecutive words the robot never said that mark a real person |
| `CONSCIOUS_BARGE_IN_MIN_WORDS` | `2` | Words required before a transcript may cut the robot off |
| `CONSCIOUS_DUCK_RELEASE_SECONDS` | `2.5` | When to undo a duck no transcript confirmed |
| `CONSCIOUS_SUPERSEDED_SPEECH_GRACE_SECONDS` | `1.5` | How long after a barge-in agent speech is treated as the interrupted turn's |
| `CONSCIOUS_ACKNOWLEDGE_USER_INPUT` | `0` | Speak a filler phrase ("On it") before answering |
| `GO2_TTS_DUCK_VOLUME` | `20` | Mixer percentage held while ducked |

Raise `CONSCIOUS_BARGE_IN_MIN_WORDS` if background conversation keeps cutting the
robot off. If the robot cuts *itself* off and answers its own sentence, raise
`CONSCIOUS_SELF_ECHO_NOVEL_WORDS` to 3; if it ignores real interruptions, drop
it to 1.

---
