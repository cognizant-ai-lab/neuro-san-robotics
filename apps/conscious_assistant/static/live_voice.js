class LiveVoice {
    #socket;
    #audioConstraints;
    #toggle = document.getElementById('ambient-listen-button');
    #label = document.getElementById('ambient-listen-text');
    #microphone = document.getElementById('floating-mic-button');
    #status = document.getElementById('live-voice-status');
    #call = null;
    #enabled = true;

    constructor({socket, audioConstraints}) {
        this.#socket = socket;
        this.#audioConstraints = audioConstraints;
        this.#toggle.addEventListener('click', () => this.#toggleVoice());
        this.#socket.on('connect', () => {
            if (this.#enabled) void this.#start();
        });
        this.#socket.on('disconnect', () => this.#finish(this.#call, 'Connection to the robot was lost.'));
        this.#socket.on('live_voice_closed', ({session_id, reason}) => {
            if (this.#call?.sessionId === session_id) {
                this.#finish(this.#call, reason || 'Live Voice ended.', false);
            }
        });
        window.addEventListener('pagehide', () => this.#finish(this.#call, 'Live Voice ended.'));
        this.#renderControls();
        if (this.#socket.connected) void this.#start();
    }

    pressMicrophone() {
        const call = this.#call;
        if (!call) {
            void this.#start();
        } else if (call.started && !call.closing && this.#socket.connected) {
            this.#socket.emit('barge_in', {confirmed: true});
        }
    }

    #toggleVoice() {
        if (this.#call) {
            this.#enabled = false;
            this.#stop();
        } else {
            void this.#start();
        }
    }

    async #start() {
        if (this.#call) return;
        this.#enabled = true;
        if (!this.#socket.connected) {
            this.#showStatus('Waiting for the robot connection…');
            return;
        }

        let call;
        try {
            if (!navigator.mediaDevices?.getUserMedia || typeof RTCPeerConnection !== 'function') {
                throw new Error('Live Voice requires a browser with WebRTC and microphone access over HTTPS.');
            }
            const peer = new RTCPeerConnection();
            call = {peer, socketId: this.#socket.id, abort: new AbortController()};
            this.#call = call;
            this.#renderControls();
            this.#showStatus('Waiting for microphone permission…');
            this.#listen(call);

            const microphone = await navigator.mediaDevices.getUserMedia(this.#audioConstraints);
            if (this.#call !== call) {
                microphone.getTracks().forEach(track => track.stop());
                return;
            }
            call.microphone = microphone;
            for (const track of microphone.getAudioTracks()) {
                peer.addTrack(track, microphone);
            }
            this.#showStatus('Connecting to Live Voice…');
            call.timer = setTimeout(() => this.#finish(call, 'Live Voice connection timed out.'), 35000);
            await peer.setLocalDescription(await peer.createOffer());
            await LiveVoice.#waitForIce(peer, call.abort.signal);

            const response = await fetch('/api/live/session', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({sdp: peer.localDescription.sdp, socket_id: call.socketId}),
                signal: AbortSignal.timeout(25000),
            });
            const result = await response.json();
            if (!response.ok) {
                throw new Error(result.error || 'Could not create a Live Voice session.');
            }
            call.sessionId = result.session_id;
            if (this.#call !== call) {
                // Stop may run while the offer is in flight, before it has a session ID to release.
                await this.#release(call);
                return;
            }
            if (typeof result.sdp !== 'string' || typeof call.sessionId !== 'string') {
                throw new Error('The robot returned an invalid Live Voice session.');
            }
            await peer.setRemoteDescription({type: 'answer', sdp: result.sdp});
        } catch (error) {
            const message = error.name === 'NotAllowedError'
                ? 'Allow microphone access, then select Live Off to retry.' : error.message;
            if (call) {
                this.#finish(call, message);
            } else {
                this.#showStatus(message);
            }
        }
    }

    #listen(call) {
        const {peer} = call;
        peer.addEventListener('connectionstatechange', () => {
            if (['failed', 'disconnected', 'closed'].includes(peer.connectionState)) {
                this.#finish(call, call.closing ? 'Live Voice ended.' : 'Live Voice connection was lost.');
            }
        });
        const events = peer.createDataChannel('oai-events');
        events.addEventListener('close', () => this.#finish(call, 'Live Voice ended.'));
        events.addEventListener('message', ({data}) => this.#readEvent(call, data));
    }

    #readEvent(call, data) {
        if (this.#call !== call) return;
        let event;
        try {
            event = JSON.parse(data);
        } catch {
            return;
        }
        if (event?.type === 'session.started' && !call.closing) {
            call.started = true;
            clearTimeout(call.timer);
            this.#renderControls();
            this.#showStatus('');
        } else if (event?.type === 'session.closed') {
            this.#finish(call, call.closing ? '' : 'Live Voice ended.', false);
        } else if (event?.type === 'error' && !call.started) {
            this.#finish(call, 'Live Voice could not start.');
        }
    }

    #stop() {
        const call = this.#call;
        if (call.closing) return;
        if (!call.started) {
            this.#finish(call, '');
            return;
        }
        call.closing = true;
        call.microphone?.getTracks().forEach(track => track.stop());
        this.#renderControls();
        this.#showStatus('Ending Live Voice…');
        // Give the server time to close the session while its data channel is still open.
        call.timer = setTimeout(() => this.#finish(call, ''), 8000);
        this.#release(call).catch(() => this.#finish(call, 'Live Voice connection was lost.'));
    }

    #finish(call, message, release = true) {
        if (!call || this.#call !== call) return;
        this.#call = null;
        clearTimeout(call.timer);
        call.abort.abort();
        call.microphone?.getTracks().forEach(track => track.stop());
        call.peer.close();
        this.#renderControls();
        this.#showStatus(message);
        if (release) this.#release(call).catch(() => console.warn('Could not release the Live Voice session.'));
    }

    async #release(call) {
        if (!call.sessionId || call.releaseRequested) return;
        call.releaseRequested = true;
        const response = await fetch('/api/live/session', {
            method: 'DELETE',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session_id: call.sessionId, socket_id: call.socketId}),
            keepalive: true,
        });
        if (!response.ok && response.status !== 404) throw new Error('Live Voice session release failed.');
    }

    #renderControls() {
        const call = this.#call;
        const listening = !!call?.started && !call.closing;
        this.#label.textContent = listening ? 'Live On' : call ? 'Live Pending' : 'Live Off';
        const toggleAction = call ? 'Stop Live Voice' : 'Start Live Voice';
        const micAction = listening ? 'Interrupt robot speech' : toggleAction;
        this.#toggle.disabled = !!call?.closing;
        this.#toggle.setAttribute('aria-label', toggleAction);
        this.#toggle.setAttribute('aria-pressed', String(listening));
        this.#toggle.classList.toggle('active', listening);
        this.#microphone.setAttribute('aria-label', micAction);
    }

    #showStatus(message) {
        this.#status.textContent = message;
        this.#status.hidden = !message;
    }

    static #waitForIce(peer, signal) {
        signal.throwIfAborted();
        if (peer.iceGatheringState === 'complete') return Promise.resolve();

        return new Promise((resolve, reject) => {
            const cleanup = () => {
                peer.removeEventListener('icegatheringstatechange', check);
                signal.removeEventListener('abort', cancel);
            };
            const check = () => {
                if (peer.iceGatheringState !== 'complete') return;
                cleanup();
                resolve();
            };
            const cancel = () => {
                cleanup();
                reject(signal.reason);
            };
            peer.addEventListener('icegatheringstatechange', check);
            signal.addEventListener('abort', cancel, {once: true});
            check();
        });
    }
}
