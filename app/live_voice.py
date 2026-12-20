"""Browser-side continuous Gemini Live voice assistant."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from app.config import COLORS
from app.gemini_service import LIVE_MODEL, SYSTEM_INSTRUCTION, create_live_token


MODEL_NAME = LIVE_MODEL


def _script_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True).replace("<", "\\u003c")


def render_live_voice(context: dict[str, Any]) -> None:
    token, token_error = create_live_token()
    if not token:
        st.warning(token_error or "Live voice is unavailable. Check the Gemini API configuration.")
        return

    instruction = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        "You are in a live spoken conversation. Keep answers concise and natural. "
        "Ask a brief clarifying question when the user's request is ambiguous. "
        "Use only the supplied HotelSigns context.\n\n"
        f"HOTELSIGNS CONTEXT:\n{json.dumps(context, default=str, indent=2)}"
    )
    token_json = _script_json(token)
    instruction_json = _script_json(instruction)
    model_json = _script_json(MODEL_NAME)

    components.html(
        f"""
<!doctype html>
<html>
<head>
<style>
:root {{
    color-scheme: light;
    --ink: {COLORS['ink']};
    --muted: {COLORS['muted']};
    --panel: {COLORS['panel']};
    --line: {COLORS['line']};
    --teal: {COLORS['teal']};
    --coral: {COLORS['coral']};
    --soft: {COLORS['soft']};
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: DM Sans, sans-serif; color: var(--ink); background: transparent; }}
.voice-panel {{ border: 1px solid var(--line); border-radius: 8px; background: var(--panel); padding: 18px; box-shadow: 0 8px 24px rgba(25, 51, 47, .06); }}
.voice-top {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
.voice-title {{ font-size: 1.05rem; font-weight: 700; }}
.voice-status {{ color: var(--muted); font-size: .85rem; }}
.voice-status.live {{ color: var(--teal); font-weight: 700; }}
.controls {{ display: flex; align-items: center; gap: 10px; margin-top: 15px; }}
button {{ border: 1px solid var(--line); border-radius: 6px; padding: 10px 14px; font: inherit; font-weight: 600; color: var(--ink); background: var(--soft); cursor: pointer; }}
button.primary {{ color: white; border-color: var(--teal); background: var(--teal); }}
button.stop {{ color: white; border-color: var(--coral); background: var(--coral); }}
button:disabled {{ opacity: .5; cursor: not-allowed; }}
.transcript {{ min-height: 112px; max-height: 190px; overflow-y: auto; margin-top: 15px; padding: 12px; border: 1px solid var(--line); border-radius: 6px; background: var(--soft); white-space: pre-wrap; font-size: .9rem; line-height: 1.45; }}
.meter {{ display: flex; align-items: center; gap: 4px; height: 18px; margin-top: 14px; }}
.meter i {{ width: 4px; height: 6px; border-radius: 4px; background: var(--line); transition: height .08s ease; }}
.meter.active i {{ background: var(--teal); animation: pulse 800ms ease-in-out infinite alternate; }}
.meter.active i:nth-child(2n) {{ animation-delay: 120ms; }}
.meter.active i:nth-child(3n) {{ animation-delay: 240ms; }}
@keyframes pulse {{ from {{ height: 5px; }} to {{ height: 18px; }} }}
.hint {{ margin: 12px 0 0; color: var(--muted); font-size: .82rem; }}
</style>
</head>
<body>
<div class="voice-panel">
  <div class="voice-top">
    <div class="voice-title">Live voice conversation</div>
    <div id="status" class="voice-status">Ready</div>
  </div>
  <div class="controls">
    <button id="start" class="primary">Start conversation</button>
    <button id="stop" class="stop" disabled>End conversation</button>
  </div>
  <div id="meter" class="meter" aria-label="Microphone activity"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div>
  <div id="transcript" class="transcript">Start the conversation, then speak naturally. Gemini will listen and respond aloud.</div>
  <p class="hint">Your microphone stays active while the conversation is running. You can interrupt Gemini at any time.</p>
</div>
<script>
const token = {token_json};
const model = {model_json};
const systemInstruction = {instruction_json};
const startButton = document.getElementById('start');
const stopButton = document.getElementById('stop');
const statusText = document.getElementById('status');
const transcript = document.getElementById('transcript');
const meter = document.getElementById('meter');
let socket;
let audioContext;
let microphone;
let processor;
let silentOutput;
let stream;
let playbackTime = 0;

function setStatus(value) {{ statusText.textContent = value; statusText.classList.toggle('live', value === 'Listening' || value === 'Gemini is speaking'); }}
function appendTranscript(label, value) {{
  if (!value) return;
  if (transcript.textContent.startsWith('Start the conversation')) transcript.textContent = '';
  transcript.textContent += `${{label}}: ${{value}}\\n`;
  transcript.scrollTop = transcript.scrollHeight;
}}
function base64ToBytes(value) {{
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}}
function playPcm(value) {{
  const bytes = base64ToBytes(value);
  const samples = new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
  const buffer = audioContext.createBuffer(1, samples.length, 24000);
  const channel = buffer.getChannelData(0);
  for (let index = 0; index < samples.length; index += 1) channel[index] = samples[index] / 32768;
  const source = audioContext.createBufferSource();
  source.buffer = buffer;
  source.connect(audioContext.destination);
  const now = audioContext.currentTime;
  playbackTime = Math.max(playbackTime, now);
  source.start(playbackTime);
  playbackTime += buffer.duration;
}}
function stopPlayback() {{ playbackTime = 0; }}
function downsample(input, inputRate, outputRate) {{
  if (outputRate === inputRate) return input;
  const ratio = inputRate / outputRate;
  const outputLength = Math.round(input.length / ratio);
  const output = new Float32Array(outputLength);
  let offset = 0;
  for (let index = 0; index < outputLength; index += 1) {{
    const nextOffset = Math.min(Math.round((index + 1) * ratio), input.length);
    let total = 0;
    let count = 0;
    for (; offset < nextOffset; offset += 1) {{ total += input[offset]; count += 1; }}
    output[index] = count ? total / count : 0;
  }}
  return output;
}}
function pcm16Base64(input) {{
  const buffer = new ArrayBuffer(input.length * 2);
  const view = new DataView(buffer);
  for (let index = 0; index < input.length; index += 1) {{
    const sample = Math.max(-1, Math.min(1, input[index]));
    view.setInt16(index * 2, sample < 0 ? sample * 32768 : sample * 32767, true);
  }}
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let index = 0; index < bytes.length; index += 1) binary += String.fromCharCode(bytes[index]);
  return btoa(binary);
}}
function sendAudio(input) {{
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  const samples = downsample(input, audioContext.sampleRate, 16000);
  socket.send(JSON.stringify({{ realtimeInput: {{ audio: {{ data: pcm16Base64(samples), mimeType: 'audio/pcm;rate=16000' }} }} }}));
}}
async function startConversation() {{
  startButton.disabled = true;
  setStatus('Requesting microphone...');
  try {{
    stream = await navigator.mediaDevices.getUserMedia({{ audio: {{ echoCancellation: true, noiseSuppression: true, autoGainControl: true }} }});
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    await audioContext.resume();
    socket = new WebSocket(`wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained?access_token=${{encodeURIComponent(token)}}`);
    socket.onopen = () => {{
      socket.send(JSON.stringify({{ setup: {{
        model: `models/${{model}}`,
        generationConfig: {{ responseModalities: ['AUDIO'] }},
        systemInstruction: {{ parts: [{{ text: systemInstruction }}] }},
        inputAudioTranscription: {{}},
        outputAudioTranscription: {{}},
        realtimeInputConfig: {{ automaticActivityDetection: {{ disabled: false }} }}
      }} }}));
      setStatus('Connecting to Gemini...');
    }};
    socket.onmessage = (event) => {{
      const message = JSON.parse(event.data);
      if (message.error) {{
        stopConversation(message.error.message || 'Gemini rejected the Live session');
        return;
      }}
      if (message.setupComplete) {{
        setStatus('Listening');
        stopButton.disabled = false;
        microphone = audioContext.createMediaStreamSource(stream);
        processor = audioContext.createScriptProcessor(4096, 1, 1);
        processor.onaudioprocess = (event) => sendAudio(event.inputBuffer.getChannelData(0));
        microphone.connect(processor);
        silentOutput = audioContext.createGain();
        silentOutput.gain.value = 0;
        processor.connect(silentOutput);
        silentOutput.connect(audioContext.destination);
        meter.classList.add('active');
        return;
      }}
      const content = message.serverContent;
      if (!content) return;
      if (content.interrupted) {{ stopPlayback(); setStatus('Listening'); }}
      if (content.inputTranscription) appendTranscript('You', content.inputTranscription.text);
      if (content.outputTranscription) appendTranscript('Gemini', content.outputTranscription.text);
      if (content.modelTurn && content.modelTurn.parts) {{
        for (const part of content.modelTurn.parts) if (part.inlineData && part.inlineData.data) {{ setStatus('Gemini is speaking'); playPcm(part.inlineData.data); }}
      }}
      if (content.turnComplete) setStatus('Listening');
    }};
    socket.onerror = () => stopConversation('Connection error - check API access');
    socket.onclose = () => {{
      if (statusText.textContent !== 'Ended') stopConversation('Disconnected');
    }};
  }} catch (error) {{
    stopConversation(error.name === 'NotAllowedError' ? 'Microphone permission denied' : error.message);
  }}
}}
function stopConversation(finalStatus = 'Ended') {{
  if (processor) {{ processor.disconnect(); processor = null; }}
  if (microphone) {{ microphone.disconnect(); microphone = null; }}
  if (silentOutput) {{ silentOutput.disconnect(); silentOutput = null; }}
  if (stream) {{ stream.getTracks().forEach(track => track.stop()); stream = null; }}
  if (socket) {{ socket.onclose = null; socket.close(); socket = null; }}
  if (audioContext) {{ audioContext.close(); audioContext = null; }}
  meter.classList.remove('active');
  stopButton.disabled = true;
  startButton.disabled = false;
  setStatus(finalStatus);
}}
startButton.addEventListener('click', startConversation);
stopButton.addEventListener('click', () => stopConversation());
</script>
</body>
</html>
""",
        height=370,
        scrolling=False,
    )
