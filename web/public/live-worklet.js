// Audio thread side of live captions: mixes the incoming audio to mono, resamples it to 16 kHz and
// sends it straight to the recognition worker over the port it is given, so the page's main thread is not
// in the audio path (a page in a background tab runs its timers slowly).
//
// in  (node.port): { port: MessagePort }   where the 16 kHz audio goes
//                  "stop"                  send what is left, then { end: true }
// out (that port): { samples: Float32Array at 16 kHz, at: Date.now() when the last sample was heard }
// out (node.port): { peak }                about ten times a second, for the level meter

import { LiveAudio } from "./live-audio.js";

class LiveCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.audio = new LiveAudio(sampleRate);
    this.out = null;
    this.port.onmessage = ({ data }) => {
      if (data && data.port) {
        this.out = data.port;
      } else if (data === "stop" && this.out) {
        this.send(this.audio.flush());
        this.out.postMessage({ end: true });
        this.out = null;
      }
    };
  }

  send(samples) {
    if (samples.length) this.out.postMessage({ samples, at: Date.now() }, [samples.buffer]);
  }

  process(inputs) {
    if (!this.out) return true;
    const samples = this.audio.push(inputs[0]);
    if (samples) {
      this.send(samples);
      this.port.postMessage({ peak: this.audio.peak });
    }
    return true;
  }
}

registerProcessor("live-capture", LiveCapture);
