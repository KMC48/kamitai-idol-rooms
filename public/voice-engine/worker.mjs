import * as ort from "./ort.wasm.min.mjs";
import { TextToSpeech, UnicodeProcessor, loadVoiceStyle } from "./supertonic.mjs";

const revision = "3cadd1ee6394adea1bd021217a0e650ede09a323";
const modelBase = "https://huggingface.co/Supertone/supertonic-3/resolve/" + revision + "/";
const local = path => new URL(path, import.meta.url).href;
const modelOrder = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"];
ort.env.wasm.wasmPaths = local("./");
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.logLevel = "error";

async function settings(path) {
  const response = await fetch(local(path));
  if (!response.ok) throw Error("音声設定を取得できませんでした。");
  return response.json();
}

async function download(path, expected, cache, progress) {
  const url = modelBase + path + "?download=true";
  const hit = cache && await cache.match(url).catch(() => undefined);
  if (hit) {
    const data = await hit.arrayBuffer();
    if (data.byteLength === expected.bytes) {
      progress(data.byteLength);
      return new Uint8Array(data);
    }
    await cache.delete(url).catch(() => {});
  }
  const response = await fetch(url, { credentials: "omit", referrerPolicy: "no-referrer" });
  if (!response.ok) throw Error("音声モデルを取得できませんでした。接続を確認してください。");
  const data = new Uint8Array(expected.bytes);
  const reader = response.body.getReader();
  let loaded = 0;
  let lastProgress = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > data.length) throw Error("音声モデルのサイズが一致しません。");
    data.set(value, loaded);
    loaded += value.length;
    if (performance.now() - lastProgress > 200) {
      progress(loaded);
      lastProgress = performance.now();
    }
  }
  if (loaded !== expected.bytes) throw Error("音声モデルのダウンロードが途中で切れました。");
  progress(loaded);
  const checksum = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  const hex = Array.from(checksum, n => n.toString(16).padStart(2, "0")).join("");
  if (hex !== expected.sha256) throw Error("音声モデルのファイルが一致しません。");
  // In private browsing or under storage pressure the current session can still speak.
  if (cache) await cache.put(url, new Response(data)).catch(() => {});
  return data;
}

let loading;
async function initialize() {
  const [manifest, cfg, indexer, profiles] = await Promise.all([
    settings("models.json"), settings("onnx/tts.json"), settings("onnx/unicode_indexer.json"), settings("profiles.json")
  ]);
  const cache = self.caches && await caches.open("idol-rooms-supertonic-" + revision).catch(() => undefined);
  const sessions = [];
  try {
    const total = Object.values(manifest).reduce((sum, file) => sum + file.bytes, 0);
    let loadedBeforeFile = 0;
    for (const name of modelOrder) {
      const path = "onnx/" + name + ".onnx";
      const progress = loaded => self.postMessage({ type: "progress", loaded: loadedBeforeFile + loaded, total });
      const bytes = await download(path, manifest[path], cache, progress);
      loadedBeforeFile += bytes.length;
      sessions.push(await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }));
    }
    const styles = {};
    for (const [id, [preset]] of Object.entries(profiles.presets)) {
      styles[id] = await loadVoiceStyle([local("voice_styles/" + preset + ".json")]);
    }
    return { model: new TextToSpeech(cfg, new UnicodeProcessor(indexer), ...sessions), styles, profiles };
  } catch (error) {
    await Promise.allSettled(sessions.map(session => session.release()));
    throw error;
  }
}

function reading(text, replacements) {
  let line = text.normalize("NFKC");
  for (const [written, spoken] of Object.entries(replacements)) line = line.replaceAll(written, spoken);
  return line.replace(/(?<![a-z])w+(?![a-z])/gi, "").replace(/[〜~]+/gu, "ー").replace(/[…⋯.]{2,}/gu, "、")
    .replace(/[「」『』【】（）()\u200d\ufe0e\ufe0f]/gu, "").replace(/\p{So}/gu, " ")
    .trim().replace(/\s+/gu, "、").replace(/([。!?、])[!?、]+/gu, "$1").replace(/^、+|、+$/gu, "");
}

function* phrases(text) {
  while (text.length > 50) {
    const first = text.slice(0, 50);
    const cut = Math.max(first.lastIndexOf("。"), first.lastIndexOf("?"), first.lastIndexOf("!"));
    const stop = cut >= 0 ? cut : first.lastIndexOf("、");
    if (stop < 0) break;
    yield text.slice(0, stop + 1);
    text = text.slice(stop + 1);
  }
  if (text) yield text;
}

async function speak({ id, text, look }, { model, styles, profiles }) {
  if (!Object.hasOwn(styles, id) || typeof text !== "string" || !text.trim() || text.length > 1200)
    throw Error("読み上げる台詞を確認できませんでした。");
  const privateMode = look === "private" && ["kanon", "iroha", "aika", "hina"].includes(id);
  let speed = profiles.presets[id][1] * (privateMode ? .967 : 1);
  if (/おやすみ|おつかれ|ゆっくり|待ってね/u.test(text)) speed *= .97;
  const parts = [];
  const spoken = id === "yua" ? text.replace(/。?笑$/u, "。") : text;
  let line = reading(spoken, profiles.readings);
  if (!line) throw Error("読み上げる文字がありません。");
  if (!/[。!?]$/u.test(line)) line += "。";
  const gap = Math.round(model.sampleRate * .12);
  for (const phrase of phrases(line)) {
    const { wav, duration } = await model.call(phrase, "ja", styles[id], 8, speed);
    const samples = Float32Array.from(wav.slice(0, Math.round(duration[0] * model.sampleRate)));
    const fade = Math.min(Math.round(model.sampleRate * .005), Math.floor(samples.length / 2));
    for (let i = 0; i < fade; i++) {
      const factor = i / Math.max(1, fade - 1);
      samples[i] *= factor;
      samples[samples.length - 1 - i] *= factor;
    }
    parts.push(samples);
  }
  const length = parts.reduce((sum, samples) => sum + samples.length, gap * (parts.length - 1));
  const wave = new Float32Array(length);
  let offset = 0;
  let peak = 0;
  let energy = 0;
  for (const part of parts) {
    wave.set(part, offset);
    offset += part.length + gap;
    for (const value of part) {
      energy += value * value;
      peak = Math.max(peak, Math.abs(value));
    }
  }
  if (!Number.isFinite(energy) || peak < .025) throw Error("音声を作成できませんでした。");
  const gain = Math.min(.9 / peak, (privateMode ? .097 : .105) / Math.sqrt(energy / length));
  for (let i = 0; i < wave.length; i++) wave[i] *= gain;
  return { wave, sampleRate: model.sampleRate };
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  if (!data || (data.type !== "prepare" && data.type !== "speak")) return;
  queue = queue.then(async () => {
    if (data.type === "prepare") {
      loading ??= initialize().catch(error => { loading = undefined; throw error; });
      await loading;
      self.postMessage({ type: "ready" });
    } else {
      if (!loading) throw Error("先にキャラクター音声の準備が必要です。");
      const { wave, sampleRate } = await speak(data, await loading);
      self.postMessage({ type: "audio", requestId: data.requestId, wave, sampleRate }, [wave.buffer]);
    }
  }).catch(error => {
    self.postMessage({ type: "error", requestId: data.requestId, message: error.message || "音声を作成できませんでした。" });
  });
};
