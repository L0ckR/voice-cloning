package io.lockr.voice;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.OrtSession.Result;
import ai.onnxruntime.OrtSession.SessionOptions;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;

/** CPU inference for the qwen3-tts-onnx-v1 CustomVoice package, 24 kHz mono. */
public final class VoiceEngine implements AutoCloseable {
    static final String[] FILES = {
            "vocab.json", "merges.txt", "prefix.onnx",
            "talker0.onnx", "talker1.onnx", "talker2.onnx", "talker3.onnx",
            "residual.onnx", "decoder.onnx"
    };
    private static final int HIDDEN = 2048;
    private static final int CODEBOOKS = 16;
    private static final int EOS = 2150;
    private static final int MAX_FRAMES = 300; // 24 seconds per UI phrase
    private static final int SAMPLES_PER_FRAME = 1920;
    private static final int TOP_K = 50;
    private final OrtEnvironment env;
    private final QwenTokenizer tokenizer;
    private final OrtSession[] talker = new OrtSession[4];
    private OrtSession prefix;
    private OrtSession residual;
    private OrtSession decoder;

    /** Full verification on import. The app keeps the validated package in private storage. */
    public static void validate(File dir) throws Exception {
        validate(dir, new AtomicBoolean());
    }

    public static void validate(File dir, AtomicBoolean cancelled) throws Exception {
        checkPackage(dir, true, cancelled);
    }

    private static void checkPackage(File dir, boolean checkHash, AtomicBoolean cancelled)
            throws Exception {
        checkCancelled(cancelled);
        File manifest = new File(dir, "manifest.json");
        if (!manifest.isFile() || manifest.length() > 65536) {
            throw new IOException("Откройте пакет модели с manifest.json");
        }
        JSONObject info = new JSONObject(new String(Files.readAllBytes(manifest.toPath()),
                StandardCharsets.UTF_8));
        if (!"qwen3-tts-onnx-v1".equals(info.getString("format"))
                || info.getInt("sample_rate") != 24000) {
            throw new IOException("Нужна модель qwen3-tts-onnx-v1 с частотой 24 кГц");
        }
        JSONArray list = info.getJSONArray("files");
        Set<String> missing = new HashSet<>(Arrays.asList(FILES));
        for (int i = 0; i < list.length(); i++) {
            JSONObject entry = list.getJSONObject(i);
            String name = entry.getString("name");
            if (!missing.remove(name)) throw new IOException("Лишний файл в описании модели");
            File file = new File(dir, name);
            if (!file.isFile() || file.length() == 0 || file.length() != entry.getLong("size")
                    || Files.isSymbolicLink(file.toPath())) {
                throw new IOException("Неполный файл модели " + name);
            }
            if (checkHash && !sha256(file, cancelled).equalsIgnoreCase(entry.getString("sha256"))) {
                throw new IOException("Повреждён файл модели " + name);
            }
        }
        if (!missing.isEmpty()) throw new IOException("В пакете не хватает файлов модели");
    }

    private static String sha256(File file, AtomicBoolean cancelled) throws Exception {
        MessageDigest hash = MessageDigest.getInstance("SHA-256");
        byte[] buffer = new byte[256 * 1024];
        try (FileInputStream in = new FileInputStream(file)) {
            int n;
            while ((n = in.read(buffer)) != -1) {
                checkCancelled(cancelled);
                hash.update(buffer, 0, n);
            }
        }
        StringBuilder hex = new StringBuilder(64);
        for (byte b : hash.digest()) {
            hex.append(Character.forDigit((b & 255) >>> 4, 16));
            hex.append(Character.forDigit(b & 15, 16));
        }
        return hex.toString();
    }

    public VoiceEngine(File dir) throws Exception {
        this(dir, new AtomicBoolean());
    }

    public VoiceEngine(File dir, AtomicBoolean cancelled) throws Exception {
        checkPackage(dir, false, cancelled);
        tokenizer = new QwenTokenizer(dir);
        env = OrtEnvironment.getEnvironment();
        try (SessionOptions options = new SessionOptions()) {
            options.setIntraOpNumThreads(Math.min(4, Runtime.getRuntime().availableProcessors()));
            options.setInterOpNumThreads(1);
            // The seven graphs run one at a time. Avoid reserving an arena and spinning
            // workers for every stage, especially while the KV cache is growing.
            options.setCPUArenaAllocator(false);
            options.setMemoryPatternOptimization(false);
            options.addConfigEntry("session.intra_op.allow_spinning", "0");
            checkCancelled(cancelled);
            prefix = load(dir, "prefix", options);
            for (int i = 0; i < talker.length; i++) {
                checkCancelled(cancelled);
                talker[i] = load(dir, "talker" + i, options);
            }
            checkCancelled(cancelled);
            residual = load(dir, "residual", options);
            checkCancelled(cancelled);
            decoder = load(dir, "decoder", options);
        } catch (Exception | Error failure) {
            try {
                close();
            } catch (Exception closeError) {
                failure.addSuppressed(closeError);
            }
            throw failure;
        }
    }

    private OrtSession load(File dir, String name, SessionOptions options) throws OrtException {
        return env.createSession(new File(dir, name + ".onnx").getAbsolutePath(), options);
    }

    private static OnnxTensor output(Result result, String name) throws IOException {
        return (OnnxTensor) result.get(name).orElseThrow(
                () -> new IOException("В модели отсутствует выход " + name));
    }

    private static void checkCancelled(AtomicBoolean cancelled) {
        if (cancelled.get() || Thread.currentThread().isInterrupted()) {
            throw new CancellationException();
        }
    }

    public synchronized short[] synthesize(String phrase, AtomicBoolean cancelled) throws Exception {
        if (prefix == null) throw new IllegalStateException("Движок закрыт");
        checkCancelled(cancelled);
        int[] ids = tokenizer.encode(phrase);
        if (ids.length == 0 || ids.length > 512) {
            throw new IllegalArgumentException("Для озвучки нужна непустая короткая фраза");
        }
        int[] codes = new int[MAX_FRAMES * CODEBOOKS];
        int frames;
        // A direct buffer of zero length represents prefill without a dummy position.
        FloatBuffer empty = ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder()).asFloatBuffer();
        try (OnnxTensor input = OnnxTensor.createTensor(env, IntBuffer.wrap(ids), new long[]{ids.length});
             OnnxTensor past = OnnxTensor.createTensor(env, empty, new long[]{7, 2, 8, 0, 128});
             Result start = prefix.run(Collections.singletonMap("ids", input))) {
            frames = generate(output(start, "x"), past, codes, cancelled);
        }
        return decode(codes, frames, cancelled);
    }

    private int generate(OnnxTensor x, OnnxTensor empty, int[] codes, AtomicBoolean cancelled)
            throws Exception {
        Random random = new Random();
        boolean[] seen = new boolean[2048];
        Result[] cache = new Result[talker.length];
        Result next = null;
        Map<String, OnnxTensor> in = new HashMap<>(4);
        try {
            for (int t = 0; t <= MAX_FRAMES; t++) {
                for (int layer = 0; layer < talker.length; layer++) {
                    checkCancelled(cancelled);
                    Result previous = cache[layer];
                    in.put("x", x);
                    in.put("past", previous == null ? empty : output(previous, "present"));
                    cache[layer] = talker[layer].run(in);
                    // Result owns the native buffers for both present and y. Pass them
                    // directly between ORT sessions, never copy the KV cache to Java.
                    if (previous != null) previous.close();
                    x = output(cache[layer], "y");
                }
                if (next != null) {
                    next.close();
                    next = null;
                }
                int first = sample(output(cache[3], "logits").getFloatBuffer(), seen, t, random);
                if (first == EOS) return t;
                if (t == MAX_FRAMES) break;
                seen[first] = true;
                checkCancelled(cancelled);
                next = residualStep(x, first, random);
                output(next, "codes").getIntBuffer().get(codes, t * CODEBOOKS, CODEBOOKS);
                x = output(next, "x");
            }
            throw new IOException("Фраза слишком длинная для модели. Разделите её на части.");
        } finally {
            if (next != null) next.close();
            for (Result result : cache) if (result != null) result.close();
        }
    }

    private Result residualStep(OnnxTensor y, int first, Random random) throws Exception {
        FloatBuffer hidden = y.getFloatBuffer();
        hidden.position(hidden.limit() - HIDDEN);
        float[] noise = new float[CODEBOOKS - 1];
        for (int i = 0; i < noise.length; i++) noise[i] = random.nextFloat();
        try (OnnxTensor row = OnnxTensor.createTensor(env, hidden.slice(), new long[]{HIDDEN});
             OnnxTensor id = OnnxTensor.createTensor(env, IntBuffer.wrap(new int[]{first}), new long[]{1});
             OnnxTensor rnd = OnnxTensor.createTensor(env, FloatBuffer.wrap(noise), new long[]{noise.length})) {
            Map<String, OnnxTensor> in = new HashMap<>(4);
            in.put("hidden", row);
            in.put("first", id);
            in.put("noise", rnd);
            return residual.run(in);
        }
    }

    private static int sample(FloatBuffer logits, boolean[] seen, int t, Random random)
            throws IOException {
        int[] ids = new int[TOP_K];
        double[] scores = new double[TOP_K];
        Arrays.fill(scores, Double.NEGATIVE_INFINITY);
        for (int id = 0; id <= EOS; id++) {
            if (id >= seen.length && (id != EOS || t < 3)) continue;
            double v = logits.get(id);
            if (!Double.isFinite(v)) continue;
            if (id != EOS && seen[id]) v = v < 0 ? v * 1.05 : v / 1.05;
            if (v <= scores[TOP_K - 1]) continue;
            int k = TOP_K - 1;
            while (k > 0 && v > scores[k - 1]) {
                scores[k] = scores[k - 1];
                ids[k] = ids[k - 1];
                k--;
            }
            scores[k] = v;
            ids[k] = id;
        }
        double max = scores[0];
        if (!Double.isFinite(max)) throw new IOException("Модель не выдала аудиокоды");
        double sum = 0;
        for (int k = 0; k < TOP_K; k++) {
            sum += Math.exp((scores[k] - max) / 0.76);
            scores[k] = sum;
        }
        int last = 0;
        while (last + 1 < TOP_K && scores[last] < 0.98 * sum) last++;
        double pick = random.nextDouble() * scores[last];
        for (int k = 0; k < last; k++) if (pick < scores[k]) return ids[k];
        return ids[last];
    }

    private short[] decode(int[] codes, int frames, AtomicBoolean cancelled) throws Exception {
        // The causal decoder accepts arbitrary lengths. Carry 25 frames of history
        // as in Qwen's chunked_decode and discard their samples from each new block.
        float[] audio = new float[frames * SAMPLES_PER_FRAME];
        for (int start = 0; start < frames; start += 64) {
            checkCancelled(cancelled);
            int from = Math.max(0, start - 25);
            int end = Math.min(start + 64, frames);
            int count = end - from;
            IntBuffer chunk = IntBuffer.wrap(codes, from * CODEBOOKS, count * CODEBOOKS).slice();
            try (OnnxTensor input = OnnxTensor.createTensor(env, chunk, new long[]{count, CODEBOOKS});
                 Result result = decoder.run(Collections.singletonMap("codes", input))) {
                FloatBuffer wave = output(result, "audio").getFloatBuffer();
                if (wave.remaining() != count * SAMPLES_PER_FRAME) {
                    throw new IOException("Неверная частота декодера");
                }
                wave.position((start - from) * SAMPLES_PER_FRAME);
                wave.get(audio, start * SAMPLES_PER_FRAME, (end - start) * SAMPLES_PER_FRAME);
            }
        }
        checkCancelled(cancelled);
        double peak = 0;
        for (float value : audio) peak = Math.max(peak, Math.abs(value));
        if (!Double.isFinite(peak) || peak < 1e-6) {
            throw new IOException("Модель вернула пустой звук");
        }
        short[] pcm = new short[audio.length];
        double gain = 32767 * Math.min(1, 0.98 / peak);
        for (int i = 0; i < audio.length; i++) {
            int edge = Math.min(i, audio.length - 1 - i);
            double fade = edge < 120 ? 0.5 - 0.5 * Math.cos(edge * Math.PI / 120) : 1;
            pcm[i] = (short) Math.round(audio[i] * gain * fade);
        }
        return pcm;
    }

    @Override public synchronized void close() throws OrtException {
        OrtSession[] sessions = {decoder, residual, talker[3], talker[2], talker[1], talker[0], prefix};
        decoder = residual = prefix = null;
        Arrays.fill(talker, null);
        OrtException failure = null;
        for (OrtSession session : sessions) {
            if (session == null) continue;
            try {
                session.close();
            } catch (OrtException error) {
                if (failure == null) failure = error;
                else failure.addSuppressed(error);
            }
        }
        if (failure != null) throw failure;
    }
}
