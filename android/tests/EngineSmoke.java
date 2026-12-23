package io.lockr.voice;

import java.io.File;
import java.util.Arrays;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;

/** JVM integration check against a real local v1 package. No audio files are written. */
public final class EngineSmoke {
    private static void verifyTokens(File dir) throws Exception {
        QwenTokenizer tokenizer = new QwenTokenizer(dir);
        int[] russian = {19311, 127247, 126825, 35397, 5063, 14497, 86778, 0};
        int[] mixed = {144323, 16964, 37722, 11, 131682, 53839, 126282, 11, 67879,
                220, 18, 13, 16, 19, 30, 61804, 101, 378, 235, 146297};
        if (!Arrays.equals(tokenizer.encode("Сегодня хорошая погода!"), russian)
                || !Arrays.equals(tokenizer.encode("Ёжик, ска́жи, это 3.14? 👨‍🍳"), mixed)) {
            throw new AssertionError("Unexpected Qwen BPE token IDs");
        }
    }

    private static void verifyAudio(short[] audio) {
        int peak = 0;
        for (short sample : audio) peak = Math.max(peak, Math.abs((int) sample));
        if (audio.length < 3 * 1920 || audio.length % 1920 != 0 || peak == 0
                || audio[0] != 0 || audio[audio.length - 1] != 0) {
            throw new AssertionError("Invalid 24 kHz PCM");
        }
        System.out.println("OK, " + audio.length + " samples, " + (audio.length / 24000.0)
                + " seconds, peak " + peak);
    }

    public static void main(String[] args) throws Exception {
        File dir = new File(args[0]);
        VoiceEngine.validate(dir);
        verifyTokens(dir);
        try (VoiceEngine engine = new VoiceEngine(dir)) {
            try {
                engine.synthesize("Проверка отмены.", new AtomicBoolean(true));
                throw new AssertionError("Expected CancellationException");
            } catch (CancellationException expected) {
                // A cancelled request must leave the engine usable.
            }
            verifyAudio(engine.synthesize("Сегодня хорошая погода!", new AtomicBoolean()));
            verifyAudio(engine.synthesize(
                    "Утром мы вышли на прогулку и увидели, как красиво солнце отражается в воде.",
                    new AtomicBoolean()));
        }
    }
}
