package io.lockr.voice;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.Normalizer;
import java.util.Arrays;
import java.util.HashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Qwen2 byte-level BPE. The prefix graph supplies the surrounding chat tokens. */
final class QwenTokenizer {
    // Spell out Unicode whitespace for identical behavior on Android and the JVM.
    private static final String WHITE = "\\p{Z}\\t\\r\\n\\f\\x0B\\x85";
    private static final String SPACE = "[" + WHITE + "]";
    private static final Pattern PIECE = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}"
            + "| ?[^" + WHITE + "\\p{L}\\p{N}]+[\\r\\n]*|" + SPACE + "*[\\r\\n]+"
            + "|" + SPACE + "+(?![^" + WHITE + "])|" + SPACE + "+");

    private final int[] byteIds = new int[256];
    private final HashMap<Long, Integer> merges = new HashMap<>(210000);

    QwenTokenizer(File dir) throws IOException {
        // The v1 vocabulary assigns IDs 0..255 in GPT-2 byte order, then one ID
        // per line of merges.txt. Only numeric pair IDs need to survive loading.
        HashMap<String, Integer> ids = new HashMap<>(210000);
        int escaped = 256;
        for (int pass = 0; pass <= 1; pass++) {
            for (int b = 0; b < 256; b++) {
                boolean visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
                if (visible != (pass == 0)) continue;
                byteIds[b] = ids.size();
                ids.put(String.valueOf((char) (visible ? b : escaped++)), byteIds[b]);
            }
        }
        try (BufferedReader lines = Files.newBufferedReader(new File(dir, "merges.txt").toPath(),
                StandardCharsets.UTF_8)) {
            String rule;
            while ((rule = lines.readLine()) != null) {
                if (rule.isEmpty() || rule.startsWith("#version:")) continue;
                int split = rule.indexOf(' ');
                if (split <= 0 || rule.length() > 1024) throw invalid();
                String left = rule.substring(0, split);
                String right = rule.substring(split + 1);
                Integer a = ids.get(left);
                Integer b = ids.get(right);
                int id = ids.size();
                if (a == null || b == null || id >= 151643 || ids.put(left + right, id) != null) {
                    throw invalid();
                }
                merges.put(pair(a, b), id);
            }
        }
        if (ids.size() != 151643) throw invalid();
    }

    private static IOException invalid() {
        return new IOException("Неверная таблица токенов Qwen v1");
    }

    private static long pair(int left, int right) {
        return ((long) left << 20) | right;
    }

    int[] encode(String text) {
        text = Normalizer.normalize(text, Normalizer.Form.NFC);
        int[] tokens = new int[text.getBytes(StandardCharsets.UTF_8).length];
        Matcher matcher = PIECE.matcher(text);
        int size = 0;
        while (matcher.find()) {
            int start = size;
            for (byte b : matcher.group().getBytes(StandardCharsets.UTF_8)) {
                tokens[size++] = byteIds[b & 255];
            }
            while (size - start > 1) {
                int best = Integer.MAX_VALUE;
                int pos = -1;
                for (int i = start; i + 1 < size; i++) {
                    Integer rank = merges.get(pair(tokens[i], tokens[i + 1]));
                    if (rank != null && rank < best) {
                        best = rank;
                        pos = i;
                    }
                }
                if (pos < 0) break;
                tokens[pos] = best;
                System.arraycopy(tokens, pos + 2, tokens, pos + 1, size - pos - 2);
                size--;
            }
        }
        return Arrays.copyOf(tokens, size);
    }
}
