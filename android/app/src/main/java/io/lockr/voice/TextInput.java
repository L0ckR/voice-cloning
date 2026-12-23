package io.lockr.voice;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

final class TextInput {
    private TextInput() {}
    static final int MAX_CHARS = 20000;
    static final int MAX_PHRASE = 155;

    static String decode(InputStream input) throws IOException {
        if (input == null) throw new IOException("Файл недоступен.");
        ByteArrayOutputStream data = new ByteArrayOutputStream();
        byte[] chunk = new byte[8192];
        int n;
        while ((n = input.read(chunk)) != -1) {
            if (data.size() + n > 4 * MAX_CHARS + 4)
                throw new IOException("Откройте текст до 20 000 символов.");
            data.write(chunk, 0, n);
        }
        byte[] bytes = data.toByteArray();
        int skip = 0;
        Charset cs = StandardCharsets.UTF_8;
        if (bytes.length >= 2 && bytes[0] == -1 && bytes[1] == -2) {
            cs = StandardCharsets.UTF_16LE;
            skip = 2;
        } else if (bytes.length >= 2 && bytes[0] == -2 && bytes[1] == -1) {
            cs = StandardCharsets.UTF_16BE;
            skip = 2;
        } else if (bytes.length >= 3 && bytes[0] == -17 && bytes[1] == -69 && bytes[2] == -65) {
            skip = 3;
        }
        try {
            String text = cs.newDecoder().decode(ByteBuffer.wrap(bytes, skip, bytes.length - skip))
                    .toString().replace("\r\n", "\n").replace('\r', '\n');
            validate(text);
            return text;
        } catch (CharacterCodingException e) {
            throw new IOException("Нужен обычный текст в UTF-8 или UTF-16 с BOM.");
        }
    }

    private static void validate(String text) throws IOException {
        if (text.length() > MAX_CHARS) throw new IOException("В тексте больше 20 000 символов.");
        if (text.contains("<|") || text.contains("|>"))
            throw new IOException("Удалите служебные маркеры модели из текста.");
        boolean meaningful = false;
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isISOControl(c) && !Character.isWhitespace(c))
                throw new IOException("Откройте текстовый файл.");
            meaningful |= Character.isLetterOrDigit(c);
        }
        if (!meaningful) throw new IOException("Добавьте текст для озвучки.");
    }

    // Prefer whole sentences, then clauses, then whitespace. Never split a surrogate pair.
    static List<String> split(String text) throws IOException {
        validate(text);
        List<String> parts = new ArrayList<>();
        for (String line : text.split("[\\r\\n]+")) {
            String s = line.replaceAll("[\\s\\u00a0]+", " ").trim();
            while (!s.isEmpty()) {
                int stop = Math.min(MAX_PHRASE, s.length());
                if (stop < s.length()) {
                    int lastSpace = 0, clause = 0, sentence = 0;
                    for (int i = 1; i <= stop; i++) {
                        if (s.charAt(i) != ' ') continue;
                        lastSpace = i;
                        char prev = s.charAt(i - 1);
                        if (",:;–—".indexOf(prev) >= 0) clause = i;
                        if (".?!…".indexOf(prev) >= 0) sentence = i;
                    }
                    if (sentence != 0) stop = sentence;
                    else if (clause != 0) stop = clause;
                    else if (lastSpace != 0) stop = lastSpace;
                    if (Character.isHighSurrogate(s.charAt(stop - 1))) stop--;
                    while (stop > 1 && Character.getType(s.charAt(stop)) == Character.NON_SPACING_MARK) stop--;
                }
                String part = s.substring(0, stop).trim();
                if (part.codePoints().anyMatch(Character::isLetterOrDigit)) parts.add(part);
                s = s.substring(stop).trim();
            }
        }
        if (parts.isEmpty()) throw new IOException("Добавьте текст для озвучки.");
        return parts;
    }
}
