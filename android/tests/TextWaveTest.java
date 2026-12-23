package io.lockr.voice;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;

public final class TextWaveTest {
    private static void invalid(byte[] bytes) throws Exception {
        try {
            TextInput.decode(new ByteArrayInputStream(bytes));
            throw new AssertionError("Invalid input accepted");
        } catch (IOException expected) {}
    }

    public static void main(String[] args) throws Exception {
        for (String encoding : new String[]{"UTF-8", "UTF-16", "UTF-16LE"}) {
            String input = (encoding.equals("UTF-16") ? "" : "\uFEFF") + "Сло́г!\r\nПроверка.";
            String text = TextInput.decode(new ByteArrayInputStream(input.getBytes(encoding)));
            assert text.equals("Сло́г!\nПроверка.");
            assert TextInput.split(text).equals(List.of("Сло́г!", "Проверка."));
        }
        invalid(new byte[]{(byte)0xfe});
        invalid(new byte[]{0, 0, 'a'});
        invalid("<|im_start|>".getBytes(StandardCharsets.UTF_8));
        invalid("а".repeat(20001).getBytes(StandardCharsets.UTF_8));
        invalid(" ".getBytes(StandardCharsets.UTF_8));

        String chain = "Привет! " + "длинная строка ".repeat(120).trim();
        List<String> chunks = TextInput.split(chain);
        assert chunks.get(0).equals("Привет!");
        assert String.join(" ", chunks).equals(chain);
        for (String part : chunks) assert part.length() <= TextInput.MAX_PHRASE;
        String surrogate = "а".repeat(154) + "🎙голос";
        assert String.join("", TextInput.split(surrogate)).equals(surrogate);

        File target = File.createTempFile("wave", ".wav");
        try {
            short[] pcm = new short[20000];
            pcm[0] = 12345;
            pcm[19999] = -12345;
            try (WaveFile wave = new WaveFile(target)) {
                wave.append(pcm);
                wave.append(new short[]{5});
            }
            byte[] data = Files.readAllBytes(target.toPath());
            ByteBuffer b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN);
            assert data.length == 44 + 2 * (20000 + 3360 + 1);
            assert b.getInt(4) == data.length - 8;
            assert b.getShort(20) == 1 && b.getShort(22) == 1;
            assert b.getInt(24) == 24000 && b.getShort(34) == 16;
            assert b.getInt(40) == data.length - 44;
            assert b.getShort(44) == 12345 && b.getShort(44 + 39998) == -12345;
            for (int i = 44 + 40000; i < data.length - 2; i++) assert data[i] == 0;
            assert b.getShort(data.length - 2) == 5;
        } finally {
            target.delete();
        }
        System.out.println("Text input, phrase boundaries, PCM16 WAV OK");
    }
}
