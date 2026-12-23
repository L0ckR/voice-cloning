package io.lockr.voice;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Stream PCM to disk a phrase at a time. Finalize the RIFF header on close. */
final class WaveFile implements AutoCloseable {
    static final int RATE = 24000;
    private final RandomAccessFile out;
    private long written;

    WaveFile(File file) throws IOException {
        out = new RandomAccessFile(file, "rw");
        out.setLength(0);
        out.seek(44);
    }

    void append(short[] pcm) throws IOException {
        if (pcm == null || pcm.length == 0) throw new IOException("Пустой отклик модели.");
        if (written > 0) {
            byte[] silence = new byte[RATE * 2 * 140 / 1000];
            out.write(silence);
            written += silence.length;
        }
        if (written + pcm.length * 2L > Integer.MAX_VALUE - 44L)
            throw new IOException("Разделите текст на более короткие файлы.");
        ByteBuffer b = ByteBuffer.allocate(32768).order(ByteOrder.LITTLE_ENDIAN);
        for (short sample : pcm) {
            if (!b.hasRemaining()) {
                out.write(b.array());
                b.clear();
            }
            b.putShort(sample);
        }
        out.write(b.array(), 0, b.position());
        written += pcm.length * 2L;
    }

    @Override public void close() throws IOException {
        try {
            out.seek(0);
            out.writeBytes("RIFF");
            out.writeInt(Integer.reverseBytes(36 + (int) written));
            out.writeBytes("WAVEfmt ");
            ByteBuffer format = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN);
            format.putInt(16).putShort((short) 1).putShort((short) 1)
                  .putInt(RATE).putInt(RATE * 2).putShort((short) 2).putShort((short) 16);
            out.write(format.array());
            out.writeBytes("data");
            out.writeInt(Integer.reverseBytes((int) written));
        } finally {
            out.close();
        }
    }
}
