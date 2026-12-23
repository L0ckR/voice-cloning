package io.lockr.voice;

import android.content.ContentResolver;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;
import android.provider.DocumentsContract.Document;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/** SAF names are lookup keys only. Never resolve a provider-supplied path. */
final class ModelStore {
    final File current;
    private final File stage;
    private final File previous;

    ModelStore(File root) {
        current = new File(root, "model");
        stage = new File(root, "model.next");
        previous = new File(root, "model.previous");
    }

    boolean installed() {
        return new File(current, "manifest.json").isFile();
    }

    void recover() throws IOException {
        if (!current.exists() && previous.exists() && !previous.renameTo(current))
            throw new IOException("Не удалось восстановить модель.");
        clear(previous);
        clear(stage);
    }

    void importFrom(ContentResolver resolver, Uri tree, AtomicBoolean stop,
                    Consumer<String> progress) throws Exception {
        recover();
        List<String> files = new ArrayList<>();
        files.add("manifest.json");
        files.addAll(Arrays.asList(VoiceEngine.FILES));
        Map<String, Uri> found = new HashMap<>();
        Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(
                tree, DocumentsContract.getTreeDocumentId(tree));
        String[] columns = {Document.COLUMN_DISPLAY_NAME, Document.COLUMN_DOCUMENT_ID};
        try (Cursor cursor = resolver.query(children, columns, null, null, null)) {
            if (cursor == null) throw new IOException("Не удалось открыть папку.");
            while (cursor.moveToNext()) {
                if (stop.get()) throw new CancellationException();
                String name = cursor.getString(0);
                if (!files.contains(name)) continue;
                if (found.put(name, DocumentsContract.buildDocumentUriUsingTree(
                        tree, cursor.getString(1))) != null)
                    throw new IOException("Два файла с именем " + name);
            }
        }
        for (String name : files) {
            if (!found.containsKey(name))
                throw new IOException("В папке модели нет файла " + name);
        }
        if (!stage.mkdir()) throw new IOException("Не удалось создать папку модели.");
        try {
            byte[] buf = new byte[256 * 1024];
            long total = 0, next = 0;
            for (String name : files) {
                try (InputStream input = resolver.openInputStream(found.get(name));
                     FileOutputStream output = new FileOutputStream(new File(stage, name))) {
                    if (input == null) throw new IOException("Файл недоступен.");
                    long length = 0;
                    long limit = name.equals("manifest.json") ? 65536L
                            : name.endsWith(".onnx") ? 1024L << 20 : 32L << 20;
                    int count;
                    while ((count = input.read(buf)) != -1) {
                        if (stop.get()) throw new CancellationException();
                        length += count;
                        total += count;
                        if (length > limit || total > (4L << 30))
                            throw new IOException("Слишком большой файл модели " + name);
                        if (total >= next) {
                            if (stage.getUsableSpace() < (64L << 20))
                                throw new IOException("Освободите место для модели.");
                            progress.accept("Копирование модели · " + (total >> 20) + " МБ");
                            next = total + (16L << 20);
                        }
                        output.write(buf, 0, count);
                    }
                }
            }
            progress.accept("Проверка контрольных сумм…");
            VoiceEngine.validate(stage, stop);
            if (stop.get()) throw new CancellationException();
            if (current.exists() && !current.renameTo(previous))
                throw new IOException("Не удалось заменить модель.");
            if (!stage.renameTo(current)) {
                recover();
                throw new IOException("Не удалось установить модель.");
            }
            clear(previous);
        } finally {
            clear(stage);
        }
    }

    private static void clear(File folder) throws IOException {
        if (!folder.exists()) return;
        File[] files = folder.listFiles();
        if (files != null) {
            for (File file : files)
                if (!file.delete()) throw new IOException("Не удалось очистить папку модели.");
        }
        if (!folder.delete()) throw new IOException("Не удалось удалить папку модели.");
    }
}
