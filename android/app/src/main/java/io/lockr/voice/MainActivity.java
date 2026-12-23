package io.lockr.voice;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.Bundle;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

import static android.view.ViewGroup.LayoutParams.MATCH_PARENT;
import static android.view.ViewGroup.LayoutParams.WRAP_CONTENT;

public final class MainActivity extends Activity {
    private static final int MODEL = 1, TEXT = 2, SAVE = 3;
    private static final int INK = 0xff142e27, MUTED = 0xff50655f, GREEN = 0xff006652;
    private static final int MINT = 0xffdef2e5, RED = 0xffad3526;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean stop = new AtomicBoolean();
    private ModelStore models;
    private File audio;
    private ScrollView scroll;
    private LinearLayout result;
    private TextView modelName, modelDetail, notice, counter, time;
    private EditText editor;
    private Button model, open, clear, action, play, save;
    private SeekBar seek;
    private ProgressBar progress;
    private MediaPlayer player;
    private boolean busy;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        models = new ModelStore(getNoBackupFilesDir());
        audio = new File(getCacheDir(), "speech.wav");
        layout();
        try {
            models.recover();
            new File(getCacheDir(), "speech.part").delete();
        } catch (IOException e) {
            message(e.getMessage(), true);
        }
        refresh();
        if (audio.isFile()) showPlayer();
    }

    private void layout() {
        scroll = new ScrollView(this);
        scroll.setBackgroundColor(0xfff5f5ef);
        scroll.setFillViewport(true);
        scroll.setFitsSystemWindows(true);
        LinearLayout page = column();
        page.setFocusableInTouchMode(true);
        scroll.addView(page, MATCH_PARENT, WRAP_CONTENT);
        scroll.addOnLayoutChangeListener((v, l, t, r, b, pl, pt, pr, pb) -> {
            int side = Math.max(dp(18), (r - l - dp(580)) / 2);
            if (page.getPaddingLeft() != side) page.setPadding(side, dp(22), side, dp(24));
        });

        LinearLayout header = row();
        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.mark);
        header.addView(mark, dp(42), dp(42));
        TextView title = label("Слог", 28, INK, true);
        title.setPadding(dp(12), 0, 0, 0);
        stretch(header, title);
        TextView offline = label("Без интернета", 12, GREEN, true);
        offline.setPadding(dp(12), dp(7), dp(12), dp(7));
        offline.setBackground(shape(MINT, 20));
        header.addView(offline);
        add(page, header, 0);

        LinearLayout voice = row();
        voice.setBackground(shape(0xffe6ebe2, 20));
        voice.setPadding(dp(16), dp(10), dp(10), dp(10));
        LinearLayout info = column();
        modelName = label("", 16, INK, true);
        modelDetail = label("", 13, MUTED, false);
        add(info, modelName, 0);
        add(info, modelDetail, 2);
        stretch(voice, info);
        model = button("Выбрать", GREEN, Color.WHITE, v -> choose(MODEL));
        voice.addView(model);
        add(page, voice, 20);

        LinearLayout input = card();
        LinearLayout tools = row();
        stretch(tools, label("Текст", 20, INK, true));
        open = button("Из файла", GREEN, MINT, v -> choose(TEXT));
        tools.addView(open);
        add(input, tools, 0);
        editor = new EditText(this);
        editor.setGravity(Gravity.TOP | Gravity.START);
        editor.setHint("Введите текст или откройте файл TXT или MD…");
        editor.setHintTextColor(0xff697972);
        editor.setTextColor(INK);
        editor.setTextSize(17);
        editor.setLineSpacing(dp(2), 1.0f);
        editor.setMinLines(5);
        editor.setMaxLines(9);
        editor.setVerticalScrollBarEnabled(true);
        editor.setBackground(null);
        editor.setPadding(0, dp(8), 0, dp(8));
        editor.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE
                | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        editor.setImeOptions(EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        editor.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        editor.setSaveEnabled(false);
        editor.setOnTouchListener((v, event) -> {
            if (v.canScrollVertically(-1) || v.canScrollVertically(1))
                v.getParent().requestDisallowInterceptTouchEvent(true);
            return false;
        });
        add(input, editor, 8);
        LinearLayout bottom = row();
        counter = label("", 13, MUTED, false);
        stretch(bottom, counter);
        clear = button("Очистить", MUTED, Color.TRANSPARENT, v -> editor.setText(""));
        bottom.addView(clear);
        add(input, bottom, 0);
        add(page, input, 14);

        action = button("Озвучить", Color.WHITE, GREEN, v -> {
            if (busy) {
                stop.set(true);
                action.setEnabled(false);
                action.setText("Останавливаю…");
            } else if (!models.installed()) {
                choose(MODEL);
            } else {
                speak(editor.getText().toString());
            }
        });
        action.setTextSize(18);
        action.setMinHeight(dp(56));
        add(page, action, 16);
        progress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progress.setIndeterminate(true);
        progress.setVisibility(View.GONE);
        add(page, progress, 8);
        notice = label("", 14, MUTED, false);
        notice.setGravity(Gravity.CENTER);
        notice.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        add(page, notice, 10);

        result = card();
        LinearLayout meta = row();
        stretch(meta, label("Последняя запись", 16, INK, true));
        time = label("", 13, MUTED, false);
        meta.addView(time);
        add(result, meta, 0);
        seek = new SeekBar(this);
        seek.setContentDescription("Позиция воспроизведения");
        seek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onStartTrackingTouch(SeekBar s) {}
            public void onStopTrackingTouch(SeekBar s) {}
            public void onProgressChanged(SeekBar s, int position, boolean user) {
                if (user && player != null) {
                    player.seekTo(position);
                    updateTime(position);
                }
            }
        });
        seek.setPadding(dp(12), dp(16), dp(12), dp(16));
        add(result, seek, 6);
        LinearLayout controls = row();
        play = button("Слушать", Color.WHITE, GREEN, v -> toggle());
        stretch(controls, play);
        controls.addView(new View(this), dp(8), 1);
        save = button("Сохранить WAV", GREEN, MINT, v -> choose(SAVE));
        controls.addView(save);
        add(result, controls, 4);
        result.setVisibility(View.GONE);
        add(page, result, 10);

        editor.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            public void onTextChanged(CharSequence s, int start, int before, int count) {}
            public void afterTextChanged(Editable s) { refresh(); }
        });
        setContentView(scroll);
    }

    private void choose(int request) {
        Intent intent;
        if (request == MODEL) {
            intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
        } else if (request == TEXT) {
            intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*")
                    .putExtra(Intent.EXTRA_MIME_TYPES, new String[]{
                            "text/*", "application/octet-stream", "application/markdown"})
                    .addCategory(Intent.CATEGORY_OPENABLE);
        } else {
            intent = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("audio/wav")
                    .putExtra(Intent.EXTRA_TITLE, "Слог.wav").addCategory(Intent.CATEGORY_OPENABLE);
        }
        intent.putExtra(Intent.EXTRA_LOCAL_ONLY, true);
        try {
            startActivityForResult(intent, request);
        } catch (ActivityNotFoundException e) {
            message("Установите системное приложение для выбора файлов.", true);
        }
    }

    @Override protected void onActivityResult(int request, int code, Intent data) {
        super.onActivityResult(request, code, data);
        if (code != RESULT_OK || data == null || data.getData() == null || busy) return;
        Uri uri = data.getData();
        if (request == MODEL) {
            start("Чтение папки…", true, () -> {
                models.importFrom(getContentResolver(), uri, stop, this::report);
                return () -> message("Модель проверена и установлена.", false);
            });
        } else if (request == TEXT) {
            start("Чтение текста…", false, () -> {
                try (InputStream input = getContentResolver().openInputStream(uri)) {
                    String text = TextInput.decode(input);
                    return () -> {
                        editor.setText(text);
                        editor.setSelection(0);
                        message("", false);
                    };
                }
            });
        } else if (request == SAVE) {
            start("Сохранение…", false, () -> {
                try (OutputStream out = getContentResolver().openOutputStream(uri, "wt")) {
                    if (out == null) throw new IOException("Не удалось открыть файл для записи.");
                    Files.copy(audio.toPath(), out);
                }
                return () -> message("WAV сохранён.", false);
            });
        }
    }

    private void speak(String text) {
        if (player != null) {
            player.release();
            player = null;
        }
        result.setVisibility(View.GONE);
        start("Загрузка модели…", true, () -> {
            File partial = new File(getCacheDir(), "speech.part");
            try {
                List<String> phrases = TextInput.split(text);
                try (VoiceEngine engine = new VoiceEngine(models.current, stop);
                     WaveFile wave = new WaveFile(partial)) {
                    for (int i = 0; i < phrases.size(); i++) {
                        report("Озвучиваю фрагмент " + (i + 1) + " из " + phrases.size());
                        wave.append(engine.synthesize(phrases.get(i), stop));
                    }
                }
                if (stop.get()) throw new CancellationException();
                if (!partial.renameTo(audio)) throw new IOException("Не удалось записать WAV.");
                return () -> {
                    message("Запись готова · WAV, 24 кГц", false);
                    scroll.post(() -> scroll.fullScroll(View.FOCUS_DOWN));
                };
            } finally {
                partial.delete();
            }
        });
    }

    private interface Job { Runnable run() throws Exception; }

    private void start(String label, boolean cancellable, Job job) {
        if (busy) return;
        getSystemService(InputMethodManager.class).hideSoftInputFromWindow(editor.getWindowToken(), 0);
        busy = true;
        stop.set(false);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        progress.setVisibility(View.VISIBLE);
        action.setText(cancellable ? "Отменить" : "Подождите…");
        action.setEnabled(cancellable);
        refresh();
        message(label, false);
        worker.execute(() -> {
            try {
                Runnable success = job.run();
                finishJob(success);
            } catch (CancellationException e) {
                finishJob(() -> message("Отменено.", false));
            } catch (OutOfMemoryError e) {
                finishJob(() -> message("Недостаточно памяти. Закройте другие приложения.", true));
            } catch (LinkageError e) {
                finishJob(() -> message("Устройство несовместимо с ONNX Runtime.", true));
            } catch (Exception e) {
                String reason = e instanceof IOException || e instanceof IllegalArgumentException
                        ? e.getMessage() : "Проверьте модель, доступ к файлам и свободную память.";
                if (e instanceof ai.onnxruntime.OrtException)
                    reason = "Ошибка ONNX Runtime. Проверьте совместимость модели и память.";
                String detail = reason == null ? "Не удалось выполнить операцию." : reason;
                finishJob(() -> message(detail, true));
            }
        });
    }

    private void finishJob(Runnable onDone) {
        runOnUiThread(() -> {
            if (isDestroyed() || isFinishing()) return;
            busy = false;
            progress.setVisibility(View.GONE);
            getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            refresh();
            onDone.run();
            if (result.getVisibility() == View.GONE && audio.isFile()) showPlayer();
        });
    }

    private void report(String text) {
        runOnUiThread(() -> {
            if (!isDestroyed() && !stop.get()) message(text, false);
        });
    }

    private void message(String text, boolean error) {
        notice.setText(text);
        notice.setTextColor(error ? RED : MUTED);
        notice.setVisibility(text.isEmpty() ? View.GONE : View.VISIBLE);
    }

    private void refresh() {
        boolean ready = models.installed();
        modelName.setText(ready ? "Голос v1" : "Папка модели");
        modelDetail.setText(ready ? "Qwen3-TTS · 24 кГц" : "С файлом manifest.json");
        model.setText(ready ? "Заменить" : "Выбрать");
        model.setEnabled(!busy);
        open.setEnabled(!busy);
        editor.setEnabled(!busy);
        save.setEnabled(!busy);
        int n = editor.length();
        clear.setEnabled(!busy && n > 0);
        counter.setText(n + " / 20 000");
        counter.setTextColor(n > TextInput.MAX_CHARS ? RED : MUTED);
        if (!busy) {
            boolean valid = !ready || (n > 0 && n <= TextInput.MAX_CHARS);
            action.setText(ready ? "Озвучить" : "Подключить модель v1");
            action.setEnabled(valid);
            action.setAlpha(valid ? 1f : .45f);
            if (notice.length() == 0) message(ready ? "" : "Модель хранится только на устройстве.", false);
        }
    }

    private void showPlayer() {
        if (player != null) player.release();
        player = new MediaPlayer();
        try {
            player.setDataSource(audio.getAbsolutePath());
            player.prepare();
            player.setOnCompletionListener(mp -> {
                mp.seekTo(0);
                progressTime(0);
                play.setText("Слушать");
            });
            seek.setMax(player.getDuration());
            progressTime(0);
            play.setEnabled(true);
        } catch (IOException | RuntimeException e) {
            player.release();
            player = null;
            play.setEnabled(false);
            time.setText("WAV");
            message("Не удалось воспроизвести запись. Можно сохранить WAV.", true);
        }
        play.setText("Слушать");
        result.setVisibility(View.VISIBLE);
    }

    private void toggle() {
        if (player == null) return;
        if (player.isPlaying()) {
            player.pause();
            play.setText("Слушать");
        } else {
            player.start();
            play.setText("Пауза");
            play.removeCallbacks(tick);
            play.post(tick);
        }
    }

    private final Runnable tick = new Runnable() {
        @Override public void run() {
            if (player != null && player.isPlaying()) {
                progressTime(player.getCurrentPosition());
                play.postDelayed(this, 250);
            }
        }
    };

    private void progressTime(int ms) {
        seek.setProgress(ms);
        updateTime(ms);
    }

    private void updateTime(int ms) {
        time.setText(clock(ms) + " / " + clock(seek.getMax()));
    }

    private static String clock(int ms) {
        return String.format(Locale.ROOT, "%d:%02d", ms / 60000, ms / 1000 % 60);
    }

    @Override protected void onPause() {
        if (player != null && player.isPlaying()) toggle();
        super.onPause();
    }

    @Override protected void onDestroy() {
        stop.set(true);
        worker.shutdownNow();
        play.removeCallbacks(tick);
        if (player != null) player.release();
        player = null;
        super.onDestroy();
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable shape(int color, int radius) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(color);
        bg.setCornerRadius(dp(radius));
        return bg;
    }

    private LinearLayout column() {
        LinearLayout container = new LinearLayout(this);
        container.setOrientation(LinearLayout.VERTICAL);
        return container;
    }

    private LinearLayout row() {
        LinearLayout container = new LinearLayout(this);
        container.setGravity(Gravity.CENTER_VERTICAL);
        return container;
    }

    private LinearLayout card() {
        LinearLayout view = column();
        view.setBackground(shape(Color.WHITE, 20));
        view.setPadding(dp(16), dp(14), dp(16), dp(10));
        return view;
    }

    private void add(LinearLayout container, View view, int top) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT);
        lp.topMargin = dp(top);
        container.addView(view, lp);
    }

    private static void stretch(LinearLayout row, View view) {
        row.addView(view, new LinearLayout.LayoutParams(0, WRAP_CONTENT, 1));
    }

    private TextView label(String text, int size, int color, boolean bold) {
        TextView label = new TextView(this);
        label.setText(text);
        label.setTextColor(color);
        label.setTextSize(size);
        if (bold) label.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        return label;
    }

    private Button button(String text, int fg, int bg, View.OnClickListener click) {
        Button b = new Button(this);
        b.setAllCaps(false);
        b.setText(text);
        b.setTextColor(fg);
        b.setTextSize(15);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setMinHeight(dp(48));
        b.setPadding(dp(12), dp(6), dp(12), dp(6));
        b.setStateListAnimator(null);
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x23000000),
                shape(bg, 14), shape(Color.WHITE, 14)));
        b.setOnClickListener(click);
        return b;
    }
}
