package io.lockr.slogweb;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.IOException;

public final class Launcher extends Activity {
    private static final int GREEN = 0xff006652;
    private LinearLayout page;
    private TextView status;
    private Button open, stop;
    private LocalSite site;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setFitsSystemWindows(true);
        scroll.setBackgroundColor(0xfff5f5ef);
        page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setGravity(Gravity.CENTER);
        page.setPadding(dp(24), dp(28), dp(24), dp(28));
        scroll.addView(page);
        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.mark);
        page.addView(mark, dp(68), dp(68));
        text("Слог · WebGPU", 28).setTypeface(Typeface.DEFAULT_BOLD);
        text("Откройте страницу в Chrome и выберите папку модели. "
                + "Голос и текст обрабатываются в браузере на этом устройстве.", 16);
        status = text("Локальная страница остановлена", 15);
        status.setTextColor(GREEN);
        status.setTextIsSelectable(true);
        open = button("Открыть в Chrome", GREEN, Color.WHITE);
        open.setOnClickListener(v -> launch());
        stop = button("Остановить", 0xffdef2e5, GREEN);
        stop.setOnClickListener(v -> shutdown());
        stop.setEnabled(false);
        stop.setAlpha(.5f);
        text("Оставьте приложение открытым в фоне. Если Android остановит его, "
                + "запустите страницу снова. Сетевое разрешение нужно для связи с Chrome через 127.0.0.1.", 14);
        setContentView(scroll);
    }

    private void launch() {
        open.setEnabled(false);
        if (site != null) {
            openBrowser();
            return;
        }
        new Thread(() -> {
            try {
                LocalSite server = new LocalSite(name -> getAssets().open(name));
                runOnUiThread(() -> {
                    if (isFinishing() || isDestroyed()) {
                        server.close();
                        return;
                    }
                    site = server;
                    openBrowser();
                });
            } catch (IOException | SecurityException e) {
                runOnUiThread(() -> {
                    status.setText("Не удалось открыть локальный порт.");
                    open.setEnabled(true);
                });
            }
        }, "slog-start").start();
    }

    private void openBrowser() {
        String url = site.url();
        status.setText(url);
        stop.setEnabled(true);
        stop.setAlpha(1f);
        open.setEnabled(true);
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url))
                    .setPackage("com.android.chrome").addCategory(Intent.CATEGORY_BROWSABLE));
        } catch (ActivityNotFoundException | SecurityException e) {
            status.setText("Chrome недоступен. Скопируйте адрес в браузер с WebGPU.\n" + url);
        }
    }

    private void shutdown() {
        if (site != null) site.close();
        site = null;
        stop.setEnabled(false);
        stop.setAlpha(.5f);
        status.setText("Локальная страница остановлена");
    }

    @Override protected void onDestroy() {
        shutdown();
        super.onDestroy();
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private TextView text(String label, int size) {
        TextView view = new TextView(this);
        view.setText(label);
        view.setTextSize(size);
        view.setTextColor(0xff183c32);
        view.setGravity(Gravity.CENTER);
        view.setLineSpacing(dp(2), 1f);
        view.setPadding(0, dp(12), 0, dp(12));
        page.addView(view);
        return view;
    }

    private Button button(String label, int color, int foreground) {
        Button view = new Button(this);
        view.setText(label);
        view.setTextSize(17);
        view.setAllCaps(false);
        view.setTextColor(foreground);
        view.setMinHeight(dp(54));
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(color);
        bg.setCornerRadius(dp(15));
        view.setBackground(bg);
        view.setStateListAnimator(null);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = dp(10);
        page.addView(view, params);
        return view;
    }
}
