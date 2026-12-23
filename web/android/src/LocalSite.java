package io.lockr.slogweb;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;

final class LocalSite implements AutoCloseable {
    interface Assets { InputStream open(String name) throws IOException; }
    private final ServerSocket listener;
    private final String host;
    private final Assets assets;
    private final ExecutorService pool = Executors.newFixedThreadPool(4);
    private final Set<Socket> clients = ConcurrentHashMap.newKeySet();

    LocalSite(Assets assets) throws IOException {
        this.assets = assets;
        listener = new ServerSocket(0, 8, InetAddress.getByAddress(new byte[]{127, 0, 0, 1}));
        host = "127.0.0.1:" + listener.getLocalPort();
        new Thread(this::accept, "slog-localhost").start();
    }

    String url() { return "http://" + host + "/"; }

    private void accept() {
        try {
            while (!listener.isClosed()) {
                Socket channel = listener.accept();
                if (clients.size() >= 12) {
                    channel.close();
                    continue;
                }
                clients.add(channel);
                pool.execute(() -> {
                    try (Socket socket = channel) {
                        socket.setSoTimeout(3500);
                        respond(new BufferedInputStream(socket.getInputStream()), socket.getOutputStream());
                    } catch (IOException ignored) {
                        // Browser aborted the request or did not finish its headers in time.
                    } finally {
                        clients.remove(channel);
                    }
                });
            }
        } catch (IOException | RejectedExecutionException ignored) {
            // Closing the listener also interrupts accept().
        } finally {
            close();
        }
    }

    private void respond(InputStream input, OutputStream output) throws IOException {
        byte[] head = new byte[8192];
        int n = 0;
        while (true) {
            if (n == head.length) { error(output, "431 Request Header Fields Too Large"); return; }
            int b = input.read();
            if (b < 0) return;
            head[n++] = (byte)b;
            if (n >= 4 && b == 10 && head[n-2] == 13 && head[n-3] == 10 && head[n-4] == 13) break;
        }
        String[] lines = new String(head, 0, n, StandardCharsets.US_ASCII).split("\r\n");
        String[] request = lines[0].split(" ", -1);
        if (request.length != 3 || !(request[2].equals("HTTP/1.1") || request[2].equals("HTTP/1.0"))) {
            error(output, "400 Bad Request"); return;
        }
        if (!request[0].equals("GET") && !request[0].equals("HEAD")) {
            error(output, "405 Method Not Allowed"); return;
        }
        boolean foundHost = false;
        for (int i = 1; i < lines.length; i++) {
            int colon = lines[i].indexOf(':');
            if (colon < 1 || !lines[i].substring(0, colon).matches("[a-zA-Z0-9_-]+")) {
                error(output, "400 Bad Request"); return;
            }
            if (lines[i].substring(0, colon).equalsIgnoreCase("host")) {
                if (foundHost || !lines[i].substring(colon + 1).trim().equals(host)) {
                    error(output, "403 Forbidden"); return;
                }
                foundHost = true;
            }
        }
        if (!foundHost) { error(output, "403 Forbidden"); return; }
        String path = request[1].equals("/") ? "/index.html" : request[1];
        // Generated at build time from the exact list of public assets.
        Integer length = Bundled.FILES.get(path);
        if (length == null) { error(output, "404 Not Found"); return; }
        String mime = path.endsWith(".wasm") ? "application/wasm"
                : path.endsWith(".mjs") ? "text/javascript"
                : path.endsWith(".css") ? "text/css" : "text/html";
        String headers = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: " + mime
                + "\r\nContent-Length: " + length + "\r\nCache-Control: no-store\r\n"
                + "Cross-Origin-Opener-Policy: same-origin\r\n"
                + "Cross-Origin-Embedder-Policy: require-corp\r\n"
                + "Cross-Origin-Resource-Policy: same-origin\r\n"
                + "X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
                + "Content-Security-Policy: default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; "
                + "worker-src 'self' blob:; connect-src 'self'; style-src 'self'; "
                + "img-src data:; media-src blob:; frame-ancestors 'none'\r\n\r\n";
        output.write(headers.getBytes(StandardCharsets.US_ASCII));
        if (request[0].equals("HEAD")) return;
        try (InputStream source = assets.open(path.substring(1))) {
            byte[] buf = new byte[65536];
            int count;
            while ((count = source.read(buf)) != -1) output.write(buf, 0, count);
        }
    }

    private static void error(OutputStream output, String status) throws IOException {
        output.write(("HTTP/1.1 " + status + "\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                .getBytes(StandardCharsets.US_ASCII));
    }

    @Override public void close() {
        try { listener.close(); } catch (IOException ignored) {}
        pool.shutdownNow();
        for (Socket socket : clients) {
            try { socket.close(); } catch (IOException ignored) {}
        }
    }
}
