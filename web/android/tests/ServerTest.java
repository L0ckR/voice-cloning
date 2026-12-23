package io.lockr.slogweb;

import java.net.Socket;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public final class ServerTest {
    private static String send(URI root, String method, String path, String host) throws Exception {
        try (Socket s = new Socket(root.getHost(), root.getPort())) {
            s.setSoTimeout(3500);
            String query = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n\r\n";
            s.getOutputStream().write(query.getBytes(StandardCharsets.US_ASCII));
            return new String(s.getInputStream().readAllBytes(), StandardCharsets.ISO_8859_1);
        }
    }

    public static void main(String[] args) throws Exception {
        Path assets = Path.of(args[0]);
        try (LocalSite site = new LocalSite(name -> Files.newInputStream(assets.resolve(name)))) {
            URI root = URI.create(site.url());
            assert root.getHost().equals("127.0.0.1");
            String host = root.getAuthority();
            String index = send(root, "GET", "/", host);
            assert index.contains("200 OK") && index.contains("<!doctype html>");
            assert index.contains("Cross-Origin-Embedder-Policy: require-corp");
            assert index.contains("connect-src 'self'");
            for (String file : Bundled.FILES.keySet()) {
                String head = send(root, "HEAD", file, host);
                assert head.startsWith("HTTP/1.1 200 OK");
                assert head.endsWith("\r\n\r\n");
                if (file.endsWith(".wasm")) assert head.contains("Content-Type: application/wasm");
                assert head.contains("Content-Length: " + Bundled.FILES.get(file));
            }
            assert send(root, "GET", "/../index.html", host).contains("404 Not Found");
            assert send(root, "GET", "/manifest.json", host).contains("404 Not Found");
            assert send(root, "GET", "/app.mjs?x", host).contains("404 Not Found");
            assert send(root, "POST", "/", host).contains("405 Method Not Allowed");
            assert send(root, "GET", "/", "localhost").contains("403 Forbidden");
            assert send(root, "GET", "/", host + "\r\nHost: " + host).contains("403 Forbidden");
            System.out.println("Loopback HTTP, asset allowlist and headers OK");
        }
    }
}
