"""Local-only launcher identity regressions; no private footage or scene is read."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest

from tools.open_preview import free_port, matches_server


class ServerIdentityTests(unittest.TestCase):
    def setUp(self):
        self.resources = {"/": b"viewer build A", "/scenes/test/map.json": b'{"tiles":[]}',
                          "/scenes/test/drive.json": b'{"t":[0,1]}'}
        resources = self.resources

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/scenes/index.json":
                    data = b'{"scenes":[{"name":"unrelated"}]}'
                else:
                    data = resources.get(self.path)
                self.send_response(200 if data is not None else 404)
                self.end_headers()
                if data is not None:
                    self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def test_selected_viewer_and_scene_bytes_must_match(self):
        self.assertTrue(matches_server(self.port, dict(self.resources)))
        expected = dict(self.resources, **{"/scenes/test/drive.json": b"different drive"})
        self.assertFalse(matches_server(self.port, expected))

    def test_nonempty_scene_index_is_not_enough(self):
        self.assertFalse(matches_server(self.port, {"/scenes/requested/map.json": b"requested"}))

    def test_stale_viewer_build_is_rejected(self):
        self.assertFalse(matches_server(self.port, dict(self.resources, **{"/": b"viewer build B"})))

    def test_busy_port_is_left_alone(self):
        alternate = free_port(self.port)
        self.assertNotEqual(alternate, self.port)
        self.assertTrue(matches_server(self.port, self.resources))


if __name__ == "__main__":
    unittest.main()
