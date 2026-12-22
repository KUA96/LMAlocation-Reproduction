"""Offline smoke tests for the v4-only package."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from demo.app import app


class V4OnlyPackage(unittest.TestCase):
    def test_demo_archive_and_missing_key(self):
        with patch.dict("os.environ", {"LMA_API_KEY": "", "LMA_DEMO_ENABLE_LIVE": "1"}), TestClient(app) as client:
            for path in ("/", "/static/app.js", "/api/examples", "/api/status"):
                self.assertEqual(client.get(path).status_code, 200, path)
            self.assertEqual(client.post("/api/analyze", json={
                "requirement": "A legal test sentence.", "category": "semantic"
            }).status_code, 503)
