import asyncio
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch
from unittest.mock import MagicMock

import prompt_enhancer_keys as keys
from test_prompt_enhancer_local import _load_nodes_module


class TestLocalKeys(unittest.TestCase):
    def setUp(self):
        directory = Path(tempfile.gettempdir()) / f"pe-keys-{uuid.uuid4().hex}"
        directory.mkdir()
        self.addCleanup(shutil.rmtree, directory, True)
        self.env = directory / ".env"
        self.override = patch.object(keys, "ENV_FILE", self.env)
        self.override.start()
        self.addCleanup(self.override.stop)

    def test_manual_edits_and_save_preserve_other_connections(self):
        self.env.write_text("# keep this comment\nOPENROUTER_API_KEY=manual-key\nNANOGPT_API_KEY='other-key'\n")
        self.assertEqual(keys.get_key("https://openrouter.ai/api/v1/"), "manual-key")
        keys.save_key("https://openrouter.ai/api/v1", "saved-'key-$literal")
        self.assertEqual(keys.get_key("https://openrouter.ai/api/v1"), "saved-'key-$literal")
        self.assertEqual(keys.get_key("https://nano-gpt.com/api/v1"), "other-key")
        self.assertIn("# keep this comment", self.env.read_text())
        self.env.write_text("OPENROUTER_API_KEY=edited-again\n")
        self.assertEqual(keys.get_key("https://openrouter.ai/api/v1"), "edited-again")

    def test_custom_endpoints_are_isolated(self):
        first, second = "http://127.0.0.1:8081/v1", "http://127.0.0.1:8082/v1"
        keys.save_key(first, "first-key")
        self.assertEqual(keys.get_key(first), "first-key")
        self.assertEqual(keys.get_key(second), "")
        self.assertEqual(keys.get_key("https://openrouter.ai/other/v1"), "")
        with self.assertRaises(ValueError):
            keys.save_key(first, "bad\nINJECTED=key")

    def test_execution_and_model_picker_resolve_saved_key_without_workflow_key(self):
        nodes, output = _load_nodes_module()
        self.addCleanup(shutil.rmtree, output, True)
        url = "https://nano-gpt.com/api/v1"
        keys.save_key(url, "fake-runtime-key")
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"Enhanced prompt"}}]}'
        with patch("urllib.request.urlopen", return_value=response) as send:
            result = nodes.PromptEnhancer().enhance(backend="NanoGPT", api_url=url, prompt="An idea")
            self.assertEqual(result, ("Enhanced prompt",))
            request = send.call_args.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer fake-runtime-key")
            self.assertEqual(request.get_header("X-api-key"), "fake-runtime-key")

        class Request:
            async def json(self):
                return {"api_url": url, "api_key": ""}

        response.__enter__.return_value.read.return_value = b'{"data":[{"id":"test-model"}]}'
        with patch("urllib.request.urlopen", return_value=response) as send:
            self.assertTrue(asyncio.run(nodes.prompt_enhancer_models(Request()))["ok"])
            self.assertEqual(send.call_args.args[0].get_header("Authorization"), "Bearer fake-runtime-key")

    def test_credentials_route_does_not_return_secrets_and_rejects_remote_writes(self):
        nodes, output = _load_nodes_module()
        self.addCleanup(shutil.rmtree, output, True)

        class Request:
            remote = "127.0.0.1"
            host = "127.0.0.1:8188"
            headers = {"Origin": "http://127.0.0.1:8188"}
            body = {"api_url": "https://openrouter.ai/api/v1", "api_key": "fake-secret"}

            async def json(self):
                return self.body

        request = Request()
        response = asyncio.run(nodes.prompt_enhancer_credentials(request))
        self.assertTrue(response["saved"])
        self.assertNotIn("fake-secret", str(response))
        request.body = {"api_url": "https://openrouter.ai/api/v1"}
        self.assertTrue(asyncio.run(nodes.prompt_enhancer_credentials(request))["saved"])
        request.remote = "203.0.113.8"
        self.assertFalse(asyncio.run(nodes.prompt_enhancer_credentials(request))["ok"])
        request.remote = "127.0.0.1"
        request.headers = {"Origin": "https://unrelated.example"}
        self.assertFalse(asyncio.run(nodes.prompt_enhancer_credentials(request))["ok"])


if __name__ == "__main__":
    unittest.main()
