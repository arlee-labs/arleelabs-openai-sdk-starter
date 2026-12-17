import unittest
from unittest.mock import MagicMock, patch
from first_chat import run, DEFAULT_BASE_URL


@patch.dict("os.environ", {"ARLEE_API_KEY": "mock"})
class ChatTest(unittest.TestCase):
    @patch("builtins.print")
    def test_preview_and_live(self, output):
        factory = MagicMock()
        run(False, factory)
        factory.assert_not_called()
        send = factory.return_value.__enter__.return_value.chat.completions.create
        choice = send.return_value.choices[0]
        choice.finish_reason = "stop"
        choice.message.content = "Kyoto on Foot"
        run(True, factory)
        factory.assert_called_once_with(base_url=DEFAULT_BASE_URL, api_key="mock", timeout=30, max_retries=0)
        send.assert_called_once()
        output.assert_called_with("Kyoto on Foot")
        choice.finish_reason = "length"
        with self.assertRaises(SystemExit):
            run(True, factory)

    @patch.dict("os.environ", {"ARLEE_API_KEY": ""})
    def test_missing_key(self):
        factory = MagicMock()
        with self.assertRaises(SystemExit):
            run(True, factory)
        factory.assert_not_called()
