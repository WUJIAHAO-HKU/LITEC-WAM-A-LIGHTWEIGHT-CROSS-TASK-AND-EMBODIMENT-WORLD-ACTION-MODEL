import io
import threading
import time
import unittest
from idle_command_reader import commands_with_idle_poll


class IdleCommandTests(unittest.TestCase):
    def test_lines_and_eof(self):
        observations = []
        lines = list(commands_with_idle_poll(io.StringIO("status\nfailure\n"),
                     lambda: observations.append(True), .1))
        self.assertEqual(lines, ["status\n", "failure\n"])
        self.assertEqual(observations, [])

    def test_idle_observation_on_control_thread(self):
        owner = threading.get_ident()
        observed = []
        class Delayed:
            def __iter__(self):
                time.sleep(.08)
                yield "snapshot\n"
        self.assertEqual(list(commands_with_idle_poll(Delayed(),
                         lambda: observed.append(threading.get_ident()), .01)), ["snapshot\n"])
        self.assertGreater(len(observed), 0)
        self.assertEqual(set(observed), {owner})

    def test_input_error_propagates(self):
        class Broken:
            def __iter__(self):
                raise OSError("stdin failure")
        with self.assertRaises(OSError):
            list(commands_with_idle_poll(Broken(), lambda: None))


if __name__ == "__main__":
    unittest.main()
