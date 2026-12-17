import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import qwen4_dashboard as dashboard
import qwen4_expert_cache as q


class DynamicDashboard(unittest.TestCase):
    def test_attach_without_profile(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(q, "server_pids", return_value={17}), \
                patch.object(q, "request", return_value={"status": "ok"}):
            results = Path(temp)
            folder = results / "pi-run-test/server"
            folder.mkdir(parents=True)
            meta = dict(actual=dict(cache_mib=5114), pid=17, argv=["--port", "12345"],
                        env=dict(LLAMA_MOE_CACHE_WARM="0"), profile_sha=None)
            q.save(folder / "load.json", meta)
            self.assertEqual(dashboard.current_run(results), (folder, 12345, None))
            panel = dashboard.Dashboard(folder, 12345, None)
            self.assertEqual(panel.profile, dict(run="pi-run-test", dynamic=True))
            for update in (dict(profile_sha="abc"), dict(exit=0), dict(env={"LLAMA_MOE_CACHE_WARM": "1"})):
                q.save(folder / "load.json", {**meta, **update})
                with self.assertRaises(ValueError):
                    dashboard.current_run(results)
