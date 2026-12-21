import shutil
import subprocess
import tempfile
from pathlib import Path
import unittest
from hegel_contingency import media_pts, prefix_audit


class MediaTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg, ffprobe")
    def test_local_pts(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "synthetic.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f","lavfi", "-i",
                            "color=c=black:s=32x32:r=20:d=6", "-c:v","ffv1",str(file)], check=True)
            data = dict(label="target", clean_to_event=True, start=0., event=[5.5,5.5],
                        clock=[[0.,6.,1.,1.]], media=file.name)
            marked = media_pts.attach(data,d)
            self.assertEqual(len(marked["pts"]),111)
            self.assertEqual(prefix_audit.assess(marked)["4"]["indices"], list(range(0,31,2)))
            with self.assertRaises(ValueError):
                media_pts.attach(marked,d)
            with self.assertRaises(ValueError):
                media_pts.attach(dict(data,event=[8.,8.]),d)
