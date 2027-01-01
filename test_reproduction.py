"""Offline checks with existing summaries or literal values, without simulation."""
import importlib.util, pathlib, subprocess, sys, tempfile, unittest
root=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("reproduce",root/'reproduce.py')
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
class Tests(unittest.TestCase):
    def test_integrity(self):
        r.verify_inputs()
    def test_na_is_not_a_number(self):
        self.assertFalse(r.compare([None],[0.0]))
        self.assertFalse(r.compare(['NA'],['0']))
    def test_reordered_or_missing_series(self):
        self.assertFalse(r.compare([1,2],[2,1]))
        self.assertFalse(r.compare({'a':[]},{}))
    def test_limits(self):
        self.assertTrue(r.compare(.2,.2+5e-13))
        self.assertFalse(r.compare(.2,.2+2e-12))
    def test_non_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp)
            p=subprocess.run([sys.executable,'-I','-B',str(root/'reproduce.py'),str(d)],capture_output=True,text=True)
            self.assertEqual(p.returncode,2)
            self.assertIn('Destination already exists',p.stderr)
            self.assertEqual(list(d.iterdir()),[])
    def test_complete_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=pathlib.Path(tmp)/'tables and plots'
            subprocess.run([sys.executable,'-I','-B',str(root/'reproduce.py'),str(dest)],check=True)
            self.assertEqual(len(list(r.hashes(dest/'SHA256SUMS'))),44)
if __name__=='__main__':unittest.main(verbosity=2)
