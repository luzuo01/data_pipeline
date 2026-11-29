"""Cold registration, frozen replay and order-level parameter coverage."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import composed_skills
from register_skill_plugin import install


class ExternalPackage(unittest.TestCase):
    def test_install_pin_and_load_snapshot_without_live_registry(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            name = 'new_fixture_action'
            spec = json.loads((composed_skills.DIRECTORY/'press_plunger.json').read_bytes())
            spec['id'] = name
            manifest = root/(name+'.json')
            manifest.write_text(json.dumps(spec))
            source = manifest.with_suffix('.py')
            source.write_text('def execute(executor, params): pass\n'
                              'def validate_asset(stage, root, binding): pass\n'
                              'def audit(samples, binding, index): return {"passed": False}\n')
            with patch('robot_adapters.ROOT',root):
                first = install(manifest)
                self.assertEqual(first, install(manifest))
                self.assertEqual(composed_skills.catalog()[name],spec)
                source.write_text(source.read_text()+'# changed implementation\n')
                with self.assertRaises(OSError):
                    install(manifest)
                snapshot = root/'source'
                snapshot.mkdir()
                (snapshot/composed_skills.REGISTRY_FILE).write_text(json.dumps({name:spec}))
                handler = snapshot/composed_skills.filename(name)
                handler.write_bytes(composed_skills.source_file(name).with_suffix('.py').read_bytes())
            with patch.dict('os.environ',GENIE_RUN_SOURCE=str(snapshot)):
                self.assertFalse(composed_skills.implementation(name).audit([],{},0)['passed'])
                handler.unlink()
                with self.assertRaisesRegex(ValueError,'frozen run'):
                    composed_skills.implementation(name)
