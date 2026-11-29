"""Install a trusted, local native skill package into the deployment registry."""
import argparse
import ast
import json
from pathlib import Path

from composed_skills import DIRECTORY, descriptor, plugin_root
from production_catalog import plugin_version, publish


def install(manifest):
    manifest = Path(manifest)
    spec = descriptor(manifest)
    name = spec['id']
    if (DIRECTORY / manifest.name).exists():
        raise ValueError('This name belongs to a bundled action')
    implementation = manifest.with_suffix('.py').read_bytes()
    tree = ast.parse(implementation)
    hooks = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = {'execute', 'audit', 'validate_asset'} - hooks
    if missing:
        raise ValueError('Missing plugin functions: ' + ', '.join(sorted(missing)))
    publish(plugin_root(), name, {manifest.name: manifest.read_bytes(), name+'.py': implementation})
    return {'action': name, 'version': plugin_version(name)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    print(json.dumps(install(parser.parse_args().manifest)))
