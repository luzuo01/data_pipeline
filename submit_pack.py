"""Register ordinary equipment and recipes, then submit orders using their immutable IDs."""
import argparse
import base64
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(url, route, payload, key=None):
    headers = {'Content-Type':'application/json'}
    if key:
        headers['Idempotency-Key'] = key
    request = Request(url.rstrip('/')+'/v1/'+route, json.dumps(payload).encode(), headers)
    try:
        with urlopen(request, timeout=90) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(f'{route}: {exc.code} {exc.read().decode()}') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8786')
    actions = parser.add_subparsers(dest='action', required=True)
    register = actions.add_parser('register')
    register.add_argument('folder', type=Path)
    register.add_argument('receipt', type=Path)
    submit = actions.add_parser('submit')
    submit.add_argument('receipt', type=Path)
    submit.add_argument('order', type=Path)
    args = parser.parse_args()
    if args.action == 'register':
        refs = {}
        for asset in json.loads((args.folder/'assets.json').read_bytes()):
            model = args.folder/asset.pop('filename')
            asset['model'] = {'filename':model.name, 'content':base64.b64encode(model.read_bytes()).decode()}
            for filename in asset.pop('texture_files', []):
                if Path(filename).name != filename or filename in ('.','..'):
                    raise ValueError('模型贴图需要单层文件名')
                asset['model'].setdefault('textures',{})[filename] = base64.b64encode((args.folder/filename).read_bytes()).decode()
            refs[asset['role']] = post(args.url,'production/assets',asset)['asset_id']
        recipe = json.loads((args.folder/'recipe.json').read_bytes())
        refs['skill'] = post(args.url,'production/skills',recipe)['version']
        args.receipt.write_text(json.dumps(refs,indent=2))
    else:
        refs = json.loads(args.receipt.read_bytes())
        request = json.loads(args.order.read_bytes())
        request['order'] = {**refs, **request['order']}
        preview = post(args.url,'production/preview',request)
        job = post(args.url,'jobs',{'instruction':request['instruction'], 'simulator':'isaac_physx',
                   'production_version':preview['version'],'execute':True}, preview['version'])
        print(json.dumps({'version':preview['version'], **job}))


if __name__=='__main__':
    main()
