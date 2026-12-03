"""Small post-failure probes on frozen images; not a held-out accuracy benchmark."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from luna_sonic.visual_backends import LocalVisionWorker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', default='0')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    samples = [(f, json.loads(f.read_text())) for f in sorted(args.source.glob('choice_*_input.json'))]
    selected = [samples[0], next(x for x in samples if
                json.loads(x[1]['state_text'])['proprioception']['time_s'] >= 30.02)]
    records = []
    worker = LocalVisionWorker(ROOT, args.output/'worker.log', 'cuda', args.gpu, 'sft')
    try:
        for index, (path, original) in enumerate(selected):
            image_path = Path(original['image'])
            for probe in ['original_action', 'object_identity', 'reachability']:
                sample = copy.deepcopy(original)
                if probe != 'original_action':
                    sample['state_text'] = ''
                    sample['allowed_history'] = []
                if probe == 'object_identity':
                    sample['question'] = 'Which object is standing on the white table in this image?'
                    sample['options'] = [dict(id='drill', text='A yellow-and-black drill.'),
                        dict(id='box', text='A cardboard box.'), dict(id='button', text='A push button.')]
                elif probe == 'reachability':
                    sample['question'] = ('From the visible separation between the robot hands and the '
                        'yellow-and-black drill, which description best fits the current state?')
                    sample['options'] = [dict(id='approach', text='The robot must move its body closer before its hands can grasp the drill.'),
                        dict(id='reach', text='The robot is already close enough to grasp the drill without moving its body.'),
                        dict(id='uncertain', text='The image is insufficient to choose between these descriptions.')]
                for reverse in [False, True]:
                    request = copy.deepcopy(sample)
                    if reverse:
                        request['options'].reverse()
                    response = worker.decide(request)
                    row = dict(scene=index, source_input=path.name, probe=probe, reverse_options=reverse,
                        image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        sample=request, response=response)
                    records.append(row)
                    (args.output/'probes.json').write_text(json.dumps(records, indent=2))
                    print(json.dumps(dict(scene=index, probe=probe, reverse=reverse, action=response['action'])), flush=True)
    finally:
        worker.close()


if __name__ == '__main__':
    main()
