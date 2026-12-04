"""Independent GPT strategy requests and persistent local visual inference."""
from dataclasses import asdict
import base64
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys

from .visual_control import Strategy, available_actions


class GPTStrategy:
    def __init__(self, settings):
        from openai import OpenAI
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=30., max_retries=0)
        self.model = settings.model

    def decide(self, instruction, image_path, state, feedback):
        evidence = state.get('visual_target_evidence', {})
        calibrated_side = evidence.get('calibrated_grasp_hand')
        vocabulary = {name: action.description for name, action in available_actions(calibrated_side).items()}
        properties = {k: {'type': 'string'} for k in ('subgoal', 'target', 'constraints')}
        properties.update(allowed_actions={'type': 'array', 'items': {'type': 'string', 'enum': list(vocabulary)},
                                          'minItems': 1, 'maxItems': 12}, task_complete={'type': 'boolean'})
        payload = dict(task=instruction, proprioception=state, feedback=feedback,
                       action_vocabulary=vocabulary)
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=1600, reasoning={'effort': 'low'},
            instructions=(
                'You are the strategic planner for a simulated G1 humanoid. The local Vision-Jev model '
                'reads fresh head-camera RGB and chooses one bounded primitive at a time. '
                'Provide one current subgoal, identify its target in the image, and state constraints. '
                'Select at most 12 relevant primitive types, not an ordered script. Include corrective '
                'directions when needed. The local model always can hold or request replanning. '
                'For a single-object pickup, authorize the full pickup subgoal, including approach, '
                'clearance, alignment, closure and raising when the matching visual primitives exist. '
                'Grounded visual primitives are offered locally only once their live sensor preconditions '
                'are met. Prefer them to ungrounded base, wrist and finger increments. '
                'When calibrated_grasp_hand is provided, use that hand for the pickup and authorize its '
                'clearance, alignment, grip, raise, and retry primitives together with approach_visible_target. '
                'Do not give metric object coordinates, joint angles, or assume hidden simulator state. '
                'If the target is out of view, restrict allowed_actions to turning, hold, replan and '
                'opening fingers; do not offer forward movement or reaching until it is reacquired. '
                'Body axes: x forward, y left, z up. Hand translations are in the body heading frame. '
                'Moving the base preserves relative hand pose and finger closure. No automatic grasp '
                'sequence exists: local decisions choose approach, hand motion and closure separately. '
                'Both hands stay actively controlled during walking. There is no depth camera. '
                'Sensors are estimates. Command completion does not mean object grasp or task success. '
                'A previous pending request may have been overtaken by execution; keep strategy grounded '
                'in the provided current image and feedback. Use task_complete only with visible evidence. '
                'Keep descriptions concise and in English for the local model.'),
            input=[{'role': 'user', 'content': [
                {'type': 'input_text', 'text': json.dumps(payload, allow_nan=False)},
                {'type': 'input_image', 'image_url': 'data:image/png;base64,'+
                 base64.b64encode(Path(image_path).read_bytes()).decode()}]}],
            text={'format': {'type': 'json_schema', 'name': 'visual_strategy', 'strict': True,
                             'schema': {'type': 'object', 'properties': properties,
                                        'required': list(properties), 'additionalProperties': False}}})
        if response.status != 'completed' or not response.output_text:
            raise ValueError('No completed strategy')
        strategy = Strategy.parse(json.loads(response.output_text))
        return strategy, dict(request=payload, strategy=asdict(strategy), response_id=response.id,
                              usage=response.usage.model_dump() if response.usage else None)

    def correct(self, goal, image_path, state, feedback):
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=400, reasoning={'effort': 'low'},
            instructions=(
                'Revise the next subgoal for a humanoid based on its head-camera image and failed motions. '
                'The local model chooses short walking, wrist translation, wrist rotation, and finger actions. '
                'Give one concrete correction to the current strategy, expressed in the robot frame. '
                'Use measured progress to avoid repeating an ineffective approach. '
                'Treat contact as uncertain and do not invent object coordinates.'),
            input=[{'role': 'user', 'content': [
                {'type': 'input_text', 'text': json.dumps(dict(goal=goal, state=state, recent_feedback=feedback))},
                {'type': 'input_image', 'image_url': 'data:image/png;base64,'+
                 base64.b64encode(Path(image_path).read_bytes()).decode()}]}],
            text={'format': {'type': 'json_schema', 'name': 'revised_subgoal', 'strict': True,
                             'schema': {'type': 'object', 'properties': {'subgoal': {'type': 'string'}},
                                        'required': ['subgoal'], 'additionalProperties': False}}})
        if response.status != 'completed' or not response.output_text:
            raise ValueError('No completed correction')
        subgoal = json.loads(response.output_text)['subgoal'].strip()
        if not subgoal or len(subgoal) > 600:
            raise ValueError('Invalid corrective subgoal')
        return dict(subgoal=subgoal, model=response.model,
                    usage=response.usage.model_dump() if response.usage else None)

    def close(self):
        self.client.close()


class LocalVisionWorker:
    def __init__(self, root, log, device='cuda', gpu='0', backend='heads'):
        project = Path(root).resolve()
        env = os.environ.copy()
        env.pop('LD_LIBRARY_PATH', None)
        env.pop('LD_PRELOAD', None)
        env.update(CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_HOME=str(project.parent/'.cache/huggingface'),
                   TRITON_CACHE_DIR=str(project.parent/'.cache/triton-jev'),
                   TORCH_HOME=str(project.parent/'.cache/torch-jev'),
                   TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1')
        self.log = open(log, 'w')
        self.process = subprocess.Popen([
            str(project.parent/'MJZ_vision_jev/bin/python'), '-u', str(project/'scripts/vision_jev_worker.py'),
            '--source', str(project.parent/'Vision-Jev'), '--weights', str(project.parent/'models/vision_jev'),
            '--device', device, '--backend', backend], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
            text=True, bufsize=1, env=env)
        self.count = 0
        try:
            ready = self.read(120.)
            if ready != {'ready': True}:
                raise RuntimeError('Vision worker did not initialize')
        except BaseException:
            self.close()
            raise

    def read(self, timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(timeout):
                raise TimeoutError('Local visual inference timed out')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Local visual process exited; inspect its log')
        result = json.loads(line)
        if 'error' in result:
            message = result.get('message', '')
            raise RuntimeError(f"Local visual inference failed: {result['error']} {message[:120]}".strip())
        return result

    def decide(self, sample):
        self.count += 1
        identifier = self.count
        self.process.stdin.write(json.dumps(dict(id=identifier, sample=sample), allow_nan=False)+'\n')
        self.process.stdin.flush()
        result = self.read(20.)
        if result.get('id') != identifier:
            raise RuntimeError('Local visual response ID mismatch')
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.)
        if self.process.stdin:
            self.process.stdin.close()
        if self.process.stdout:
            self.process.stdout.close()
        self.log.close()
