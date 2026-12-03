"""Versioned visual decisions and bounded, task-independent action vocabulary.

No simulator, API, or model dependencies. A selection never implies task success.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Primitive:
    name: str
    description: str
    kind: str
    side: str = ''
    axis: int = 0
    amount: float = 0.
    seconds: float = .4


def action_catalog():
    result = [Primitive('hold', 'Hold the current body and hand targets; do not open fingers.', 'hold'),
              Primitive('replan', 'Hold and ask GPT for a revised strategy; evidence or progress is insufficient.', 'replan')]
    for label, axis, amount in [('forward', 0, .24), ('backward', 0, -.24),
                                 ('left', 1, .20), ('right', 1, -.20)]:
        result.append(Primitive('base_'+label, f'Move the body {label} at {abs(amount)} m/s for at most 1 s; preserve hand pose.', 'base', axis=axis, amount=amount, seconds=1.))
    for label, amount in [('left', .10), ('right', -.10)]:
        result.append(Primitive('turn_'+label, f'Turn body {label} by 0.10 rad, keeping hand pose.', 'turn', amount=amount))
    result.append(Primitive('approach_visible_target',
                            'Walk one short increment toward a tracked visual target and stop at arm range.',
                            'rgb_approach', seconds=1.))
    for side in ('left', 'right', 'both'):
        for label, axis, amount in [('forward', 0, .025), ('back', 0, -.025),
                                     ('left', 1, .025), ('right', 1, -.025),
                                     ('up', 2, .025), ('down', 2, -.025)]:
            result.append(Primitive(f'{side}_hand_{label}', f'Move {side} hand(s) {label} by 2.5 cm in the body heading frame; preserve finger closure.', 'hand', side, axis, amount))
        for label, amount in [('open', -.2), ('close', .2)]:
            result.append(Primitive(f'{side}_fingers_{label}', f'{label.capitalize()} {side} fingers by 20% of the full range; preserve wrist pose.', 'fingers', side, amount=amount))
        for label, axis, amount in [('pitch_up', 1, -.12), ('pitch_down', 1, .12),
                                     ('yaw_left', 2, .12), ('yaw_right', 2, -.12)]:
            result.append(Primitive(f'{side}_{label}', f'Rotate {side} wrist(s) {label} by 0.12 rad in the body heading frame.', 'rotation', side, axis, amount))
    for side in ('left', 'right'):
        result.extend((
            Primitive(f'{side}_hand_clearance', f'Raise the open {side} wrist above the tracked target.', 'rgb_reach', side, seconds=1.),
            Primitive(f'{side}_hand_align', f'Move the open {side} wrist one bounded increment toward the tracked handle.', 'rgb_reach', side, seconds=1.),
            Primitive(f'{side}_fingers_grip', f'Close {side} fingers around the aligned handle; do not lift.', 'rgb_grip', side, seconds=1.),
            Primitive(f'{side}_fingers_retry', f'Open {side} fingers after an unconfirmed grasp so it can be realigned and retried.', 'rgb_retry', side, seconds=1.),
            Primitive(f'{side}_hand_raise', f'Raise the closed {side} hand by at most 6 cm while maintaining its grip.', 'rgb_raise', side, seconds=1.),
        ))
    return {p.name: p for p in result}


CATALOG = action_catalog()


def available_actions(grounded_hand=None):
    """The visual vocabulary depends on what the active sensor adapter provides."""
    return {name: primitive for name, primitive in CATALOG.items()
            if not primitive.kind.startswith('rgb_')
            or (grounded_hand is not None and primitive.side in ('', grounded_hand))}


def changes_finger_closure(primitive, closure):
    if primitive.kind != 'fingers':
        return True
    sides = ('left', 'right') if primitive.side == 'both' else (primitive.side,)
    return any(closure[side] < 1. if primitive.amount > 0. else closure[side] > 0. for side in sides)


@dataclass(frozen=True)
class Strategy:
    subgoal: str
    target: str
    constraints: str
    allowed_actions: tuple
    task_complete: bool = False

    @classmethod
    def parse(cls, obj):
        if not isinstance(obj, dict) or set(obj) != {'subgoal', 'target', 'constraints', 'allowed_actions', 'task_complete'}:
            raise ValueError('Invalid strategy fields')
        if any(not isinstance(obj[k], str) or not 1 <= len(obj[k]) <= 1500
               for k in ('subgoal', 'target', 'constraints')):
            raise ValueError('Strategy descriptions must be bounded text')
        actions = obj['allowed_actions']
        if (not isinstance(actions, list) or not 1 <= len(actions) <= 12
                or any(not isinstance(a, str) or a not in CATALOG for a in actions)
                or len(set(actions)) != len(actions) or type(obj['task_complete']) is not bool):
            raise ValueError('Invalid strategy actions or completion flag')
        return cls(obj['subgoal'], obj['target'], obj['constraints'], tuple(actions), obj['task_complete'])

    def menu(self):
        names = tuple(dict.fromkeys(('hold', 'replan', *self.allowed_actions)))
        return [CATALOG[n] for n in names]

    def can_continue(self, previous, action):
        return (previous is not None and not self.task_complete and
                previous.target.strip().casefold() == self.target.strip().casefold()
                and action in previous.allowed_actions and action in self.allowed_actions)


@dataclass(frozen=True)
class Ticket:
    task_version: int
    strategy_version: int
    capture_s: float
    base: tuple
    heading: float
    wrists: tuple

    def stale_reason(self, now, *, task_version, strategy_version=None, max_age=2., max_move=.12,
                     max_turn=.25, max_hand=.10):
        if self.task_version != task_version:
            return 'task_changed'
        if strategy_version is not None and self.strategy_version != strategy_version:
            return 'strategy_changed'
        if not 0 <= now.capture_s - self.capture_s <= max_age:
            return 'observation_expired'
        if math.dist(self.base, now.base) > max_move:
            return 'base_moved'
        if abs(math.remainder(now.heading-self.heading, 2*math.pi)) > max_turn:
            return 'body_turned'
        if max(math.dist(a, b) for a, b in zip(self.wrists, now.wrists)) > max_hand:
            return 'hands_moved'
        return None


def validate_choice(response, offered, threshold):
    if not isinstance(response, dict) or response.get('action') not in offered:
        raise ValueError('Model selected an action outside the offered menu')
    if response.get('source') == 'sft':
        if response.get('probabilities', 'missing') is not None or response.get('confidence', 'missing') is not None:
            raise ValueError('SFT generation has no calibrated decision confidence')
        return response['action'], None
    scores = response.get('probabilities')
    if not isinstance(scores, dict) or set(scores) != set(offered):
        raise ValueError('Decision probabilities do not match the offered menu')
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError('Invalid decision probability')
    if not math.isclose(sum(scores.values()), 1., abs_tol=1e-4):
        raise ValueError('Decision probabilities must sum to one')
    if response['action'] != max(scores, key=scores.get):
        raise ValueError('Chosen action does not maximize the supplied probability')
    confidence = scores[response['action']]
    return (response['action'] if confidence >= threshold else 'hold'), confidence
