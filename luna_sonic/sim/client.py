"""Small local HTTP client; no SDK, credentials or network discovery needed."""
import json
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener
from urllib.parse import urlsplit


class ArmClient:
    def __init__(self, url='http://127.0.0.1:8767', timeout=30):
        parsed = urlsplit(url)
        if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost'):
            raise ValueError('ArmClient requires a loopback HTTP URL')
        self.url, self.timeout = url.rstrip('/'), timeout
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        req = Request(self.url + path, data=data,
                      headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = json.loads(exc.read()).get('error', str(exc))
            raise RuntimeError(f'HTTP {exc.code}: {detail}') from exc

    def observe(self):
        return self.request('/state')

    def configure(self, scene, **kwargs):
        return self.request('/scene', {'scene': scene, **kwargs})

    def reset(self, **kwargs):
        return self.request('/reset', kwargs)

    def move(self, target, duration=1.5, opening=.08, **kwargs):
        return self.request('/step', {'target': target, 'duration': duration,
                                     'opening': opening, **kwargs})

    def grasp(self, **kwargs):
        return self.request('/grasp', kwargs)

    def hold(self, duration=.1, **kwargs):
        return self.request('/hold', {'duration': duration, **kwargs})
