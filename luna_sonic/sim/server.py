"""Loopback-only, synchronous HTTP control of one MuJoCo manipulation world."""
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import threading

from .arm import ArmSimulation
from .scene import SceneConfig


class ConflictError(ValueError):
    pass


class SimulationService:
    def __init__(self, config=SceneConfig()):
        self.sim = ArmSimulation(config)
        self.lock = threading.Lock()
        self.revision = 0

    def request(self, method, path, body=None):
        body = {} if body is None else body
        with self.lock:
            if method == 'GET':
                if path == '/health':
                    return {'backend': 'mujoco', 'robot': 'simplified_six_axis_arm',
                            'status': 'ready', 'revision': self.revision}
                if path == '/state':
                    return {'revision': self.revision, **self.sim.observe()}
                if path == '/scene':
                    return {'revision': self.revision, 'scene': asdict(self.sim.config)}
                raise KeyError('unknown endpoint')
            fields = {'/scene': {'scene', 'expected_revision'},
                      '/reset': {'expected_revision'},
                      '/step': {'target', 'duration', 'opening', 'expected_revision'},
                      '/grasp': {'expected_revision'},
                      '/hold': {'duration', 'expected_revision'}}
            if path not in fields:
                raise KeyError('unknown endpoint')
            if not isinstance(body, dict) or set(body) - fields[path]:
                raise ValueError('invalid or unknown request fields')
            expected = body.get('expected_revision')
            if expected is not None:
                if type(expected) is not int or expected < 0:
                    raise ValueError('expected_revision must be a nonnegative integer')
                if expected != self.revision:
                    raise ConflictError('world changed; fetch /state and replan')
            # Any accepted mutation invalidates earlier observations, even if
            # execution later fails after partially advancing the world.
            if path == '/scene':
                candidate = ArmSimulation(SceneConfig.from_dict(body.get('scene')))
                self.sim = candidate
                self.revision += 1
                result = {'scene': asdict(self.sim.config), **self.sim.observe()}
            else:
                self.revision += 1
                if path == '/reset':
                    result = self.sim.reset()
                elif path == '/grasp':
                    result = self.sim.grasp()
                elif path == '/hold':
                    result = self.sim.advance(body.get('duration', .1))
                else:
                    result = self.sim.move(body.get('target'),
                                           body.get('duration', 1.5),
                                           body.get('opening', .08))
            return {'revision': self.revision, **result}


def make_server(config=SceneConfig(), port=8767):
    service = SimulationService(config)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log request bodies, instructions or credentials.

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def send_json(self, status, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def dispatch(self):
            try:
                # This is a local Python/CLI service, not a browser endpoint.
                if self.headers.get('Origin') or self.headers.get('Transfer-Encoding'):
                    self.send_json(403, {'error': 'browser and chunked requests are unsupported'})
                    return
                body = None
                if self.command == 'POST':
                    if self.headers.get_content_type() != 'application/json':
                        self.send_json(415, {'error': 'Content-Type must be application/json'})
                        return
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 65536:
                        raise ValueError('JSON body must be between 1 and 65536 bytes')
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError('JSON body must be an object')
                result = service.request(self.command, self.path, body)
                self.send_json(200, result)
            except ConflictError as exc:
                self.send_json(409, {'error': str(exc)})
            except KeyError:
                self.send_json(404, {'error': 'unknown endpoint'})
            except (ValueError, TypeError, UnicodeError) as exc:
                self.send_json(400, {'error': str(exc)})
            except RuntimeError as exc:
                self.send_json(422, {'error': str(exc)})

        do_GET = dispatch
        do_POST = dispatch

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = True
    server.service = service
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene')
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args()
    config = SceneConfig.load(args.scene) if args.scene else SceneConfig()
    with make_server(config, args.port) as server:
        print(f'Arm simulation: http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
