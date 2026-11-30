"""Optional offscreen RGB rendering and PNG writing without image dependencies."""
import struct
import zlib


def png_bytes(rgb):
    height, width, channels = rgb.shape
    if channels != 3 or str(rgb.dtype) != 'uint8':
        raise ValueError('expected uint8 RGB image')
    def chunk(kind, data):
        return (struct.pack('!I', len(data)) + kind + data +
                struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff))
    raw = b''.join(b'\0' + row.tobytes() for row in rgb)
    return (b'\x89PNG\r\n\x1a\n' +
            chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


class FrameRecorder:
    def __init__(self, sim, folder, fps=5):
        import mujoco
        self.renderer = mujoco.Renderer(sim.model, height=480, width=640)
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.interval = 1 / fps
        self.next_time = 0.
        self.frames = []

    def capture(self, sim):
        self.renderer.update_scene(sim.data, camera='overview')
        png = png_bytes(self.renderer.render())
        return png

    def __call__(self, sim):
        if sim.data.time + 1e-8 < self.next_time:
            return
        name = f'frame_{len(self.frames):04d}.png'
        (self.folder / name).write_bytes(self.capture(sim))
        self.frames.append({'file': name, **sim.observe()})
        self.next_time = float(sim.data.time) + self.interval

    def close(self):
        self.renderer.close()
