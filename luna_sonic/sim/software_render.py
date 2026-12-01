"""Select Mesa's software EGL device without changing drivers or host settings."""
import ctypes
import os


def select_software_egl():
    if os.environ.get('LIBGL_ALWAYS_SOFTWARE') != '1':
        return None
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    from OpenGL import EGL
    query_devices = ctypes.CFUNCTYPE(EGL.EGLBoolean, EGL.EGLint,
                    ctypes.POINTER(EGL.EGLDeviceEXT), ctypes.POINTER(EGL.EGLint))(
                        EGL.eglGetProcAddress('eglQueryDevicesEXT'))
    query_string = ctypes.CFUNCTYPE(ctypes.c_char_p, EGL.EGLDeviceEXT, EGL.EGLint)(
                        EGL.eglGetProcAddress('eglQueryDeviceStringEXT'))
    devices = (EGL.EGLDeviceEXT * 64)()
    count = EGL.EGLint()
    if not query_devices(64, devices, count):
        raise RuntimeError('Unable to enumerate EGL devices')
    for index in range(count.value):
        extensions = query_string(devices[index], 0x3055) or b''  # EGL_EXTENSIONS
        if b'EGL_MESA_device_software' in extensions.split():
            # RoboSuite otherwise chooses device zero, unlike MuJoCo's fallback loop.
            os.environ['MUJOCO_EGL_DEVICE_ID'] = str(index)
            return index
    raise RuntimeError('No Mesa software EGL device; refusing to consume a GPU implicitly')
