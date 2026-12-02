"""Bind inference cameras to verified DirectShow device paths, not stale indices.

Changing USB topology may change DevicePath; fail closed and visually rebind then.
Friendly names are deliberately insufficient because both wrist cameras share one.
"""
import json
from pathlib import Path
import time


def enumerate_dshow():
    from pygrabber.dshow_graph import SystemDeviceEnum
    from pygrabber.dshow_ids import DeviceCategories
    from comtypes import GUID
    from comtypes.persist import IPropertyBag
    devices = []
    system = SystemDeviceEnum()
    enum = system.system_device_enum.CreateClassEnumerator(
        GUID(DeviceCategories.VideoInputDevice), dwFlags=0)
    if not enum:
        return devices
    for index in range(32):
        moniker, count = enum.Next(1)
        if not count:
            return devices
        try:
            bag = moniker.BindToStorage(0, 0, IPropertyBag._iid_).QueryInterface(IPropertyBag)
            devices.append({'index': index, 'name': str(bag.Read('FriendlyName', pErrorLog=None)),
                            'device_path': str(bag.Read('DevicePath', pErrorLog=None))})
        except Exception as exc:
            # Preserve enumeration position for absent/virtual device entries.
            devices.append({'index': index, 'error': str(exc)})
    raise RuntimeError('Unexpected DirectShow camera enumeration length')


def resolve_binding(binding, devices):
    if binding.get('schema') != 'tape_verified_cameras_v1' or binding.get('backend') != 'DSHOW':
        raise ValueError('A visually verified DirectShow binding is required')
    if set(binding.get('views', {})) != {'global', 'wrist'}:
        raise ValueError('Expected exactly global and wrist bindings')
    resolved = {}
    for role, spec in binding['views'].items():
        path = spec.get('device_path', '').casefold()
        if not path or not spec.get('visual_evidence'):
            raise ValueError('Camera binding needs device identity and visual evidence')
        matches = [d for d in devices if d.get('device_path', '').casefold() == path]
        if len(matches) != 1:
            raise RuntimeError(f'{role}: verified camera missing or ambiguous; no index fallback permitted')
        resolved[role] = {**matches[0], 'physical_role': spec['physical_role']}
    if resolved['global']['index'] == resolved['wrist']['index']:
        raise ValueError('Global and wrist cannot use the same camera')
    return resolved


def load_camera_binding(path=Path('tape_camera_binding.json')):
    return resolve_binding(json.loads(Path(path).read_text(encoding='utf-8')), enumerate_dshow())


def verify_camera_binding(resolved):
    current = {d['index']: d.get('device_path', '').casefold() for d in enumerate_dshow()}
    for role, spec in resolved.items():
        if current.get(spec['index']) != spec['device_path'].casefold():
            raise RuntimeError(f'{role}: camera enumeration changed during startup; stop and recheck')


def check_camera_warmup(cameras, now=None):
    """Discard startup frames while UVC auto exposure settles; no stale padding."""
    now = time.monotonic() if now is None else now
    for role, camera in cameras.items():
        frame = camera.snapshot()
        if frame.sequence < 30:
            raise RuntimeError(f'{role}: camera warmup needs 30 real captured frames')
        if not 0 <= now-frame.captured_monotonic <= .15:
            raise RuntimeError(f'{role}: stale frame during warmup')
