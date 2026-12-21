"""Read-only SO-101 tape task preflight: USB identity, servo status, fresh camera reads."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from serial.tools import list_ports
from motor_readonly_probe import inspect_port
from tape_camera_binding import load_camera_binding, verify_camera_binding


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=Path('config.json'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    camera_binding=load_camera_binding()
    ports={x.device:x.serial_number for x in list_ports.comports()}
    report={'time':datetime.now().astimezone().isoformat(),'serial':ports,
            'motors':[],'cameras':[],'motor_writes_sent':False}
    for role in ('follower_left','follower_right'):
        port=cfg[role]
        if ports.get(port)!=cfg['serial_numbers'][role]:
            report['motors'].append({'role':role,'error':'USB identity mismatch or missing','port':port})
            continue
        try:
            result=inspect_port(port,1000000)
            result['role']=role
            report['motors'].append(result)
        except Exception as exc:
            report['motors'].append({'role':role,'error':str(exc)})
    # Only the two externally connected cameras used by the confirmed demos.
    for role,spec in camera_binding.items():
        index=spec['index']
        camera={**spec,'model_view':role}
        cap=cv2.VideoCapture(index,cv2.CAP_DSHOW)
        try:
            if not cap.isOpened(): raise RuntimeError('Cannot open camera')
            cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            cap.set(cv2.CAP_PROP_FPS,15)
            samples=[]
            for seq in range(24):
                ok,frame=cap.read()
                when=time.monotonic()
                if not ok or frame is None: raise RuntimeError('Camera read failed')
                if seq in (19,23):
                    target=args.output/f'camera_{index}_read_{seq}.png'
                    success,encoded=cv2.imencode('.png',frame)
                    if not success: raise RuntimeError('Image encoding failed')
                    target.write_bytes(encoded.tobytes())
                    samples.append((when,frame.copy(),str(target)))
            camera.update(reads=24,shape=list(frame.shape),samples=[{'received_monotonic':t,'file':f} for t,_,f in samples],
                          read_interval_s=samples[-1][0]-samples[0][0],
                          mean_pixel_change=float(np.abs(samples[-1][1].astype(float)-samples[0][1]).mean()),
                          brightness=float(frame.mean()),
                          focus_score=float(cv2.Laplacian(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()),
                          timestamp_type='Host receipt after current VideoCapture.read, not sensor exposure timestamp')
        except Exception as exc: camera['error']=str(exc)
        finally: cap.release()
        report['cameras'].append(camera)
    verify_camera_binding(camera_binding)
    (args.output/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()
