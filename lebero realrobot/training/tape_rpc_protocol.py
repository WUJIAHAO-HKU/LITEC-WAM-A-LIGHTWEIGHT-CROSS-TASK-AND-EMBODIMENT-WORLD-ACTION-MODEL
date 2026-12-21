"""Lossless model-input transport; deliberately independent of torch and robot libraries."""
import base64
import zlib
import cv2
import numpy as np

SHAPE=(2,5,64,64,3)
BYTES=int(np.prod(SHAPE))
MAX_LINE=300000


def pack_views(global_rgb,wrist_rgb):
    arrays=[]
    for stream in (global_rgb,wrist_rgb):
        if len(stream)!=5: raise ValueError('Need five frames per physical view')
        frames=[]
        for rgb in stream:
            if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:
                raise ValueError('Need uint8 RGB images')
            frames.append(cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA))
        arrays.append(frames)
    raw=np.asarray(arrays,dtype=np.uint8)
    # Lossless temporal XOR makes static scene content compressible; no JPEG loss.
    delta=raw.copy()
    delta[:,1:]=np.bitwise_xor(raw[:,1:],raw[:,:-1])
    return base64.b64encode(zlib.compress(delta.tobytes(),1)).decode('ascii')


def unpack_views(value):
    if not isinstance(value,str) or len(value)>MAX_LINE:
        raise ValueError('Image payload too large')
    blob=base64.b64decode(value,validate=True)
    dec=zlib.decompressobj()
    raw=dec.decompress(blob,BYTES+1)
    if len(raw)!=BYTES or not dec.eof or dec.unused_data or dec.unconsumed_tail:
        raise ValueError('Malformed image payload')
    delta=np.frombuffer(raw,dtype=np.uint8).reshape(SHAPE)
    frames=np.bitwise_xor.accumulate(delta,axis=1)
    return frames[0],frames[1]


def validate_reply(reply,request_id):
    if reply.get('request_id')!=request_id: raise ValueError('Mismatched response ID')
    if not reply.get('ok'): raise RuntimeError(reply.get('error','Inference failed'))
    actions=np.asarray(reply['actions'],dtype=np.float32)
    if actions.shape!=(8,12) or not np.isfinite(actions).all():
        raise ValueError('Invalid action shape or values')
    low=np.array([-100]*5+[0]+[-100]*5+[0])
    if np.any(actions<low) or np.any(actions>100):
        raise ValueError('Received action outside native domain')
    if reply.get('robot_commands_sent') is not False:
        raise ValueError('Unexpected command-capable response')
    return actions
