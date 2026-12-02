import base64
import unittest
import zlib
import cv2
import numpy as np
from tape_rpc_protocol import pack_views,unpack_views,validate_reply,BYTES


class ProtocolTests(unittest.TestCase):
    def test_transport_preserves_exact_model_input(self):
        rng=np.random.default_rng(7)
        views=[[rng.integers(0,256,(240,320,3),dtype=np.uint8) for _ in range(5)] for _ in range(2)]
        restored=unpack_views(pack_views(*views))
        for i in range(2):
            for j in range(5):
                np.testing.assert_array_equal(restored[i][j],cv2.resize(views[i][j],(64,64),interpolation=cv2.INTER_AREA))

    def test_corrupted_oversized_and_trailing_compressed_data_rejected(self):
        for raw in (b'bad',zlib.compress(b'x'*(BYTES+1)),zlib.compress(b'x'*BYTES)+b'trailing'):
            with self.assertRaises((ValueError,zlib.error)):
                unpack_views(base64.b64encode(raw).decode())

    def test_ids_bounds_and_commands_flag_are_checked(self):
        reply={'ok':True,'request_id':'a','actions':np.zeros((8,12)).tolist(),'robot_commands_sent':False}
        validate_reply(reply,'a')
        with self.assertRaises(ValueError): validate_reply(reply,'b')
        reply['actions'][0][5]=-1
        with self.assertRaises(ValueError): validate_reply(reply,'a')
        reply['actions'][0][5]=0;reply['robot_commands_sent']=True
        with self.assertRaises(ValueError): validate_reply(reply,'a')


if __name__=='__main__': unittest.main()
