"""Signal + fake SDK transactions; no serial ports/cameras or motor access."""
import signal
import unittest
from types import SimpleNamespace
from tape_interrupt_stop import DeferredInterruptStop
from tape_verified_stop import close_followers,StopNotVerified
from test_tape_verified_stop import FakeBus


class InterruptStopTests(unittest.TestCase):
    def test_installed_sdk_completes_packet_and_clears_its_own_busy_flag(self):
        from scservo_sdk.protocol_packet_handler import protocol_packet_handler
        from scservo_sdk.scservo_def import COMM_SUCCESS
        class FakePort:
            is_using=False
            def clearPort(self):pass
            def setPacketTimeout(self,*args):pass
            def isPacketTimeout(self):return False
            def writePort(self,packet):
                signal.raise_signal(signal.SIGINT)  # Actual SDK is now busy.
                return len(packet)
            def readPort(self,length):
                signal.raise_signal(signal.SIGINT)
                return [255,255,1,2,0,(~3)&255]  # Valid ID1 acknowledgement.
        port=FakePort()
        with DeferredInterruptStop() as stop:
            comm,error=protocol_packet_handler().writeTxRx(port,1,40,1,[0])
            self.assertTrue(stop.requested)
        self.assertEqual((comm,error),(COMM_SUCCESS,0))
        self.assertFalse(port.is_using)

    def test_old_async_exception_leaves_fake_sdk_busy(self):
        port=SimpleNamespace(is_using=False)
        def old_transaction():
            port.is_using=True
            signal.default_int_handler(signal.SIGINT,None)
            port.is_using=False
        with self.assertRaises(KeyboardInterrupt):old_transaction()
        self.assertTrue(port.is_using)

    def test_ctrl_c_requests_stop_without_interrupting_transaction(self):
        previous=signal.getsignal(signal.SIGINT)
        port=SimpleNamespace(is_using=False)
        with DeferredInterruptStop() as stop:
            port.is_using=True
            signal.raise_signal(signal.SIGINT)
            port.is_using=False  # SDK completes its normal transaction path.
            self.assertTrue(stop.requested)
            self.assertFalse(port.is_using)
            with self.assertRaisesRegex(RuntimeError,'Operator requested stop'):stop.check()
        self.assertIs(signal.getsignal(signal.SIGINT),previous)

    def test_repeated_interrupts_do_not_abort_verified_shutdown(self):
        class InterruptingBus(FakeBus):
            def disable_torque(self,joint,**kwargs):
                signal.raise_signal(signal.SIGINT)
                super().disable_torque(joint,**kwargs)
            def read(self,*args,**kwargs):
                signal.raise_signal(signal.SIGINT)
                return super().read(*args,**kwargs)
        buses={s:InterruptingBus() for s in ('left','right')}
        with DeferredInterruptStop():
            report=close_followers(buses,torque_enable_attempted=True)
        self.assertTrue(report['all_torque_off_verified'])
        self.assertTrue(all(x['torque_readbacks']==[0,0] for x in report['joints'].values()))

    def test_hardware_read_failure_still_requires_physical_stop(self):
        buses={s:FakeBus() for s in ('left','right')}
        buses['right'].fail_read.add('gripper')
        with DeferredInterruptStop():
            with self.assertRaises(StopNotVerified) as raised:
                close_followers(buses,torque_enable_attempted=True)
        self.assertTrue(raised.exception.report['physical_stop_required'])

    def test_handler_restored_after_unrelated_exception(self):
        previous=signal.getsignal(signal.SIGINT)
        with self.assertRaisesRegex(ValueError,'unrelated'):
            with DeferredInterruptStop():raise ValueError('unrelated')
        self.assertIs(signal.getsignal(signal.SIGINT),previous)


if __name__=='__main__':unittest.main()
