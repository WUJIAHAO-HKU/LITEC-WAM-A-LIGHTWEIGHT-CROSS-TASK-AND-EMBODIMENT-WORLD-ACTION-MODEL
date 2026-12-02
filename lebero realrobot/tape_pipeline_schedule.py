"""Prepare before a delivery slot; never advance clocks or burst to catch up."""
import math


class PipelineSchedule:
    def __init__(self, period=.094, preparation_lead=.094, capture_lead=.047):
        if not 0 < preparation_lead <= period:
            raise ValueError('Invalid preparation lead')
        self.period=period
        self.preparation_lead=preparation_lead
        if not math.isfinite(capture_lead) or not 0 < capture_lead <= preparation_lead:
            raise ValueError('Invalid fresh-capture lead')
        self.capture_lead=capture_lead
        self.last_delivery=None

    def due(self, prefix):
        due=0. if self.last_delivery is None else self.last_delivery+self.period
        if prefix.active:
            due=max(due,prefix.next_due)
        return due

    def prepare_at(self, prefix, warmup_target):
        if self.last_delivery is None and not prefix.active:
            return warmup_target
        return self.due(prefix)-self.preparation_lead

    def capture_at(self, prefix):
        """Encode old packets early, but acquire live inputs near delivery.

        Capturing a full period early spends their fixed 150ms life waiting
        for the no-burst delivery slot. This only delays acquisition; it never
        advances delivery or changes a receipt, age limit, or motor reserve.
        """
        return max(0., self.due(prefix)-self.capture_lead)

    def delivered(self, completed):
        if not math.isfinite(completed):
            raise ValueError('Invalid delivery clock')
        if self.last_delivery is not None and completed < self.last_delivery+self.period-1e-6:
            raise ValueError('Early delivery / catch-up burst')
        self.last_delivery=completed

    def reset(self):
        self.last_delivery=None
