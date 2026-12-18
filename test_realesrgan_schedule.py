"""CPU-only scheduler checks for the experimental Real-ESRGAN example."""
import unittest

from realesrgan_xfire import schedule


class ScheduleTests(unittest.TestCase):
    def test_slots_and_frame_coverage(self):
        for mode in ("gpu", "spread", "parts"):
            for delay in (0, 1, 3, 20):
                slots, partial, output = {}, {}, []

                class Job:
                    remaining = delay

                    def done(self):
                        self.remaining -= 1
                        return self.remaining < 0

                    def result(self):
                        return None

                class Pool:
                    def submit(inner, fn, index, slot):
                        self.assertNotIn(slot, slots)
                        slots[slot] = index
                        return Job()

                def gpu(kind, index, slot=0):
                    if kind == "tail":
                        self.assertEqual(slots.pop(slot), index)
                    if kind == "part":
                        partial[index] = partial.get(index, 0) + 1
                        if partial[index] < 4:
                            return False
                    output.append(index)
                    return True

                schedule(mode, Pool(), None, gpu)
                self.assertEqual(sorted(output), list(range(10)))
                self.assertFalse(slots)
                if mode == "parts":
                    self.assertEqual(partial, {7: 4, 8: 4, 9: 4})


if __name__ == "__main__":
    unittest.main()
