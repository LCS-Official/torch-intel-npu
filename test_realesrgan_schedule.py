"""CPU-only scheduler checks for the experimental Real-ESRGAN example."""

import unittest

from realesrgan_xfire import schedule, adaptive


class ScheduleTests(unittest.TestCase):
    def test_adaptive_ownership(self):
        for count in (1, 2, 3, 10, 20, 30):
            for delay in (0, 1, 5, 100):
                slots, completed, blocks = {}, [], {}

                class Future:
                    left = delay

                    def done(self):
                        self.left -= 1
                        return self.left < 0

                    def result(self):
                        from time import perf_counter

                        end = perf_counter()
                        return end - 1, end

                class Pool:
                    def submit(inner, fn, i, slot):
                        self.assertNotIn(slot, slots)
                        slots[slot] = i
                        return Future()

                def gpu(kind, i, slot):
                    if kind == "tail":
                        self.assertEqual(slots.pop(slot), i)
                    else:
                        self.assertIn(slot, (1, 2, 3))
                        blocks[i] = blocks.get(i, 0) + slot
                        if blocks[i] < 23:
                            return False
                    completed.append(i)
                    return True

                _, ids, _ = adaptive(count, Pool(), None, gpu)
                self.assertEqual(sorted(completed), list(range(count)))
                self.assertEqual(ids, list(blocks))
                self.assertFalse(slots)

    def test_slots_and_frame_coverage(self):
        for mode in ("gpu", "spread", "parts", "parts1", "parts2", "parts3"):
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
                        if partial[index] < (23 + slot - 1) // slot:
                            return False
                    output.append(index)
                    return True

                schedule(mode, Pool(), None, gpu)
                self.assertEqual(sorted(output), list(range(10)))
                self.assertFalse(slots)
                if mode.startswith("parts"):
                    width = int(mode[5:] or 6)
                    self.assertEqual(
                        partial, {i: (22 // width + 1) for i in range(7, 10)}
                    )


if __name__ == "__main__":
    unittest.main()
