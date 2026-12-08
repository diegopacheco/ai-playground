import unittest

from cache import LruCache


class LruCacheTest(unittest.TestCase):
    def test_evicts_the_oldest_untouched_key(self):
        cache = LruCache(2)
        cache.put("a", "1")
        cache.put("b", "2")
        cache.put("c", "3")
        self.assertEqual(cache.keys(), ["b", "c"])

    def test_reading_a_key_keeps_it_alive(self):
        cache = LruCache(2)
        cache.put("a", "1")
        cache.put("b", "2")
        self.assertEqual(cache.get("a"), "1")
        cache.put("c", "3")
        self.assertEqual(cache.get("a"), "1")
        self.assertIsNone(cache.get("b"))

    def test_missing_key_is_none(self):
        self.assertIsNone(LruCache(1).get("x"))


if __name__ == "__main__":
    unittest.main()
